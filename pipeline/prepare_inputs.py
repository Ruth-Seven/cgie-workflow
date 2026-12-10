"""Prepare class parents and real-image descriptions before CGIE generation."""

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import load_prompts, parse_semantic_label, validate_description, atomic_json_dump
from model.vision_lmm import describe_image_batch, describe_image_group, set_backend, set_model_path


@dataclass(frozen=True)
class ImageRecord:
    label: str
    image_path: Path


def load_manifest(path: Path) -> list[ImageRecord]:
    with path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    if any(row.get("split", "train").casefold() != "train" for row in rows):
        raise ValueError("Semantic preparation accepts training images only")
    records = [ImageRecord(row["label"], Path(row["image_path"])) for row in rows]
    if not records:
        raise ValueError(f"No image records found in {path}")
    identities = [(row.label, str(row.image_path)) for row in records]
    if len(identities) != len(set(identities)):
        raise ValueError(f"Duplicate label/image records in {path}")
    missing = [str(row.image_path) for row in records if not row.image_path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing image path(s), first: {missing[0]}")
    return records


def load_class_names(path: Path) -> dict[str, str]:
    values = json.loads(path.read_text(encoding="utf-8"))
    names = {str(label): str(name).strip() for label, name in values.items()}
    if not names or any(not name for name in names.values()):
        raise ValueError("Class names must map each label to a readable class name")
    return names


def image_tensor(path: Path) -> torch.Tensor:
    with Image.open(path) as source:
        pixels = np.asarray(source.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(pixels).permute(2, 0, 1)


def valid_parent(class_name: str, response: str) -> str:
    category = response.strip().strip("'\". ")
    if not category or len(category.split()) != 1:
        raise ValueError(f"Expected one-word parent category, got {response!r}")
    if category.casefold() == class_name.casefold():
        raise ValueError("Parent category cannot equal the fine class name")
    if category.casefold() in {"object", "item", "thing", "entity", "product", "miscellaneous"}:
        raise ValueError(f"Parent category is too vague: {category}")
    return parse_semantic_label(f"{class_name} ({category})")[2]


def infer_parent(images: list[Path], class_name: str, prompt: str, retries: int) -> str:
    tensors = [image_tensor(image) for image in images]
    last_error = "empty response"
    for _ in range(retries):
        response = describe_image_group(tensors, prompt.format(class_name=class_name), max_retries=1)
        try:
            return valid_parent(class_name, response)
        except ValueError as error:
            last_error = str(error)
    raise RuntimeError(f"Could not assign a parent to {class_name}: {last_error}")


def prepare_parents(args) -> None:
    records = load_manifest(args.manifest)
    names = load_class_names(args.class_names)
    grouped: dict[str, list[Path]] = defaultdict(list)
    for record in records:
        if record.label not in names:
            raise ValueError(f"No readable class name for label {record.label}")
        grouped[record.label].append(record.image_path)
    prompt = load_prompts(args.prompt_file)["disambiguate"]["prompt"]
    result = {}
    for label, image_paths in sorted(grouped.items(), key=lambda entry: int(entry[0])):
        class_name = names[label]
        count = min(args.reference_images, len(image_paths))
        chosen = random.Random(args.seed + int(label)).sample(image_paths, count)
        result[label] = infer_parent(chosen, class_name, prompt, args.max_retries)
        print(f"[{label}] {result[label]}", flush=True)
    atomic_json_dump(result, args.output)


def load_existing(progress: Path) -> set[tuple[str, str]]:
    completed = set()
    if not progress.exists():
        return completed
    for path in progress.glob("success_gpu*.csv"):
        with path.open(newline="", encoding="utf-8") as source:
            completed.update((row[0], row[1]) for row in csv.reader(source) if len(row) >= 3)
    return completed


def append_descriptions(records: list[ImageRecord], names: dict[str, str], prompts: dict,
                        progress: Path, descriptions: Path, batch_size: int,
                        retries: int) -> None:
    progress.mkdir(parents=True, exist_ok=True)
    success_path = progress / "success_gpu0.csv"
    completed = load_existing(progress)
    pending = [row for row in records if (row.label, str(row.image_path)) not in completed]
    with success_path.open("a", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        for start in range(0, len(pending), batch_size):
            batch = pending[start:start + batch_size]
            images = [image_tensor(row.image_path) for row in batch]
            prompts_for_batch = []
            for row in batch:
                name, category, _ = parse_semantic_label(names[row.label])
                prompts_for_batch.append(prompts["describe"]["vlm_prompt"].format(
                    name=name, category=category))
            accepted = [""] * len(batch)
            for _ in range(retries):
                indices = [index for index, value in enumerate(accepted) if not value]
                if not indices:
                    break
                responses = describe_image_batch([images[index] for index in indices],
                    [prompts_for_batch[index] for index in indices], max_retries=1)
                for index, response in zip(indices, responses):
                    if validate_description(response, names[batch[index].label]):
                        accepted[index] = response.strip().strip("'\"")
            for row, description in zip(batch, accepted):
                if description:
                    writer.writerow((row.label, str(row.image_path), description))
                    output.flush()
                    completed.add((row.label, str(row.image_path)))
            if not all(accepted):
                print(f"Descriptions complete: {len(completed)}/{len(records)}", flush=True)
    missing = [(row.label, str(row.image_path)) for row in records
               if (row.label, str(row.image_path)) not in completed]
    if missing:
        raise RuntimeError(f"Description generation incomplete: {len(missing)} image(s) need retry")
    all_rows = []
    for path in sorted(progress.glob("success_gpu*.csv")):
        with path.open(newline="", encoding="utf-8") as source:
            all_rows.extend(csv.reader(source))
    descriptions.parent.mkdir(parents=True, exist_ok=True)
    with descriptions.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("label", "image_path", "description"))
        writer.writerows(all_rows)


def prepare_descriptions(args) -> None:
    records = load_manifest(args.manifest)
    names = json.loads(args.class_mapping.read_text(encoding="utf-8"))
    prompts = load_prompts(args.prompt_file)
    append_descriptions(records, names, prompts, args.progress, args.output,
                        args.batch_size, args.max_retries)


def add_common(parser) -> None:
    parser.add_argument("--manifest", type=Path, required=True,
        help="CSV with label,image_path columns; paths resolve from the current directory")
    parser.add_argument("--prompt-file", type=Path, default=Path("configs/prompts.json"))
    parser.add_argument("--vlm-model", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--max-retries", type=int, default=3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    parents = commands.add_parser("parents", help="infer one parent per fine class")
    add_common(parents)
    parents.add_argument("--class-names", type=Path, required=True)
    parents.add_argument("--output", type=Path, required=True)
    parents.add_argument("--reference-images", type=int, default=4)
    parents.add_argument("--seed", type=int, default=2024)
    descriptions = commands.add_parser("descriptions", help="caption each real training image")
    add_common(descriptions)
    descriptions.add_argument("--class-mapping", type=Path, required=True)
    descriptions.add_argument("--progress", type=Path, required=True)
    descriptions.add_argument("--output", type=Path, required=True)
    descriptions.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.max_retries < 1:
        parser.error("--max-retries must be positive")
    set_backend("qwen3vl")
    set_model_path(args.vlm_model)
    if args.stage == "parents":
        if args.reference_images < 1:
            parser.error("--reference-images must be positive")
        prepare_parents(args)
    else:
        if args.batch_size < 1:
            parser.error("--batch-size must be positive")
        prepare_descriptions(args)


if __name__ == "__main__":
    main()
