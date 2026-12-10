"""Step1: build the target pool from real-image captions; father is drawn per round."""

import csv
import hashlib
import random
from collections import defaultdict
from pathlib import Path

from utils import load_class_semantics, parse_semantic_label, validate_description

from .configuration import SamplingConfig, SourceConfig
from .prompts import mapped_description
from .records import ImageReference, Sample, Target
from .storage import RunPaths, read_json, write_json


def load_step1_sources(progress):
    parts = sorted(Path(progress).glob("success_gpu*.csv"))
    if not parts:
        raise FileNotFoundError(f"No Step1 success CSVs in {progress}")
    result = {}
    for part in parts:
        with part.open(newline="") as source:
            for label, image_path, caption in csv.reader(source):
                paths = result.setdefault((label, caption), [])
                if image_path not in paths:
                    paths.append(image_path)
    return result


def _real_pool(source):
    """Map class label -> {image_path: caption} for valid real Step1 captions."""
    mapping = load_class_semantics(source.class_mapping)
    pool = defaultdict(dict)
    for (label, caption), image_paths in load_step1_sources(source.progress).items():
        if label in mapping and validate_description(
            mapped_description(caption, mapping[label]), mapping[label]
        ):
            for image_path in image_paths:
                pool[label][image_path] = caption
    return mapping, pool


def build_sample_pool(paths: RunPaths, source: SourceConfig, config: SamplingConfig, limit=None):
    """Fill every class up to target_per_class with synthetic targets.

    Each target is anchored to a real Step1 image + caption; the father reference
    is drawn fresh every round, so only target identity is stored here.
    """
    mapping, pool = _real_pool(source)

    father_by_parent = defaultdict(list)
    for label in pool:
        _, parent, display = parse_semantic_label(mapping[label])
        for image_path, caption in sorted(pool[label].items()):
            father_by_parent[parent].append(
                ImageReference(label, display, image_path, [caption]).to_dict()
            )
    paths.step1.mkdir(parents=True, exist_ok=True)
    write_json(paths.father_pool, {parent: refs for parent, refs in father_by_parent.items()})

    records = []
    for label in sorted(pool, key=int):
        name, parent, display = parse_semantic_label(mapping[label])
        items = sorted(pool[label].items())
        if not items:
            raise RuntimeError(f"Step1 class has no source images: {label}")
        target_new = max(0, config.target_per_class - len(items))
        for index in range(target_new):
            image_path, caption = items[index % len(items)]
            if not Path(image_path).is_file():
                raise FileNotFoundError(image_path)
            records.append(
                Target(
                    sample_id=f"{label}_{index:03d}",
                    label=label,
                    name=name,
                    parent_category=parent,
                    class_name=display,
                    image_path=image_path,
                    source_prompt=caption,
                    base_seed=config.seed + index,
                )
            )
    records = records[:limit]
    write_json(paths.sample_pool, [record.to_dict() for record in records])
    write_json(
        paths.step1_config,
        dict(
            seed=config.seed,
            target_per_class=config.target_per_class,
            classes=len(pool),
            samples=len(records),
            progress=source.progress,
            class_mapping=source.class_mapping,
        ),
    )
    return records


class FatherPool:
    """Real Step1 images grouped by parent category; draws a different class each round."""

    def __init__(self, by_parent):
        self.by_parent = by_parent
        self.by_class = defaultdict(list)
        for references in by_parent.values():
            for reference in references:
                self.by_class[reference.label].append(reference)

    @classmethod
    def load(cls, paths):
        data = read_json(paths.father_pool)
        return cls(
            {
                parent: [ImageReference.from_dict(ref) for ref in refs]
                for parent, refs in data.items()
            }
        )

    def draw(self, target, round_number, base_seed, last_father_image=None):
        options = [
            ref for ref in self.by_parent[target.parent_category] if ref.label != target.label
        ]
        if not options:
            raise ValueError(f"No father candidate for parent {target.parent_category}")
        alternatives = [ref for ref in options if ref.image_path != last_father_image] or options
        rng = random.Random(self._seed(target.sample_id, round_number, base_seed))
        return rng.choice(alternatives)

    def draw_random(self, target, round_number, base_seed, last_father_image=None):
        labels = sorted(label for label in self.by_class if label != target.label)
        if not labels:
            raise ValueError(f"No random reference class other than {target.label}")
        rng = random.Random(self._seed(target.sample_id, round_number, base_seed))
        references = self.by_class[rng.choice(labels)]
        alternatives = [ref for ref in references if ref.image_path != last_father_image]
        return rng.choice(alternatives or references)

    @staticmethod
    def _seed(sample_id, round_number, base_seed):
        digest = hashlib.sha256(sample_id.encode()).digest()
        return base_seed + round_number * 1_000_003 + int.from_bytes(digest[:8], "big")


def build_round_tasks(paths: RunPaths, round_number, config, targets, last_father=None):
    """Draw a father per target for this round; write once, reuse on resume."""
    round_paths = paths.round(round_number)
    strategy = getattr(config.sampling, "category_strategy", "sibling")
    if round_paths.round_tasks.exists():
        tasks = [Sample.from_dict(row) for row in read_json(round_paths.round_tasks)]
        if any(task.extra.get("extension_category_strategy", "sibling") != strategy
               for task in tasks):
            raise ValueError("Reference strategy changed; use a new run_dir")
        return tasks
    pool = FatherPool.load(paths)
    last_father = last_father or {}
    tasks = []
    for target in targets:
        seed = target.base_seed + (round_number - 1) * config.refine.seed_stride
        draw = pool.draw_random if strategy == "random" else pool.draw
        father = draw(
            target, round_number, config.sampling.seed, last_father.get(target.sample_id)
        )
        tasks.append(
            Sample(
                sample_id=target.sample_id,
                label=target.label,
                name=target.name,
                parent_category=target.parent_category,
                class_name=target.class_name,
                image_path=target.image_path,
                source_prompt=target.source_prompt,
                generation_seed=seed,
                father=father,
                round_number=round_number,
                extra={"extension_category_strategy": strategy},
            )
        )
    round_paths.step1.mkdir(parents=True, exist_ok=True)
    write_json(round_paths.round_tasks, [task.to_dict() for task in tasks])
    return tasks
