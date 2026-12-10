"""Partition round records across GPUs; publish accepted images and per-sample state."""

import csv
import os
from pathlib import Path

from .storage import read_json as read
from .storage import write_json as write


def _symlink(link, image_path):
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(os.path.relpath(image_path, link.parent))
    return link


def partition(paths, round_number, records, gpus):
    round_paths = paths.round(round_number)
    round_paths.step3.mkdir(parents=True, exist_ok=True)
    plan = {}
    for index, gpu in enumerate(gpus):
        subset = records[index :: len(gpus)]
        if not subset:
            continue
        write(round_paths.step3_tasks(gpu), [record.to_dict() for record in subset])
        for record in subset:
            plan[record.sample.sample_id] = gpu
    write(round_paths.plan, plan)
    return plan


def publish(paths, sample_id, label, image_path):
    """Point the stable output path at an accepted candidate image."""
    link = _symlink(paths.train / str(label) / f"{sample_id}.png", image_path)
    failed_link = paths.output / "failed" / str(label) / f"{sample_id}.png"
    if failed_link.is_symlink() or failed_link.exists():
        failed_link.unlink()
    return link


def publish_failed(paths, sample_id, label, image_path):
    """Symlink a failing candidate into output/failed/ for inspection."""
    return _symlink(paths.output / "failed" / str(label) / f"{sample_id}.png", image_path)


def failed_report(paths, threshold):
    """Collect currently-failing samples (latest round below threshold).

    Scans every round's step3/results.csv; the last round per sample wins.
    Writes output/failed.csv and symlinks the failing candidates into
    output/failed/<label>/<id>.png.
    """
    rows = {}
    for round_dir in sorted(paths.logs.glob("refine_*")):
        csv_path = round_dir / "logs" / "step3" / "results.csv"
        if not csv_path.exists():
            continue
        with csv_path.open(newline="") as source:
            for row in csv.DictReader(source):
                rows[row["sample_id"]] = row
    failed = [row for row in rows.values() if str(row["passes_threshold"]).lower() != "true"]
    failed.sort(key=lambda r: (int(r["label"]), r["sample_id"]))

    paths.output.mkdir(parents=True, exist_ok=True)
    header = ["sample_id", "label", "class_name", "clip_score", "image_path"]
    with (paths.output / "failed.csv").open("w", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(header)
        for row in failed:
            writer.writerow(
                [
                    row["sample_id"],
                    row["label"],
                    row["class_name"],
                    row["clip_score"],
                    row["image_path"],
                ]
            )

    failed_dir = paths.output / "failed"
    if failed_dir.exists():
        for link in failed_dir.rglob("*.png"):
            if link.is_symlink() or link.is_file():
                link.unlink()
    for row in failed:
        src = row["image_path"]
        if Path(src).is_file():
            publish_failed(paths, row["sample_id"], row["label"], src)

    write(paths.output / "failed_summary.json", dict(threshold=threshold, failed=len(failed)))
    return dict(threshold=threshold, failed=len(failed), csv=str(paths.output / "failed.csv"))


def load_states(paths):
    result = {}
    if paths.state.exists():
        for path in paths.state.glob("*.json"):
            result[path.stem] = read(path)
    return result


def record_state(paths, sample_id, payload):
    write(paths.state_file(sample_id), payload)
