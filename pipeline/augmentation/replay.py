"""Replay immutable extended descriptions without sampling, API calls or CLIP."""
import csv
import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path

from . import evaluation, results
from .records import ExtendedSample
from .storage import RunPaths, read_json, write_json


def load_source(config):
    source = Path(config.reuse_extended_manifest).resolve()
    destination = Path(config.run_dir).resolve()
    if source.is_relative_to(destination) and not source.is_relative_to(destination / "inputs"):
        raise ValueError("Replay output must be separate from the source run")
    payload = source.read_bytes()
    records = [ExtendedSample.from_dict(record) for record in json.loads(payload)]
    if not records:
        raise ValueError("Empty extended manifest")
    ids = [record.sample.sample_id for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate sample IDs")
    for record in records:
        sample = record.sample
        if not re.fullmatch(r"[0-9]+_[0-9]+", sample.sample_id):
            raise ValueError(f"Unsafe sample ID: {sample.sample_id}")
        if not str(sample.label).isdigit() or not sample.sample_id.startswith(f"{sample.label}_"):
            raise ValueError(f"Invalid label for {sample.sample_id}")
        if not record.description.strip():
            raise ValueError(f"Empty extended_prompt: {sample.sample_id}")
    selected = records[:config.sample_limit] if config.sample_limit else records
    contract = dict(source=str(source), source_sha256=hashlib.sha256(payload).hexdigest(),
                    samples=len(selected), sample_limit=config.sample_limit,
                    generation=asdict(config.generation), clip_filter=False)
    return selected, contract


def prepare_replay(config, records, contract):
    paths = RunPaths(config.run_dir)
    marker = paths.logs / "replay_contract.json"
    if marker.exists():
        if read_json(marker) != contract:
            raise ValueError("Replay settings/source changed; use a new run_dir")
    elif paths.logs.exists() and any(paths.logs.glob("refine_*")):
        raise ValueError("Existing round data has no replay contract; use a new run_dir")
    paths.logs.mkdir(parents=True, exist_ok=True)
    write_json(marker, contract)
    write_json(paths.prompt, read_json(config.prompt_file))
    config.save(paths.resolved)
    write_json(paths.round(1).step2_manifest, [record.to_dict() for record in records])
    return paths


def publish_inventory(paths, jobs):
    round_paths = paths.round(1)
    for job in jobs:
        if not job.output_path.is_file() or not job.metadata_path.is_file():
            raise FileNotFoundError(f"Incomplete generated sample: {job.output_path}")
    temporary = round_paths.results.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_id", "label", "class_name", "image_path", "prompt"])
        for job in jobs:
            sample = job.record.sample
            writer.writerow([sample.sample_id, sample.label, sample.class_name,
                             str(job.output_path), job.prompt])
            results.publish(paths, sample.sample_id, sample.label, str(job.output_path))
    temporary.replace(round_paths.results)
    summary = dict(status="complete", generated=len(jobs), clip_filter=False,
                   source="reused_extended_manifest", results=str(round_paths.results))
    write_json(round_paths.summary, summary)
    return summary


def run(config, run_workers):
    records, contract = load_source(config)
    if config.dry_run:
        summary = dict(contract, status="dry_run", api_calls=0)
        print(summary, flush=True)
        return summary
    paths = prepare_replay(config, records, contract)
    plan = results.partition(paths, 1, records, config.generation.gpus)
    run_workers(paths, 1, config, sorted(set(plan.values())))
    prompts = read_json(paths.prompt)
    jobs = evaluation.build_jobs(paths, 1, config.generation, records, plan, prompts)
    summary = publish_inventory(paths, jobs)
    print(summary, flush=True)
    return summary
