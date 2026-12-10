"""Single integrated main: sample -> extend -> generate -> score -> refine loop.

All settings come from YAML. The on-disk layout encodes stage and round in
directory names (step1/, refine_001/step2, refine_001/step3, ...). Resume is
existence-based; there is no signature or settings guard.
"""

import argparse
from dataclasses import replace
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.augmentation import evaluation, extension, generation, replay, results, sampling
from pipeline.augmentation.configuration import PipelineConfig
from pipeline.augmentation.records import Target
from pipeline.augmentation.storage import RunPaths, read_json, write_json
from utils import load_prompts


def prepare(config):
    paths = RunPaths(config.run_dir)
    if paths.resolved.exists():
        previous = PipelineConfig.load(paths.resolved)
        if previous.sampling.category_strategy != config.sampling.category_strategy:
            raise ValueError("Reference strategy changed; use a new run_dir")
    paths.logs.mkdir(parents=True, exist_ok=True)
    paths.step1.mkdir(parents=True, exist_ok=True)
    if not paths.prompt.exists():
        import shutil

        shutil.copyfile(config.prompt_file, paths.prompt)
    config.save(paths.resolved)
    if not paths.sample_pool.exists():
        sampling.build_sample_pool(paths, config.source, config.sampling, config.sample_limit)
    elif not paths.step1_config.exists():
        write_json(
            paths.step1_config,
            dict(seed=config.sampling.seed, target_per_class=config.sampling.target_per_class),
        )
    return paths


def estimate(config):
    if config.reuse_extended_manifest:
        _, contract = replay.load_source(config)
        return dict(contract, expected_api_calls=0, estimated_no_cache_peak_usd=0)
    paths = RunPaths(config.run_dir)
    if paths.sample_pool.exists():
        count = len(read_json(paths.sample_pool))
    else:
        count = config.sampling.target_per_class
    return dict(
        samples=count,
        expected_api_calls=count * 2,
        estimated_no_cache_peak_usd=count * (500 * 0.44 + 80 * 1.32) / 1e6,
        model=config.extension.model,
        note="Planning estimate; actual usage is recorded by the DeepSeek ledger.",
    )


def next_round(states):
    round_number = 0
    for state in states.values():
        for attempt in state.get("attempts", []):
            round_number = max(round_number, attempt.get("round", 0))
    return round_number + 1 if round_number else 1


def _ledger_cost(path):
    try:
        return float(path.read_text().strip() or "0")
    except (FileNotFoundError, ValueError):
        return 0.0


def round_budget_cap(paths, config, round_number):
    """Return this round's ledger cap while enforcing one global run cap."""
    ledger = paths.round(round_number).step2_logs / "deepseek_cost_usd.txt"
    current_spent = _ledger_cost(ledger)
    total_spent = sum(
        _ledger_cost(path) for path in paths.logs.glob("refine_*/logs/step2/logs/deepseek_cost_usd.txt")
    )
    other_rounds_spent = total_spent - current_spent
    per_round_cap = (
        config.extension.max_cost_usd if round_number == 1 else config.refine.max_cost_usd
    )
    global_cap_for_round = config.extension.max_cost_usd - other_rounds_spent
    return max(0.0, min(per_round_cap, global_cap_for_round))


def run_generate_workers(paths, round_number, config, gpus):
    script = Path(__file__).resolve()
    cwd = script.parents[1]
    processes = []
    for gpu in gpus:
        log_dir = paths.round(round_number).step3_logs
        log_dir.mkdir(parents=True, exist_ok=True)
        with (log_dir / f"gpu_{gpu}.log").open("a") as log:
            process = subprocess.Popen(
                [
                    sys.executable,
                    str(script),
                    "--config",
                    str(paths.resolved),
                    "--worker",
                    f"generate:{gpu}",
                    "--round",
                    str(round_number),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=cwd,
                env=dict(os.environ, PYTHONUNBUFFERED="1"),
            )
            processes.append((gpu, process))
    failures = [gpu for gpu, process in processes if process.wait() != 0]
    if failures:
        raise RuntimeError(
            f"generate workers failed on gpus {failures}; see refine_{round_number:03d}/step3/logs"
        )


def run(config):
    if config.reuse_extended_manifest:
        return replay.run(config, run_generate_workers)
    paths = prepare(config)
    if config.dry_run:
        print(estimate(config))
        return
    prompts = load_prompts(str(paths.prompt))
    targets = [Target.from_dict(row) for row in read_json(paths.sample_pool)]
    by_id = {target.sample_id: target for target in targets}
    states = results.load_states(paths)
    pending = [target for target in targets if not states.get(target.sample_id, {}).get("passed")]
    if not pending:
        print(_summary(states, len(targets)))
        return

    round_number = next_round(states)
    while pending and round_number <= config.refine.max_rounds:
        last_father = {
            sid: (state["attempts"][-1].get("father_image") if state.get("attempts") else None)
            for sid, state in states.items()
        }
        tasks = sampling.build_round_tasks(paths, round_number, config, pending, last_father)
        cost = round_budget_cap(paths, config, round_number)
        if cost <= 0:
            print(f"DeepSeek global budget exhausted before round {round_number}")
            break
        completed = extension.extend_round(
            paths, round_number, config.extension, prompts, tasks, max_cost_usd=cost
        )
        if not completed:
            break
        plan = results.partition(paths, round_number, completed, config.generation.gpus)
        run_generate_workers(paths, round_number, config, sorted(set(plan.values())))
        jobs = evaluation.build_jobs(
            paths, round_number, config.generation, completed, plan, prompts
        )
        scores = evaluation.score_jobs(paths, round_number, config.generation, jobs)
        by_sample = {job.record.sample.sample_id: (job, score) for job, score in zip(jobs, scores)}

        remaining = []
        for task in tasks:
            sid = task.sample_id
            state = states.get(sid, {}).copy()
            if sid not in by_sample:
                state.setdefault("attempts", [])
                state.setdefault("dropped", False)
                results.record_state(paths, sid, state)
                states[sid] = state
                remaining.append(by_id[sid])
                continue
            job, score = by_sample[sid]
            attempts = state.get("attempts", [])
            if not any(attempt.get("round") == round_number for attempt in attempts):
                attempts.append(
                    dict(
                        round=round_number,
                        score=float(score),
                        seed=task.generation_seed,
                        father_label=task.father.label,
                        father_image=task.father.image_path,
                        description=job.record.description,
                        prompt=job.prompt,
                    )
                )
            state["attempts"] = attempts
            if score >= config.generation.clip_threshold:
                state["passed"] = True
                state["accepted_round"] = round_number
                results.publish(paths, sid, task.label, str(job.output_path))
            else:
                results.publish_failed(paths, sid, task.label, str(job.output_path))
            results.record_state(paths, sid, state)
            states[sid] = state
            if not state.get("passed"):
                remaining.append(by_id[sid])

        if not remaining:
            break
        pending = remaining
        round_number += 1

    print(results.failed_report(paths, config.generation.clip_threshold))
    print(_summary(states, len(targets)))


def _summary(states, total):
    passed = sum(1 for state in states.values() if state.get("passed"))
    dropped = sum(1 for state in states.values() if state.get("dropped"))
    return dict(total=total, passed=passed, pending=total - passed - dropped, dropped=dropped)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "operation", nargs="?", default="run", choices=["run", "sample", "estimate", "report", "generate"]
    )
    parser.add_argument("--config", required=True, help="Pipeline YAML file")
    parser.add_argument("--extension-category-strategy", choices=["sibling", "random"],
                        help="Reference class selection (overrides sampling.category_strategy)")
    parser.add_argument("--dry-run", action="store_true", help="Validate jobs without loading models")
    parser.add_argument("--worker", help="Internal worker spec, e.g. generate:<gpu>")
    parser.add_argument("--round", type=int, help="Round number for a worker")
    args = parser.parse_args()
    config = PipelineConfig.load(args.config)
    if args.extension_category_strategy:
        config = replace(config, sampling=replace(
            config.sampling, category_strategy=args.extension_category_strategy))
    if args.dry_run:
        config = replace(config, dry_run=True)
    if args.worker:
        kind, value = args.worker.split(":", 1)
        if kind == "generate":
            paths = RunPaths(config.run_dir)
            prompts = load_prompts(str(paths.prompt))
            generation.generate_gpu(
                paths, args.round, config.generation, int(value), prompts, dry_run=config.dry_run
            )
            return
        raise ValueError(f"unknown worker spec: {args.worker}")
    if args.operation == "generate":
        if not config.reuse_extended_manifest:
            raise ValueError("generate requires reuse_extended_manifest")
        replay.run(config, run_generate_workers)
    elif args.operation == "estimate":
        print(estimate(config))
    elif args.operation == "sample":
        prepare(config)
        print("sample pool ready")
    elif args.operation == "report":
        paths = RunPaths(config.run_dir)
        if config.reuse_extended_manifest:
            summary = paths.round(1).summary
            print(read_json(summary) if summary.exists() else {"status": "not_complete"})
        else:
            print(results.failed_report(paths, config.generation.clip_threshold))
    else:
        run(config)


if __name__ == "__main__":
    main()
