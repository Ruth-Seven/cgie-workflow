"""Step2: extend each round task to a valid description + context scene.

Per-sample checkpoints make the step resumable; no signature guard, resume is
purely existence-based.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from utils import validate_description
from .configuration import ExtensionConfig
from .records import ExtendedSample
from .semantics import sample_semantic_label
from .storage import RunPaths, read_json, write_json
from .text_backend import DeepSeekBackend


def _extend_sample(round_paths, config, prompts, backend, sample):
    checkpoint = round_paths.checkpoints / f'{sample.sample_id}.json'
    failure = round_paths.failed / f'{sample.sample_id}.json'
    if checkpoint.exists():
        return ExtendedSample.from_dict(read_json(checkpoint))
    if failure.exists():
        return None
    for _ in range(config.max_attempts):
        result, inputs = backend.extend(sample)
        if (result and result[0]
                and validate_description(result[0], sample_semantic_label(sample))):
            scene = backend.scene(sample)
            record = dict(sample.to_dict(), extended_prompt=result[0],
                father_instances=[dict(sample.father.to_dict(),
                                       parent_category=sample.father.class_name.rsplit(" (", 1)[-1].rstrip(")"))],
                extension_inputs=inputs,
                target_instance=dict(label=sample.label, class_name=sample.class_name,
                    parent_category=sample.parent_category, image_path=sample.image_path,
                    descriptions=[sample.source_prompt]),
                context_scene=scene)
            write_json(checkpoint, record)
            return ExtendedSample(sample, result[0], scene)
    write_json(failure, dict(sample_id=sample.sample_id,
        reason=f'No valid extension after {config.max_attempts} attempts'))
    return None


def extend_round(paths: RunPaths, round_number, config: ExtensionConfig, prompts,
                 samples, max_cost_usd=None):
    round_paths = paths.round(round_number)
    round_paths.checkpoints.mkdir(parents=True, exist_ok=True)
    round_paths.failed.mkdir(parents=True, exist_ok=True)
    if max_cost_usd is not None:
        config = replace(config, max_cost_usd=max_cost_usd)
    backend = DeepSeekBackend(config, paths, prompts, logs_dir=round_paths.step2_logs)
    completed = {}
    with ThreadPoolExecutor(max_workers=config.workers) as pool:
        futures = {sample.sample_id: pool.submit(
            _extend_sample, round_paths, config, prompts, backend, sample)
            for sample in samples}
        for sample_id, future in futures.items():
            completed[sample_id] = future.result()
    records = [record for record in completed.values() if record is not None]
    write_json(round_paths.step2_manifest, [record.to_dict() for record in records])
    write_json(round_paths.step2_config, dict(model=config.model,
        workers=config.workers, max_attempts=config.max_attempts,
        max_cost_usd=float(config.max_cost_usd)))
    return records
