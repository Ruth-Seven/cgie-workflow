"""Step3: render round tasks to images with Flux and record per-sample metadata.

Resume is existence-based: a candidate image + metadata present means done.
"""
import os
import time

from PIL import Image

from .configuration import GenerationConfig
from .image_backend import DiffusersBackend
from .prompts import generation_prompt
from .records import ExtendedSample, GenerationJob
from .storage import RunPaths, read_json, write_json


def generation_settings(config):
    settings = dict(model=config.model_path, steps=config.steps,
                    guidance_scale=config.guidance, width=config.size,
                    height=config.size, output_width=config.output_size or config.size,
                    output_height=config.output_size or config.size, dtype='float16' if config.backend == 'sdxl' else 'bfloat16',
                    backend=config.backend)
    if config.backend == 'sdxl':
        settings.update(input_mode='text_only', prompt_source='extended_prompt')
        return settings
    if config.size < 1024:
        settings.update(reference_max_edge=config.size, reference_auto_resize=False)
    if config.two_references:
        settings['input_mode'] = 'target_plus_same_parent_image_and_description'
        if config.prompt_style == 'short':
            settings['context_prompt_style'] = 'short_exclude_image2_subject_scene_only'
    return settings


def prepare_output_image(image, config):
    if image.size != (config.size, config.size):
        raise ValueError(f'Unexpected inference size: {image.size}')
    output_size = config.output_size or config.size
    if output_size == config.size:
        return image
    return image.resize((output_size, output_size), Image.Resampling.LANCZOS)


def load_records(paths, round_number, gpu):
    round_paths = paths.round(round_number)
    return [ExtendedSample.from_dict(row)
            for row in read_json(round_paths.step3_tasks(gpu))]


def generate_gpu(paths: RunPaths, round_number, config: GenerationConfig, gpu,
                 prompts, dry_run=False):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    round_paths = paths.round(round_number)
    records = load_records(paths, round_number, gpu)
    templates = prompts.get('generate', {})
    jobs = [GenerationJob(record, generation_prompt(record, config, templates),
             round_paths.image(gpu, record.sample.sample_id, record.sample.label),
             round_paths.metadata(gpu, record.sample.sample_id, record.sample.label),
             config.two_references, text_only=config.backend == "sdxl") for record in records]
    if dry_run:
        print(f'[{config.backend}] dry-run validated {len(jobs)} records on gpu {gpu}')
        return jobs
    settings = generation_settings(config)
    if records and records[0].sample.extra.get("extension_category_strategy") == "random":
        settings["extension_category_strategy"] = "random"
        if config.two_references:
            settings["input_mode"] = "target_plus_random_class_image_and_description"
    round_paths.step3.mkdir(parents=True, exist_ok=True)
    write_json(round_paths.step3_config, settings)
    backend = DiffusersBackend(config)
    try:
        for job in jobs:
            if job.output_path.exists() and job.metadata_path.exists():
                continue
            start = time.perf_counter()
            result = backend.render(job)
            output_image = prepare_output_image(result.image, config)
            job.output_path.parent.mkdir(parents=True, exist_ok=True)
            output_image.save(job.output_path)
            elapsed = time.perf_counter() - start
            write_json(job.metadata_path, dict(job.to_dict(), settings=settings,
                runtime=backend.runtime, elapsed_seconds=elapsed,
                peak_gpu_allocated_gib=result.peak_memory_gib))
            print(f'[{config.backend}] generated {job.record.sample.sample_id} '
                  f'in {elapsed:.1f}s -> {job.output_path}', flush=True)
    finally:
        backend.close()
    return jobs
