"""CLIP scoring of a round's rendered candidates, independent of synthesis."""
import csv
from collections import Counter
from .records import GenerationJob
from .semantics import clip_text
from .storage import write_json


def build_jobs(paths, round_number, config, records, plan, prompts):
    from .prompts import generation_prompt
    round_paths = paths.round(round_number)
    templates = prompts.get('generate', {})
    jobs = []
    for record in records:
        gpu = plan[record.sample.sample_id]
        jobs.append(GenerationJob(record, generation_prompt(record, config, templates),
             round_paths.image(gpu, record.sample.sample_id, record.sample.label),
             round_paths.metadata(gpu, record.sample.sample_id, record.sample.label),
             config.two_references, text_only=config.backend == "sdxl"))
    return jobs


def score_jobs(paths, round_number, config, jobs, score_batch=None):
    if score_batch is None:
        from model.clip_score import score_batch
    round_paths = paths.round(round_number)
    scores = []
    for start in range(0, len(jobs), config.clip_batch_size):
        batch = jobs[start:start + config.clip_batch_size]
        scores.extend(score_batch([str(job.output_path) for job in batch],
                                  [clip_text(job.record.sample) for job in batch]))
    with round_paths.results.open('w', newline='') as target:
        writer = csv.writer(target)
        writer.writerow(['sample_id', 'label', 'class_name', 'clip_score',
                         'passes_threshold', 'image_path', 'prompt'])
        for job, score in zip(jobs, scores):
            writer.writerow((job.record.sample.sample_id, job.record.sample.label,
                job.record.sample.class_name, score,
                score >= config.clip_threshold, str(job.output_path), job.prompt))
    summary = dict(round=round_number, generated=len(jobs),
        counts=dict(Counter(job.record.sample.label for job in jobs)),
        clip_threshold=config.clip_threshold,
        clip_passed=sum(score >= config.clip_threshold for score in scores))
    write_json(round_paths.summary, summary)
    return scores
