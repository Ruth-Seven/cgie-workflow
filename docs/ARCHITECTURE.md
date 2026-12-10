# CGIE public pipeline architecture

## Goal

Publish the thesis Chapter 3 Category-Guided Image Editing (CGIE) workflow as a small, runnable, documented repository. Keep the original L40 research implementation as the source of truth; adapt its filesystem assumptions and runtime setup without changing the method.

## Module boundaries

- `pipeline/augmentation/records.py`: typed records for target images, sibling references, descriptions, and generation jobs.
- `pipeline/augmentation/sampling.py`: class-parent pools, deterministic sibling selection, and target counts.
- `model/vision_lmm.py`, `model/text_llm.py`, `pipeline/augmentation/image_backend.py`, `model/clip_score.py`: model/API initialization and inference adapters.
- `pipeline/prepare_inputs.py`: parent mapping and source-image descriptions.
- `pipeline/pipeline_flux.py`: top-level generation orchestration over sampling, extension, editing, CLIP filtering, and retry rounds.
- `pipeline/augmentation/storage.py` and `results.py`: checkpoints, manifests, and reporting.
- `configs/`: portable example config with environment variables and documented model/API requirements.
- `examples/`: tiny synthetic manifest and prompt records only; no ImageNet assets or private experiment outputs.
- `docs/`: behavior, architecture, reproducibility and L40 environment notes.

Filesystem I/O, business logic, model initialization, and reporting remain separate. Stage functions should be short and use dataclasses rather than nested domain dictionaries.

## Data flow

Real train image + fine class label -> normalized class/parent metadata -> source description -> sibling description context -> extended target description -> target image + sibling reference + edit instruction -> candidate image -> CLIP class-center score -> accepted image or bounded retry -> train-only augmented manifest.

Validation and test manifests pass through unchanged. The target image anchors class identity; sibling image provides compatible scene/action/composition context only.
