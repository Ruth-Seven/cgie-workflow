# CGIE public pipeline architecture

## Goal

Publish the thesis Chapter 3 Category-Guided Image Editing (CGIE) workflow as a small, runnable, documented repository. Keep the original L40 research implementation as the source of truth; adapt its filesystem assumptions and runtime setup without changing the method.

## Module boundaries

- `cgie/domain/`: typed records and pure semantic rules (class identity, parent/sibling constraints, target counts).
- `cgie/io/`: manifests, image paths, checkpoint and provenance persistence.
- `cgie/backends/`: adapters for the VLM/LLM APIs, FLUX.2 Klein image editing, and CLIP scoring. Model/API initialization lives here.
- `cgie/stages/`: parent mapping and description extraction, semantic extension, sibling reference sampling, image editing, CLIP filtering/refinement, final manifest construction.
- `cgie/pipeline.py`: top-level orchestration only; reads like a stage sequence.
- `configs/`: portable example config with environment variables and documented model/API requirements.
- `examples/`: tiny synthetic manifest and prompt records only; no ImageNet assets or private experiment outputs.
- `docs/`: behavior, architecture, reproducibility and L40 environment notes.

Filesystem I/O, business logic, model initialization, and reporting remain separate. Stage functions should be short and use dataclasses rather than nested domain dictionaries.

## Data flow

Real train image + fine class label -> normalized class/parent metadata -> source description -> sibling description context -> extended target description -> target image + sibling reference + edit instruction -> candidate image -> CLIP class-center score -> accepted image or bounded retry -> train-only augmented manifest.

Validation and test manifests pass through unchanged. The target image anchors class identity; sibling image provides compatible scene/action/composition context only.
