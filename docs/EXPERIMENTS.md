# Chapter 3 experiments and data

This page records the experiment settings and numeric results reported in Chapter 3 of the thesis. It distinguishes generation settings from downstream classifier evaluation. Generated images and classifier checkpoints are not included in this repository.

## ImageNet-LT classification protocol

- Class groups are defined by original training counts: Head >100, Medium 21–100, Tail ≤20.
- The target count (N_t) is the number of training samples per class after augmentation. Generated images are only added to training; validation/test remain real and unchanged.
- Classifier: ResNet-50 with Balanced Softmax; 100 epochs; 224×224 input; original-image batch size 256; base learning rate 0.02; 10 warm-up epochs; momentum 0.9; weight decay 5e-4; FP32.
- Hardware reported for classifier experiments: 8× NVIDIA GeForce RTX 4090.
- Metrics are test Top-1 accuracy (%).

## Main results

| Method | Epoch | (N_t) | Overall | Head | Medium | Tail |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 100 | 0 | 48.59 | 61.50 | 46.75 | 20.47 |
| LTGC-Reimplement | 100 | 100 | 52.84 | 59.31 | 50.35 | 43.77 |
| LTGC-Reimplement | 100 | 100 × 1,000 classes | 55.40 | 62.40 | 52.77 | 45.36 |
| CGIE | 100 | 100 | 55.42 | 61.78 | 52.87 | 46.86 |
| CGIE | 100 | 300 | 57.72 | 63.86 | 54.97 | 50.33 |
| ChatDiff | 90 | 1,000 | 50.70 | 61.30 | 52.20 | 41.10 |
| ChatDiff | 200 | 1,000 | 57.30 | 65.10 | 55.80 | 44.70 |
| DiffuLT | 100 | 300 | 56.40 | 63.30 | 55.60 | 39.40 |
| SAU | 180 | 5–1,280 | 53.70 | 62.30 | 51.70 | 37.20 |
| DisCL | — | — | 41.30 | 52.70 | 37.70 | 21.40 |

Comparisons to other publications use their reported settings and should not be interpreted as a controlled re-run under a shared implementation.

## Component ablation, (N_t=100)

| Setting | Description model | Image model | CLIP gate | Overall | Head | Medium | Tail |
|---|---|---|---|---:|---:|---:|---:|
| A | Qwen3-8B-Instruct | SDXL-base-1.0-runtime-fp16 | No | 52.76 | 59.77 | 50.55 | 41.40 |
| B | DeepSeek-V4-Flash | SDXL-base-1.0-runtime-fp16 | No | 53.63 | 60.00 | 51.30 | 44.28 |
| C | DeepSeek-V4-Flash | FLUX.2 Klein 4B | No | 53.49 | 60.46 | 50.55 | 44.56 |
| D (CGIE) | DeepSeek-V4-Flash | FLUX.2 Klein 4B | Yes | 55.42 | 61.78 | 52.87 | 46.86 |

## Context matching ablation

| Reference selection | Overall | Head | Medium | Tail |
|---|---:|---:|---:|---:|
| Random class image | 53.77 | 60.98 | 50.93 | 43.88 |
| Different class, same parent (CGIE) | 55.42 | 61.78 | 52.87 | 46.86 |

## Data generation settings

| Method | Target | Model and settings | Generated data | Five-round pass rate | Elapsed time |
|---|---|---|---:|---:|---:|
| LTGC-Reimplement | 100 per class | Qwen3-VL-8B; Qwen3-8B at 0.75; SDXL runtime fp16, 4 steps, guidance 1.0, 1024×1024; CLIP 0.22 | 100,000 | 93.92% | ~30 h |
| CGIE | 100 per class | Qwen3-VL-8B; DeepSeek-V4-Flash at 0.7; FLUX.2 Klein 4B BF16, 4 steps, guidance 1.0, 256×256; CLIP 0.22 | 34,347 accepted | 97.32% | ~5 h |

The thesis reports the CGIE generation run used 8 GPUs. The L40 code host inventory observed for this release has 4× L40, so the reported time is not a runtime promise for the example configuration.

## CLIP threshold audit

The thesis sampled 478 generated candidates across score bins from 0.10 to 0.30 and manually judged class mismatch:

| Score range | Audited | Mismatched | Mismatch rate |
|---|---:|---:|---:|
| Below 0.22 | 278 | 104 | 37.41% |
| 0.22 and above | 200 | 28 | 14.00% |
| Total | 478 | 132 | 27.62% |

The threshold reduces, but does not eliminate, category mismatch. CLIP similarity does not guarantee fine-grained class correctness.

## Machine-readable data

- [`results/classification.csv`](../results/classification.csv): main downstream accuracy comparisons.
- [`results/component_ablation.csv`](../results/component_ablation.csv): description model, image model, and CLIP ablation.
- [`results/context_matching.csv`](../results/context_matching.csv): sibling versus random context.
- [`results/generation.csv`](../results/generation.csv): generation counts, pass rates, times, and settings.
- [`results/clip_audit.csv`](../results/clip_audit.csv): mismatch audit aggregates.
- [`results/description_diversity.csv`](../results/description_diversity.csv): CLIP text-embedding similarity aggregates.


## Description diversity

Cosine similarity between CLIP text embeddings was used to compare description relationships. Similarity is not a direct image-diversity metric.

| Source | Global similarity | Intra-class | Head | Medium | Tail |
|---|---:|---:|---:|---:|---:|
| ImageNet-LT | 0.283 | 0.691 | 0.691 | 0.686 | 0.683 |
| LTGC-Reimplement | 0.284 | 0.774 | 0.774 | 0.772 | 0.778 |
| CGIE | 0.306 | 0.771 | 0.769 | 0.770 | 0.774 |
