# Chapter 3: experiments

This page contains the main ImageNet-LT classification experiment and the multi-component ablation reported in Chapter 3. Accuracy values are test Top-1 (%). The classifier results are thesis-reported; classifier training code and checkpoints are not included here.

## Main experiment

Protocol: Balanced Softmax ResNet-50, 100 epochs, 224×224 input, batch size 256, learning rate 0.02, 10 warm-up epochs, momentum 0.9, weight decay 5e-4, FP32, 8× NVIDIA RTX 4090. Head/Medium/Tail groups use original class counts: >100, 21–100, and ≤20.

| Method | Epochs | N_t | Overall | Head | Medium | Tail |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 100 | 0 | 48.59 | 61.50 | 46.75 | 20.47 |
| LTGC-Reimplement | 100 | 100 | 52.84 | 59.31 | 50.35 | 43.77 |
| LTGC-Reimplement | 100 | 100 (all 1,000 classes) | 55.40 | 62.40 | 52.77 | 45.36 |
| CGIE | 100 | 100 | 55.42 | 61.78 | 52.87 | 46.86 |
| CGIE | 100 | 300 | 57.72 | 63.86 | 54.97 | 50.33 |
| ChatDiff | 90 | 1,000 | 50.70 | 61.30 | 52.20 | 41.10 |
| ChatDiff | 200 | 1,000 | 57.30 | 65.10 | 55.80 | 44.70 |
| DiffuLT | 100 | 300 | 56.40 | 63.30 | 55.60 | 39.40 |
| SAU | 180 | 5–1,280 | 53.70 | 62.30 | 51.70 | 37.20 |
| DisCL | — | — | 41.30 | 52.70 | 37.70 | 21.40 |

Comparative-method values are reported from their respective publications, not re-runs with this repository. CGIE at N_t=100 produced 34,347 accepted training images for classes with fewer than 100 original samples.

## Multi-component ablation (N_t=100)

| Setting | Description model | Image model | CLIP filter | Overall | Head | Medium | Tail |
|---|---|---|---|---:|---:|---:|---:|
| A | Qwen3-8B-Instruct | SDXL-base-1.0-runtime-fp16 | No | 52.76 | 59.77 | 50.55 | 41.40 |
| B | DeepSeek-V4-Flash | SDXL-base-1.0-runtime-fp16 | No | 53.63 | 60.00 | 51.30 | 44.28 |
| C | DeepSeek-V4-Flash | FLUX.2 Klein 4B | No | 53.49 | 60.46 | 50.55 | 44.56 |
| D (CGIE) | DeepSeek-V4-Flash | FLUX.2 Klein 4B | Yes | 55.42 | 61.78 | 52.87 | 46.86 |

## CGIE generation settings

Qwen3-VL-8B-Instruct for parent categories and image descriptions; DeepSeek-V4-Flash at temperature 0.7 for description extension; FLUX.2 Klein 4B in BF16 at 4 steps, guidance 1.0, and 256×256; CLIP threshold 0.22; target count 100 per class. The thesis reports about five hours on eight GPUs; the L40 host available during release preparation had four L40 GPUs, so elapsed time will differ.

## Machine-readable results

- [Main classification results](../results/classification.csv)
- [Multi-component ablation](../results/component_ablation.csv)
