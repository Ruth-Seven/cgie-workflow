# CGIE: Category-Guided Image Editing for Long-Tailed Recognition

CGIE is a data-generation project for long-tailed image classification. It builds synthetic **training** images by editing a real target image with guidance from a real image in a sibling class. The target image anchors class identity; the sibling image contributes compatible scene and composition context. CLIP filters candidates before they enter the augmented training manifest.

This repository publishes the Chapter 3 workflow and generation code for the thesis **“面向长尾识别的大模型驱动的数据增强与对比学习研究”**. It does not redistribute ImageNet-LT, model weights, generated images, or the downstream classifier training code.

## Project goal

Given a long-tailed training set, produce class-preserving synthetic images to fill classes up to a chosen target count `N_t`. Keep validation and test data unchanged. Define Head, Medium, and Tail from original training counts: Head >100, Medium 21–100, Tail ≤20.

## Method

![CGIE pipeline](docs/cgie-workflow.png)

1. Qwen3-VL assigns parent categories from several real images per class and describes real training images.
2. The sampler selects targets for classes below `N_t` and draws a real image from a different class with the same parent category.
3. DeepSeek-V4-Flash extends the target description using sibling description context. Target identity and defining features stay fixed; sibling-specific anatomy and appearance must not transfer.
4. FLUX.2 Klein 4B edits the target image using the sibling image as context.
5. CLIP scores the candidate against `A photo of <class> (<parent>).` Candidates with cosine similarity ≥0.22 are accepted. Rejected candidates return to description extension with a new sibling reference, up to the configured round limit.
6. Accepted images are added to the training data only.

See [data and manifest formats](docs/DATA.md), [environment details](docs/ENVIRONMENT.md), [method behavior](docs/BEHAVIOR.md), and the [oystercatcher example](examples/oystercatcher.md).

## Chapter 3 experiment results

### ImageNet-LT classification

Balanced Softmax ResNet-50, 100 epochs, 224×224 input; the reported training run used 8× NVIDIA RTX 4090. Values are Top-1 accuracy (%). (N_t) is the target training samples per class.

| Method | Epochs | `N_t` | Overall | Head | Medium | Tail |
|---|---:|---:|---:|---:|---:|---:|
| Real-data baseline | 100 | 0 | 48.59 | 61.50 | 46.75 | 20.47 |
| LTGC-Reimplement | 100 | 100 | 52.84 | 59.31 | 50.35 | 43.77 |
| LTGC-Reimplement | 100 | 100 (all 1,000 classes) | 55.40 | 62.40 | 52.77 | 45.36 |
| CGIE | 100 | 100 | 55.42 | 61.78 | 52.87 | 46.86 |
| **CGIE** | **100** | **300** | **57.72** | **63.86** | **54.97** | **50.33** |

The `N_t=100` run produced 34,347 accepted CGIE images for classes with fewer than 100 original training images. The `N_t=300` result is from the larger-scale ImageNet-LT run. These are thesis-reported results; this repository contains the image-generation pipeline, not the classifier training implementation or trained checkpoints.

### Component ablation (`N_t=100`)

| Setting | Description extension | Image model | CLIP gate | Overall | Head | Medium | Tail |
|---|---|---|---|---:|---:|---:|---:|
| A | Qwen3-8B-Instruct | SDXL | Off | 52.76 | 59.77 | 50.55 | 41.40 |
| B | DeepSeek-V4-Flash | SDXL | Off | 53.63 | 60.00 | 51.30 | 44.28 |
| C | DeepSeek-V4-Flash | FLUX.2 Klein 4B | Off | 53.49 | 60.46 | 50.55 | 44.56 |
| D (CGIE) | DeepSeek-V4-Flash | FLUX.2 Klein 4B | On | 55.42 | 61.78 | 52.87 | 46.86 |

Removing the same-parent constraint reduced accuracy from 55.42/61.78/52.87/46.86 to 53.77/60.98/50.93/43.88 (Overall/Head/Medium/Tail).

### Generation and quality-control settings

| Stage | Setting reported in Chapter 3 |
|---|---|
| Parent categories and image descriptions | Qwen3-VL-8B-Instruct |
| Description extension | DeepSeek-V4-Flash, temperature 0.7 |
| Image editing | FLUX.2 Klein 4B, BF16, 4 steps, guidance 1.0, 256×256 |
| CLIP semantic gate | Threshold 0.22 |
| Target count | 100 images per class |
| Generation run | 8 GPUs, about 5 hours, 34,347 accepted images |
| Five-round CLIP pass rate | 97.32% |

The threshold audit sampled 478 candidates: 132 were judged class-mismatched (27.62%). Below 0.22, 104/278 were mismatched (37.41%); at or above 0.22, 28/200 were mismatched (14%). CLIP is a quality gate, not a guarantee of fine-grained correctness.

The CLIP text-embedding description-diversity analysis reported global/intra-class cosine similarity of 0.306/0.771 for CGIE, compared with 0.283/0.691 for real ImageNet-LT captions and 0.284/0.774 for LTGC-Reimplement. Lower within-class similarity indicates more diverse descriptions; generated descriptions remain more similar within a class than the original real captions. Full group values are in [`results/description_diversity.csv`](results/description_diversity.csv).

Machine-readable result tables are in [`results/`](results/); methodology and limitations are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Quick start

### 1. Run the included CPU-only wiring check

This confirms that config and sample manifests load. It does not download models or generate images.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install PyYAML tqdm Pillow
python pipeline/pipeline_flux.py run --config configs/demo.yaml --dry-run
```

### 2. Prepare a GPU environment

The directly observed L40 software environment was Python 3.10.12, PyTorch 2.5.1+cu121, Diffusers 0.38.0, Transformers 5.12.1, and OpenAI SDK 2.43.0. Four NVIDIA L40 GPUs (44.4 GiB each) were visible on that host. The thesis classification experiment used 8× RTX 4090; hardware/runtime settings differ.

Install a PyTorch wheel matched to your driver/CUDA using the [PyTorch install selector](https://pytorch.org/get-started/locally/), then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
cp .env.example .env
```

Set `DEEPSEEK_API_KEY` in `.env`. Make the Qwen3-VL, FLUX.2 Klein 4B, and CLIP weights available locally or through Hugging Face. Model access terms apply.

### 3. Prepare training inputs

Export a CSV with `label,image_path` columns and a JSON mapping numeric labels to readable class names. If the CSV has a `split` column, every row must be `train`. Preparation image paths are resolved from the directory where you run the command. Paths in the generation YAML are resolved relative to that YAML file. Do not include validation or test images.

```bash
python pipeline/prepare_inputs.py parents \
  --manifest data/train_manifest.csv \
  --class-names data/class_names.json \
  --output data/class_semantics.raw.json \
  --vlm-model /models/Qwen3-VL-8B-Instruct
```

Review and canonicalize synonymous parent labels into the 50 parent groups used in the thesis, saving the reviewed mapping as `data/class_semantics.json`. Then describe the real training images:

```bash
python pipeline/prepare_inputs.py descriptions \
  --manifest data/train_manifest.csv \
  --class-mapping data/class_semantics.json \
  --progress data/description-progress \
  --output data/descriptions.csv \
  --vlm-model /models/Qwen3-VL-8B-Instruct
```

The description stage can resume from its `success_gpu0.csv` progress file. The parent-mapping review is deliberate: consistent parent labels determine which classes can share context images.

### 4. Configure and generate

Edit `configs/imagenet-lt.example.yaml` with your input/output paths and model locations. Its defaults target four GPUs; change `generation.gpus` to the visible device indices on your machine. Ensure:

- `source.descriptions` points to `data/descriptions.csv`;
- `source.progress` points to `data/description-progress`;
- `source.class_mapping` points to `data/class_semantics.json`;
- `generation.model_path` points to the FLUX.2 Klein 4B checkpoint;
- `run_dir` is a new writable directory.

Estimate API usage and start the run:

```bash
python pipeline/pipeline_flux.py estimate --config configs/imagenet-lt.example.yaml
python pipeline/pipeline_flux.py run --config configs/imagenet-lt.example.yaml
```

Accepted candidates are written under `run_dir/output/train/`; rejected candidates and scores are recorded for review. A full generation run needs GPU memory, model downloads/access, ImageNet-LT data, and DeepSeek API usage. The small CPU demo is only a wiring check.

## Repository scope

This project provides VLM input preparation and synthetic image generation/filtering. It does not include ImageNet-LT, model weights, generated datasets, or the Balanced Softmax classifier training/evaluation code used to obtain the reported accuracy table. Follow the dataset, model, and provider licenses/terms. Code license: [MIT](LICENSE).
