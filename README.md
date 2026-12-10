# CGIE: Category-Guided Image Editing

Research implementation of the Chapter 3 CGIE pipeline for long-tailed image classification. The method keeps the target class grounded in a real target image, uses a real sibling-class image as compatible context, edits with a text instruction, then applies a CLIP class-semantic gate before adding samples to the training manifest.

**Thesis:** “面向长尾识别的大模型驱动的数据增强与对比学习研究”, Chapter 3. The L40 implementation is published here as a standalone workflow. The ImageNet-LT dataset and model weights are not included.

## Workflow

![CGIE workflow from the thesis](docs/cgie-workflow.png)

1. Prepare a fine-class to parent-category mapping and one-sentence descriptions for real training images.
2. Choose target images for classes below the requested per-class count.
3. Sample a different real class under the same parent category as sibling context.
4. Extend the target description with sibling description context while retaining target identity and features.
5. Edit using the target image, sibling reference image, and instruction.
6. Score the candidate against `A photo of <class> (<parent>).` with CLIP. Keep candidates scoring at least `0.22`; retry rejected items with a fresh description/reference.
7. Add accepted images to the training manifest only. Keep validation and test data unchanged.

See the [architecture](docs/ARCHITECTURE.md), [behavior contract](docs/BEHAVIOR.md), [data preparation](docs/DATA.md), and [environment notes](docs/ENVIRONMENT.md). The thesis example is documented in [examples/oystercatcher.md](examples/oystercatcher.md).

`pipeline/prepare_inputs.py` implements the Qwen3-VL parent-category and image-description steps. See [data preparation](docs/DATA.md) for commands and the CSV input schema.

## Quick start: validate a checkout

Requires Python 3.10 or newer for the lightweight config/pipeline check. The command below reads the included tiny synthetic inputs, builds the target pool, and exits before loading any model or calling an API:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install PyYAML tqdm Pillow
python pipeline/pipeline_flux.py run --config configs/demo.yaml --dry-run
```

This checks the data/config wiring only. It does not generate images. The tiny PPM drawings are synthetic examples, not ImageNet images.

## Full generation

Full inference requires CUDA, a Hugging Face-accessible FLUX.2 Klein 4B checkpoint, DeepSeek-V4-Flash API access, a local or downloadable CLIP checkpoint, and real-image manifests. Set credentials in a local `.env` copied from `.env.example`; `.env` is ignored by Git.

Install the CUDA-matched PyTorch wheel first (see [PyTorch installation selector](https://pytorch.org/get-started/locally/)), then install `requirements.txt`. Edit `configs/imagenet-lt.example.yaml` to point to your own source descriptions, class mapping, progress CSVs, model checkpoints, and output directory. The runner consumes the outputs of the Qwen3-VL image-semantics preparation stage; see [data preparation](docs/DATA.md) for its required schema.

```bash
cp .env.example .env
# Edit .env and configs/imagenet-lt.example.yaml for your machine.
python pipeline/pipeline_flux.py estimate --config configs/imagenet-lt.example.yaml
python pipeline/pipeline_flux.py run --config configs/imagenet-lt.example.yaml
```

The estimate is advisory; inference usage and cost depend on model/API behavior and retries. Use a new `run_dir` when changing source data or generation settings. The pipeline checkpoints per stage and per sample so a stopped run can resume.

## L40 research result

Chapter 3 reports Qwen3-VL-8B-Instruct for image semantics, DeepSeek-V4-Flash (temperature 0.7) for description extension, FLUX.2 Klein 4B (BF16, 4 steps, guidance 1.0, 256×256) for editing, and CLIP threshold 0.22. The reported ImageNet-LT run used eight GPUs, produced 34,347 accepted images for classes with fewer than 100 real samples, and had a 97.32% pass rate over five rounds. This is a recorded experiment, not a runtime guarantee.

## License and data

Code is released under the MIT License. The ImageNet-LT images, generated training data, model weights, and provider services are not redistributed here; follow their respective terms.
