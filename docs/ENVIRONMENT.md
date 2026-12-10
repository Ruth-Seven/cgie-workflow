# Environment and hardware

## L40 code environment observed during preparation

| Component | Observed version/configuration |
|---|---|
| OS | Linux server (L40 host) |
| Python | 3.10.12 |
| PyTorch | 2.5.1+cu121 |
| CUDA runtime reported by PyTorch | 12.1 |
| Diffusers | 0.38.0 |
| Transformers | 5.12.1 |
| OpenAI Python SDK | 2.43.0 |
| GPUs visible on L40 | 4 × NVIDIA L40, 44.4 GiB each |
| Edit model | FLUX.2 Klein 4B, BF16 |
| VLM preparation | Qwen3-VL-8B-Instruct |
| Edit parameters | 4 steps, guidance 1.0, 256 × 256 |
| Text extension | DeepSeek-V4-Flash API, temperature 0.7 |
| Semantic gate | Hugging Face Transformers CLIP, cosine threshold 0.22 |

The reference environment inventory is distinct from the thesis result setting: Chapter 3 reports the full experiment on 8 × NVIDIA RTX 4090. Four L40s are the GPUs visible on the L40 host during this code inspection; matching the reported total runtime may require different hardware and parallelism.

## Requirements

- Linux and Python 3.10 are the directly observed setup. Other platforms have not been verified.
- Install a PyTorch build matching the local CUDA driver/runtime before the remaining requirements.
- FLUX.2 Klein 4B inference needs a CUDA GPU and several GiB of free VRAM; full-run memory depends on Diffusers, attention kernels, and other processes. The L40 reference has 44.4 GiB per GPU.
- Download or cache FLUX.2 Klein 4B and CLIP weights, or set their paths in config/environment. The demo dry-run requires no weights.
- Set `DEEPSEEK_API_KEY` for text extension. This step sends prompts/descriptions to the configured provider and incurs API usage.
- ImageNet-LT data must be obtained separately and its license followed. The repo has no training images.

## Version notes

`requirements.txt` records the L40-side Python package versions where practical. PyTorch is intentionally installed separately because CUDA wheel selection is host-specific. Package versions can change; if you update Diffusers or Transformers, verify that `Flux2KleinPipeline` and the selected CLIP checkpoint still load.
