"""Runtime settings shared by the local text and CLIP model adapters."""
import os
from pathlib import Path


def _load_env_file():
    env_path = Path(__file__).with_name(".env")
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        value = line.strip()
        if value and not value.startswith("#") and "=" in value:
            key, setting = value.split("=", 1)
            os.environ.setdefault(key.strip(), setting.strip())


_load_env_file()

TEXT_LLM_MAX_TOKENS = int(os.getenv("CGIE_TEXT_MAX_TOKENS", "128"))
TEXT_LLM_TEMPERATURE = float(os.getenv("CGIE_TEXT_TEMPERATURE", "0.7"))
TEXT_LLM_MODEL_ID = os.getenv("CGIE_LOCAL_TEXT_MODEL", "Qwen/Qwen3-8B")
CLIP_BACKEND = os.getenv("CGIE_CLIP_BACKEND", "huggingface")
CLIP_MODEL_NAME = os.getenv("CGIE_CLIP_MODEL", "openai/clip-vit-large-patch14")
