"""Strict YAML configuration; stages receive typed settings, never argparse namespaces."""

from dataclasses import asdict, dataclass, field
import os
from pathlib import Path

import yaml


@dataclass(frozen=True)
class SourceConfig:
    descriptions: str
    progress: str
    class_mapping: str


@dataclass(frozen=True)
class SamplingConfig:
    target_per_class: int = 100
    seed: int = 20260903
    category_strategy: str = "sibling"


@dataclass(frozen=True)
class ExtensionConfig:
    workers: int = 48
    model: str = "deepseek-v4-flash"
    max_cost_usd: float = 24
    max_attempts: int = 3
    max_tokens: int = 100
    temperature: float = 0.7
    scene_max_tokens: int = 40
    scene_temperature: float = 0.2


@dataclass(frozen=True)
class GenerationConfig:
    model_path: str = os.getenv("CGIE_FLUX_MODEL", "black-forest-labs/FLUX.2-klein-4B")
    backend: str = "flux-klein"
    gpus: list[int] = field(default_factory=lambda: [1, 2, 3, 4, 5, 6, 7])
    size: int = 256
    output_size: int | None = None
    steps: int = 4
    guidance: float = 1.0
    two_references: bool = True
    prompt_style: str = "short"
    batch_size: int = 1
    clip_threshold: float = 0.22
    clip_batch_size: int = 5
    kontext_blocks_per_group: int = 29


@dataclass(frozen=True)
class RefineConfig:
    max_rounds: int = 10
    seed_stride: int = 1_000_000
    api_workers: int = 32
    max_cost_usd: float = 5.0


@dataclass(frozen=True)
class PipelineConfig:
    run_dir: str
    source: SourceConfig
    prompt_file: str
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    extension: ExtensionConfig = field(default_factory=ExtensionConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    refine: RefineConfig = field(default_factory=RefineConfig)
    sample_limit: int | None = None
    dry_run: bool = False
    reuse_extended_manifest: str | None = None

    @classmethod
    def load(cls, path):
        path = Path(path).resolve()
        data = yaml.safe_load(path.read_text())
        result = cls.from_dict(data)

        def resolve(value):
            p = Path(os.path.expandvars(str(value))).expanduser()
            return str((path.parent / p).resolve()) if not p.is_absolute() else str(p)

        data = result.to_dict()
        if result.reuse_extended_manifest:
            data["reuse_extended_manifest"] = resolve(result.reuse_extended_manifest)
        data["run_dir"] = resolve(result.run_dir)
        data["prompt_file"] = resolve(result.prompt_file)
        data["source"] = {key: resolve(value) for key, value in data["source"].items()}
        data["generation"]["model_path"] = resolve(result.generation.model_path)
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        for key, kind in [
            ("source", SourceConfig),
            ("sampling", SamplingConfig),
            ("extension", ExtensionConfig),
            ("generation", GenerationConfig),
            ("refine", RefineConfig),
        ]:
            if key in data:
                data[key] = kind(**data[key])
        result = cls(**data)
        result.validate()
        return result

    def validate(self):
        if self.sampling.category_strategy not in ("sibling", "random"):
            raise ValueError("sampling.category_strategy must be sibling or random")
        if self.extension.workers < 1 or self.extension.max_cost_usd <= 0:
            raise ValueError("extension.workers and max_cost_usd must be positive")
        if self.extension.model != "deepseek-v4-flash":
            raise ValueError(
                "This pipeline is configured for the approved deepseek-v4-flash backend"
            )
        if self.generation.backend not in ("flux-klein", "flux-kontext", "sdxl"):
            raise ValueError("generation.backend must be flux-klein, flux-kontext or sdxl")
        if self.generation.backend == "sdxl" and self.generation.two_references:
            raise ValueError("SDXL text-to-image requires two_references: false")
        if self.generation.size <= 0 or self.generation.size % 8:
            raise ValueError("generation.size must be positive and divisible by 8")
        if self.generation.output_size is not None and self.generation.output_size < 1:
            raise ValueError("generation.output_size must be positive")
        if self.generation.steps < 1:
            raise ValueError("generation.steps must be positive")
        if self.sample_limit is not None and self.sample_limit < 1:
            raise ValueError("sample_limit must be positive")
        if not self.generation.gpus or len(set(self.generation.gpus)) != len(self.generation.gpus):
            raise ValueError("generation.gpus must be a nonempty list of distinct GPU indices")
        if self.generation.batch_size != 1:
            raise ValueError("Multi-reference inference currently supports batch_size: 1")
        if self.refine.max_rounds < 1 or self.refine.seed_stride <= 0:
            raise ValueError("refine.max_rounds must be positive and seed_stride positive")

    def to_dict(self):
        return asdict(self)

    def save(self, path):
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True))
