"""Filesystem contract. Stage and round are encoded by directories, not filename prefixes."""

import json
import os
from dataclasses import dataclass
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    os.replace(temp, path)


@dataclass(frozen=True)
class RunPaths:
    root: Path

    def __post_init__(self):
        object.__setattr__(self, "root", Path(self.root))

    @property
    def logs(self):
        return self.root / "logs"

    @property
    def prompt(self):
        return self.root / "prompt.json"

    @property
    def resolved(self):
        return self.logs / "pipeline.resolved.yaml"

    @property
    def step1(self):
        return self.logs / "step1"

    @property
    def sample_pool(self):
        return self.step1 / "sample_pool.json"

    @property
    def father_pool(self):
        return self.step1 / "father_pool.json"

    @property
    def step1_config(self):
        return self.step1 / "config.json"

    @property
    def step1_logs(self):
        return self.step1 / "logs"

    @property
    def state(self):
        return self.logs / "state"

    @property
    def output(self):
        return self.root / "output"

    @property
    def train(self):
        return self.output / "train"

    def round(self, number):
        return RoundPaths(self.logs / f"refine_{number:03d}")

    def state_file(self, sample_id):
        return self.state / f"{sample_id}.json"


@dataclass(frozen=True)
class RoundPaths:
    root: Path

    def __post_init__(self):
        object.__setattr__(self, "root", Path(self.root))

    @property
    def logs(self):
        return self.root / "logs"

    @property
    def step1(self):
        return self.logs / "step1"

    @property
    def round_tasks(self):
        return self.step1 / "round_tasks.json"

    @property
    def step1_logs(self):
        return self.step1 / "logs"

    @property
    def step2(self):
        return self.logs / "step2"

    @property
    def step2_config(self):
        return self.step2 / "config.json"

    @property
    def checkpoints(self):
        return self.step2 / "checkpoints"

    @property
    def failed(self):
        return self.step2 / "failed"

    @property
    def step2_manifest(self):
        return self.step2 / "manifest.json"

    @property
    def step2_logs(self):
        return self.step2 / "logs"

    @property
    def step3(self):
        return self.logs / "step3"

    @property
    def step3_config(self):
        return self.step3 / "config.json"

    @property
    def plan(self):
        return self.step3 / "plan.json"

    @property
    def results(self):
        return self.step3 / "results.csv"

    @property
    def summary(self):
        return self.step3 / "summary.json"

    @property
    def step3_logs(self):
        return self.step3 / "logs"

    def step3_tasks(self, gpu):
        return self.step3 / f"tasks_gpu_{gpu}.json"

    def image(self, gpu, sample_id, label):
        return self.step3 / f"gpu_{gpu}" / "images" / "train" / str(label) / f"{sample_id}.png"

    def metadata(self, gpu, sample_id, label):
        return self.step3 / f"gpu_{gpu}" / "metadata" / str(label) / f"{sample_id}.json"
