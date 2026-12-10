"""Canonical class labels, independent of source-caption wording."""
import re
from .records import ImageReference, Sample
from utils import parse_semantic_label


def sample_semantic_label(sample: Sample) -> str:
    """The mapping is authoritative; captions must never override it."""
    return sample.class_name


def reference_semantic_label(reference: ImageReference) -> str:
    return reference.class_name


def replace_label(description: str, name: str, replacement: str) -> str:
    pattern = re.compile(
        re.escape(name) + r"\s*\([^()]+\)", re.IGNORECASE)
    return pattern.sub(replacement, description, count=1)


def sample_semantic_description(sample: Sample, description: str) -> str:
    return replace_label(
        description, sample.name, sample_semantic_label(sample))


def reference_semantic_description(reference: ImageReference) -> str:
    name, _, _ = parse_semantic_label(reference.class_name)
    description = reference.descriptions[0] if reference.descriptions else ""
    return replace_label(description, name, reference.class_name)


def clip_text(sample: Sample) -> str:
    return f"A photo of {sample.class_name}."
