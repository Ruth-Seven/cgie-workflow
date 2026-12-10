import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from pipeline.augmentation.configuration import GenerationConfig, PipelineConfig, SourceConfig
from pipeline.augmentation.generation import generation_settings, prepare_output_image
from pipeline.augmentation.image_backend import DiffusersBackend
from pipeline.augmentation.prompts import generation_prompt
from pipeline.augmentation.records import ExtendedSample, GenerationJob, ImageReference, Sample
from pipeline.augmentation import replay
from pipeline.augmentation.storage import read_json, write_json
from pipeline.pipeline_flux import run


def record():
    father = ImageReference("1", "goldfish (fish)", "/missing/father", ["unused"])
    sample = Sample("0_000", "0", "tench", "fish", "tench (fish)",
                    "/missing/target", "unused original", 42, father, 1)
    return ExtendedSample(sample, "  A photo of a tench in a pond.  ", "unused scene")


def config(directory, **changes):
    root = Path(directory)
    source = root / "source.json"
    write_json(source, [record().to_dict()])
    prompt = root / "prompt.json"
    write_json(prompt, {})
    base = PipelineConfig(
        run_dir=str(root / "output"), source=SourceConfig("/a", "/b", "/c"),
        prompt_file=str(prompt), reuse_extended_manifest=str(source),
        generation=GenerationConfig(backend="sdxl", two_references=False, gpus=[0]))
    return replace(base, **changes)


class SdxlTest(unittest.TestCase):
    def test_exact_extended_prompt_and_no_references(self):
        cfg = GenerationConfig(backend="sdxl", two_references=False)
        prompt = generation_prompt(record(), cfg, {"klein_edit_prompt_short": "wrong"})
        self.assertEqual(prompt, record().description)
        job = GenerationJob(record(), prompt, Path("/a"), Path("/b"), False, True)
        self.assertEqual(job.image_paths, [])
        self.assertEqual(job.to_dict()["input_image_paths"], [])
        self.assertNotIn("Context:", prompt)

    def test_flux_prompt_and_references_unchanged(self):
        cfg = GenerationConfig()
        prompt = generation_prompt(record(), cfg, {})
        self.assertIn("Keep the subject from image 1.", prompt)
        self.assertIn("Context: unused scene.", prompt)
        job = GenerationJob(record(), prompt, Path("/a"), Path("/b"), True)
        self.assertEqual(job.image_paths, ["/missing/target", "/missing/father"])

    def test_sdxl_render_has_no_image_or_flux_kwargs(self):
        backend = object.__new__(DiffusersBackend)
        backend.config = GenerationConfig(backend="sdxl", two_references=False)
        backend.torch = MagicMock()
        backend.torch.cuda.max_memory_allocated.return_value = 0
        backend.pipe = MagicMock()
        backend.pipe.return_value.images = ["rendered"]
        job = GenerationJob(record(), record().description, Path("/a"), Path("/b"), False, True)
        with patch("pipeline.augmentation.image_backend.prepare_reference",
                   side_effect=AssertionError("reference access")):
            rendered = backend.render(job)
        kwargs = backend.pipe.call_args.kwargs
        self.assertEqual(kwargs["prompt"], record().description)
        self.assertTrue({"image", "max_area", "_auto_resize"}.isdisjoint(kwargs))
        self.assertEqual(rendered.references, [])

    def test_native_inference_and_saved_resolution_are_separate(self):
        from PIL import Image
        cfg = GenerationConfig(backend="sdxl", two_references=False,
                               size=1024, output_size=256)
        image = Image.new("RGB", (1024, 1024), "green")
        self.assertEqual(prepare_output_image(image, cfg).size, (256, 256))
        settings = generation_settings(cfg)
        self.assertEqual(settings["width"], 1024)
        self.assertEqual(settings["output_width"], 256)
        self.assertIs(prepare_output_image(image, replace(cfg, output_size=None)), image)
        with self.assertRaises(ValueError):
            prepare_output_image(Image.new("RGB", (512, 512)), cfg)

    def test_sdxl_loader_uses_fp16_variant_without_flux_import(self):
        backend = object.__new__(DiffusersBackend)
        backend.config = GenerationConfig(backend="sdxl", two_references=False)
        backend.torch = SimpleNamespace(float16="float16")
        fake_class = MagicMock()
        with patch.dict("sys.modules", {"diffusers": SimpleNamespace(
                StableDiffusionXLPipeline=fake_class)}):
            backend._load_pipeline()
        self.assertEqual(fake_class.from_pretrained.call_args.kwargs["variant"], "fp16")
        self.assertEqual(fake_class.from_pretrained.call_args.kwargs["torch_dtype"], "float16")

    def test_validation_and_settings(self):
        with TemporaryDirectory() as directory:
            cfg = config(directory)
            cfg.validate()
            with self.assertRaises(ValueError):
                replace(cfg, generation=replace(cfg.generation, two_references=True)).validate()
            with self.assertRaises(ValueError):
                replace(cfg, sample_limit=0).validate()
            settings = generation_settings(cfg.generation)
            self.assertEqual(settings["input_mode"], "text_only")
            self.assertEqual(settings["dtype"], "float16")
            self.assertNotIn("reference_max_edge", settings)

    def test_dry_run_never_calls_workers_or_creates_output(self):
        with TemporaryDirectory() as directory:
            cfg = config(directory, dry_run=True)
            worker = MagicMock(side_effect=AssertionError("worker called"))
            result = replay.run(cfg, worker)
            self.assertEqual(result["api_calls"], 0)
            self.assertFalse(Path(cfg.run_dir).exists())

    def test_changed_source_or_settings_reject_resume(self):
        with TemporaryDirectory() as directory:
            cfg = config(directory)
            records, contract = replay.load_source(cfg)
            replay.prepare_replay(cfg, records, contract)
            replay.prepare_replay(cfg, records, contract)
            changed = dict(contract, source_sha256="changed")
            with self.assertRaises(ValueError):
                replay.prepare_replay(cfg, records, changed)
            changed = replace(cfg, generation=replace(cfg.generation, steps=50))
            _, contract = replay.load_source(changed)
            with self.assertRaises(ValueError):
                replay.prepare_replay(changed, records, contract)

    def test_dedicated_local_inputs_are_safe(self):
        with TemporaryDirectory() as directory:
            cfg = config(directory)
            source = Path(cfg.run_dir) / "inputs/extended_manifest.json"
            write_json(source, [record().to_dict()])
            cfg = replace(cfg, reuse_extended_manifest=str(source))
            records, contract = replay.load_source(cfg)
            replay.prepare_replay(cfg, records, contract)
            self.assertEqual(read_json(source), [record().to_dict()])

    def test_duplicate_ids_and_source_overlap_rejected(self):
        with TemporaryDirectory() as directory:
            cfg = config(directory)
            with self.assertRaises(ValueError):
                replay.load_source(replace(cfg, run_dir=directory))
            write_json(cfg.reuse_extended_manifest, [record().to_dict()] * 2)
            with self.assertRaises(ValueError):
                replay.load_source(cfg)

    def test_replay_run_skips_extension_and_scoring(self):
        def worker(paths, round_number, cfg, gpus):
            sample = record().sample
            image = paths.round(1).image(0, sample.sample_id, sample.label)
            image.parent.mkdir(parents=True)
            image.write_bytes(b"test image")
            write_json(paths.round(1).metadata(0, sample.sample_id, sample.label), {})
        with TemporaryDirectory() as directory:
            cfg = config(directory)
            with patch("pipeline.pipeline_flux.run_generate_workers", worker), patch(
                    "pipeline.pipeline_flux.extension.extend_round",
                    side_effect=AssertionError("paid extension")), patch(
                    "pipeline.augmentation.evaluation.score_jobs",
                    side_effect=AssertionError("CLIP called")):
                summary = run(cfg)
            self.assertFalse(summary["clip_filter"])
            self.assertEqual(summary["generated"], 1)
            self.assertTrue((Path(cfg.run_dir) / "output/train/0/0_000.png").is_file())

    def test_config_path_resolution(self):
        with TemporaryDirectory() as directory:
            cfg = config(directory)
            cfg = replace(cfg, reuse_extended_manifest="source.json")
            target = Path(directory) / "config.yaml"
            cfg.save(target)
            loaded = PipelineConfig.load(target)
            self.assertEqual(loaded.reuse_extended_manifest, str(Path(directory) / "source.json"))


if __name__ == "__main__":
    unittest.main()
