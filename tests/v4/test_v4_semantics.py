import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from pipeline.augmentation.records import ImageReference, Sample, Target
from pipeline.augmentation.sampling import build_round_tasks
from pipeline.augmentation.semantics import (
    clip_text, reference_semantic_label, sample_semantic_label)
from pipeline.augmentation.storage import RunPaths, write_json
from pipeline.pipeline_flux import round_budget_cap


class CanonicalSemanticsTest(unittest.TestCase):
    def test_caption_cannot_override_mapping(self):
        father = ImageReference("975", "lakeshore (natural scene)", "/x", [
            "A photo of lakeshore (beverage) beside water."])
        sample = Sample("975_001", "975", "lakeshore", "natural scene",
            "lakeshore (natural scene)", "/y",
            "A photo of lakeshore (beverage) beside water.", 1, father, 1)
        self.assertEqual(sample_semantic_label(sample), "lakeshore (natural scene)")
        self.assertEqual(reference_semantic_label(father), "lakeshore (natural scene)")
        self.assertEqual(clip_text(sample), "A photo of lakeshore (natural scene).")

    def test_failed_target_keeps_step1_prompt_and_redraws_father(self):
        with TemporaryDirectory() as directory:
            paths = RunPaths(Path(directory))
            write_json(paths.father_pool, {"fish": [
                ImageReference("1", "goldfish (fish)", "/a", ["gold"]).to_dict(),
                ImageReference("2", "shark (fish)", "/b", ["shark"]).to_dict(),
            ]})
            target = Target("0_000", "0", "tench", "fish", "tench (fish)",
                            "/source", "original Step1 caption", 9)
            config = SimpleNamespace(
                sampling=SimpleNamespace(seed=11),
                refine=SimpleNamespace(seed_stride=1000))
            first = build_round_tasks(paths, 1, config, [target])[0]
            second = build_round_tasks(
                paths, 2, config, [target], {target.sample_id: first.father.image_path})[0]
            self.assertEqual(second.source_prompt, "original Step1 caption")
            self.assertNotEqual(first.father.image_path, second.father.image_path)

    def test_deepseek_budget_is_global_across_rounds(self):
        with TemporaryDirectory() as directory:
            paths = RunPaths(Path(directory))
            for number, spent in [(1, 3.0), (2, 4.0)]:
                ledger = paths.round(number).step2_logs / "deepseek_cost_usd.txt"
                ledger.parent.mkdir(parents=True)
                ledger.write_text(str(spent))
            config = SimpleNamespace(
                extension=SimpleNamespace(max_cost_usd=12.0),
                refine=SimpleNamespace(max_cost_usd=5.0))
            self.assertEqual(round_budget_cap(paths, config, 3), 5.0)
            paths.round(3).step2_logs.mkdir(parents=True)
            (paths.round(3).step2_logs / "deepseek_cost_usd.txt").write_text("4.0")
            self.assertEqual(round_budget_cap(paths, config, 4), 1.0)


if __name__ == "__main__":
    unittest.main()
