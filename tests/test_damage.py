"""The shared damage vocabulary (cotiqa.damage) and its three users: the SFT list-loss chains, degrade_images.py's
pair copies and the GRPO pair margin (CPU)."""
import argparse
import random
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "grpo"))
from cotiqa import damage as dmg  # noqa: E402

NEW_KINDS = ["contrast_up", "saturate", "color_shift", "mean_up", "mean_down", "color_quant", "posterize", "pixelate", "patches"]


def photo(seed=0, size=(96, 64)):
    """A smooth, colourful test image: random low-frequency field, so tonal and colour damage is measurable."""
    rng = np.random.default_rng(seed)
    base = rng.random((4, 3, 3)) * 255
    img = Image.fromarray(base.astype(np.uint8)).resize(size, Image.Resampling.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) * 0.6 + 60 + rng.random((size[1], size[0], 3)).astype(np.float32) * 30
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def mean_abs_diff(a, b):
    return float(np.abs(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)).mean())


class DamageVocabulary(unittest.TestCase):
    def test_v2_extends_v1_with_the_kadid_families(self):
        self.assertEqual(dmg.KINDS_V1, ["blur", "noise", "jpeg", "brighten", "darken", "contrast", "desaturate", "blocks"])
        for kind in dmg.KINDS_V1 + NEW_KINDS:
            self.assertIn(kind, dmg.KINDS_V2)
        self.assertEqual(len(dmg.KINDS_V2), len(set(dmg.KINDS_V2)))
        self.assertEqual(dmg.LEVELS_V2, (1, 2, 3, 4, 5))

    def test_every_kind_returns_a_changed_rgb_image_of_the_same_size(self):
        img = photo()
        for kind in dmg.KINDS_V2:
            for level in (1, 3, 5):
                out = dmg.damage(img, kind, level, random.Random(3))
                self.assertIsInstance(out, Image.Image)
                self.assertEqual(out.mode, "RGB")
                self.assertEqual(out.size, img.size, kind)
                self.assertGreater(mean_abs_diff(out, img), 0.05, f"{kind} level {level} left the image unchanged")

    def test_damage_grows_with_level(self):
        img = photo(1, (128, 96))
        for kind in dmg.KINDS_V2:
            diffs = [mean_abs_diff(dmg.damage(img, kind, level, random.Random(7)), img) for level in (1, 3, 5)]
            self.assertLess(diffs[0], diffs[2], f"{kind}: level 5 should change the image more than level 1 ({diffs})")

    def test_deterministic_under_the_same_rng(self):
        img = photo(2)
        for kind in ("noise", "blocks", "patches", "color_shift"):
            a = dmg.damage(img, kind, 3, random.Random(11))
            b = dmg.damage(img, kind, 3, random.Random(11))
            self.assertEqual(np.asarray(a).tolist(), np.asarray(b).tolist(), kind)

    def test_accepts_a_numpy_generator_too(self):
        img = photo(2)
        out = dmg.damage(img, "noise", 2, np.random.default_rng(5))
        self.assertEqual(out.size, img.size)

    def test_rejects_unknown_kind_and_level(self):
        img = photo()
        with self.assertRaises(ValueError):
            dmg.damage(img, "sparkles", 1, random.Random(0))
        with self.assertRaises(ValueError):
            dmg.damage(img, "blur", 0, random.Random(0))
        with self.assertRaises(ValueError):
            dmg.damage(img, "blur", 6, random.Random(0))


class DegradeImagesCopies(unittest.TestCase):
    def setUp(self):
        import degrade_images
        self.mod = degrade_images

    def test_v2_variant_table_covers_every_kind_at_five_levels(self):
        table = self.mod.V2_VARIANTS
        self.assertEqual(len(table), len(dmg.KINDS_V2) * 5)
        self.assertEqual(table["pixelate3"], ("pixelate", 3))
        self.assertEqual(table["jpeg1"], ("jpeg", 1))
        for v in ("blur1", "noise2", "jpeg2"):  # the old table still resolves (blur/noise/jpeg at their old parameters)
            self.assertIn(v, self.mod.VARIANTS)

    def test_plan_draws_distinct_variants_per_image(self):
        rows = [{"id": f"img{i}", "image": f"koniq/img{i}.jpg", "dataset": "koniq", "content_id": str(i), "split": "train",
                 "score": 3.0} for i in range(40)]
        names = list(self.mod.V2_VARIANTS)
        plan = self.mod.plan_copies(rows, names, copies_per_image=2, seed=0)
        self.assertEqual(len(plan), 80)
        per_image = {}
        for row, v in plan:
            per_image.setdefault(row["id"], []).append(v)
        for vs in per_image.values():
            self.assertEqual(len(vs), 2)
            self.assertEqual(len(set(vs)), 2, "the two copies of an image must differ")
        kinds = {self.mod.V2_VARIANTS[v][0] for _, v in plan}
        self.assertGreater(len(kinds), 10, "40 images x 2 copies should touch most kinds")
        self.assertEqual(plan, self.mod.plan_copies(rows, names, copies_per_image=2, seed=0), "seeded, so repeatable")
        self.assertEqual([v for _, v in self.mod.plan_copies(rows, names, copies_per_image=0, seed=0)][:3], names[:3],
                         "copies_per_image 0 means every variant per image, in table order")

    def test_copy_row_carries_kind_and_level(self):
        row = {"id": "koniq/a.jpg", "image": "koniq/a.jpg", "dataset": "koniq", "content_id": "a", "split": "train", "score": 3.2}
        out = self.mod.copy_row(row, "mean_up4", ("mean_up", 4), root="deg2", png_only=True)
        self.assertEqual(out["id"], "deg2/mean_up4/koniq/a.jpg")
        self.assertEqual(out["image"], "deg2/mean_up4/koniq/a.png")
        self.assertEqual((out["pair_of"], out["variant"], out["kind"], out["level"]), ("koniq/a.jpg", "mean_up4", "mean_up", 4))
        self.assertEqual(self.mod.copy_row(row, "jpeg2", ("jpeg", 25))["image"], "deg/jpeg2/koniq/a.jpg", "an old-table JPEG copy stays a JPEG")
        self.assertEqual(self.mod.copy_row(row, "jpeg2", ("jpeg", 2), root="deg2", png_only=True)["image"], "deg2/jpeg2/koniq/a.png",
                         "a v2 JPEG copy is saved losslessly")

    def test_v2_bytes_are_a_png_or_jpeg_of_the_same_size(self):
        import io
        img = photo(4, (64, 48))
        png = self.mod.degrade_v2(img, "color_quant", 2, np.random.default_rng(0))
        self.assertEqual(Image.open(io.BytesIO(png)).size, (64, 48))
        self.assertEqual(Image.open(io.BytesIO(png)).format, "PNG")
        jpg = self.mod.degrade_v2(img, "jpeg", 3, np.random.default_rng(0))
        self.assertEqual(Image.open(io.BytesIO(jpg)).format, "PNG", "v2 saves the decoded JPEG damage losslessly")


class PairMargin(unittest.TestCase):
    def test_margin_scales_with_the_copy_level_when_asked(self):
        import train_grpo2
        self.assertAlmostEqual(train_grpo2.pair_margin_for(None, 0.05, 0.0), 0.05)
        self.assertAlmostEqual(train_grpo2.pair_margin_for(4, 0.05, 0.0), 0.05, msg="per-level 0 keeps the fixed margin")
        self.assertAlmostEqual(train_grpo2.pair_margin_for(1, 0.05, 0.05), 0.05)
        self.assertAlmostEqual(train_grpo2.pair_margin_for(3, 0.05, 0.05), 0.15)
        self.assertAlmostEqual(train_grpo2.pair_margin_for(5, 0.05, 0.05), 0.25)
        self.assertAlmostEqual(train_grpo2.pair_margin_for(None, 0.05, 0.05), 0.05, msg="a copy without a level keeps the base margin")

    def test_pair_order_uses_the_margin(self):
        import train_grpo2
        self.assertEqual(train_grpo2.pair_order(3.0, 3.3, True, 0.25), 1.0)   # copy 0.3 below its original: clears a 0.25 margin
        self.assertEqual(train_grpo2.pair_order(3.0, 3.2, True, 0.25), 0.5)   # 0.2 below: inside the margin, a tie
        self.assertEqual(train_grpo2.pair_order(3.5, 3.2, True, 0.25), 0.0)   # copy above its original


class TrainArmDamageConfig(unittest.TestCase):
    def test_v1_is_the_old_pil_set_and_v2_the_shared_module(self):
        import train_arm
        v1 = train_arm.damage_config(argparse.Namespace(damage_set="v1", rank_levels=None))
        self.assertEqual(v1.kinds, dmg.KINDS_V1)
        self.assertEqual(v1.levels, (1, 2, 3))
        self.assertIs(v1.fn, train_arm.damage)
        v2 = train_arm.damage_config(argparse.Namespace(damage_set="v2", rank_levels=None))
        self.assertEqual(v2.kinds, dmg.KINDS_V2)
        self.assertEqual(v2.levels, (1, 3, 5))
        self.assertIs(v2.fn, dmg.damage)
        custom = train_arm.damage_config(argparse.Namespace(damage_set="v2", rank_levels="1,2,4"))
        self.assertEqual(custom.levels, (1, 2, 4))
        with self.assertRaises(ValueError):
            train_arm.damage_config(argparse.Namespace(damage_set="v1", rank_levels="1,2,4"))  # v1 only has strengths 1..3

    def test_flag_parses(self):
        import train_arm
        parser = train_arm.build_parser() if hasattr(train_arm, "build_parser") else None
        if parser is None:
            self.skipTest("train_arm has no build_parser")
        args = parser.parse_args(["--arm", "register", "--damage-set", "v2", "--rank-levels", "1,3,5"])
        self.assertEqual((args.damage_set, args.rank_levels), ("v2", "1,3,5"))


if __name__ == "__main__":
    unittest.main()
