"""The HDR / tone-mapping damage kinds added to cotiqa.damage for the pair reward (CPU): halo, flat, clip, overenhance."""
import random
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from cotiqa import damage as dmg  # noqa: E402

HDR_KINDS = ["halo", "flat", "clip", "overenhance"]


def photo(seed=0, size=(128, 96)):
    """Smooth colourful field plus fine texture, values well inside 0..255 so clipping is measurable."""
    rng = np.random.default_rng(seed)
    base = rng.random((4, 3, 3)) * 255
    img = Image.fromarray(base.astype(np.uint8)).resize(size, Image.Resampling.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) * 0.6 + 60 + rng.random((size[1], size[0], 3)).astype(np.float32) * 30
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def step_edge(size=(128, 96)):
    """Left half mid-dark grey, right half mid-light grey: a strong vertical edge at x = 64 and nothing else."""
    arr = np.full((size[1], size[0], 3), 77, dtype=np.uint8)
    arr[:, size[0] // 2:] = 178
    return Image.fromarray(arr)


def mean_abs_diff(a, b):
    return float(np.abs(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)).mean())


def highpass_energy(img):
    from scipy import ndimage as ndi
    L = np.asarray(img.convert("L"), dtype=np.float32)
    return float(np.std(L - ndi.gaussian_filter(L, 2.0)))


def mean_chroma(img):
    arr = np.asarray(img, dtype=np.float32)
    return float((arr.max(axis=2) - arr.min(axis=2)).mean())


class HdrVocabulary(unittest.TestCase):
    def test_hdr_kinds_extend_v2_into_v3_without_touching_v2(self):
        self.assertEqual(dmg.KINDS_HDR, HDR_KINDS)
        self.assertEqual(dmg.KINDS_V3, dmg.KINDS_V2 + HDR_KINDS)
        self.assertEqual(len(dmg.KINDS_V3), len(set(dmg.KINDS_V3)))
        for kind in HDR_KINDS:
            self.assertNotIn(kind, dmg.KINDS_V2, "the SFT chains keep the 17-kind set")

    def test_every_hdr_kind_returns_a_changed_rgb_image_of_the_same_size(self):
        img = photo()
        for kind in HDR_KINDS:
            for level in (1, 3, 5):
                out = dmg.damage(img, kind, level, random.Random(3))
                self.assertIsInstance(out, Image.Image)
                self.assertEqual(out.mode, "RGB")
                self.assertEqual(out.size, img.size, kind)
                self.assertGreater(mean_abs_diff(out, img), 0.05, f"{kind} level {level} left the image unchanged")

    def test_damage_grows_with_level(self):
        img = photo(1)
        for kind in HDR_KINDS:
            diffs = [mean_abs_diff(dmg.damage(img, kind, level, random.Random(7)), img) for level in (1, 3, 5)]
            self.assertLess(diffs[0], diffs[1], f"{kind}: {diffs}")
            self.assertLess(diffs[1], diffs[2], f"{kind}: {diffs}")

    def test_deterministic_under_the_same_rng(self):
        img = photo(2)
        for kind in HDR_KINDS:
            a = dmg.damage(img, kind, 3, random.Random(11))
            b = dmg.damage(img, kind, 3, random.Random(11))
            self.assertEqual(np.asarray(a).tolist(), np.asarray(b).tolist(), kind)
        out = dmg.damage(img, "halo", 2, np.random.default_rng(5))
        self.assertEqual(out.size, img.size)

    def test_still_rejects_unknown_kind_and_level(self):
        img = photo()
        with self.assertRaises(ValueError):
            dmg.damage(img, "sparkles", 1, random.Random(0))
        with self.assertRaises(ValueError):
            dmg.damage(img, "halo", 6, random.Random(0))


class HdrLooks(unittest.TestCase):
    def test_halo_overshoots_beside_a_strong_edge_and_leaves_flat_regions_alone(self):
        img = step_edge()
        out = np.asarray(dmg.damage(img, "halo", 4, random.Random(0)).convert("L"), dtype=np.float32)
        src = np.asarray(img.convert("L"), dtype=np.float32)
        bright_near, bright_far = out[:, 66:72].mean(), out[:, 112:124].mean()
        dark_near, dark_far = out[:, 56:62].mean(), out[:, 4:16].mean()
        self.assertGreater(bright_near, bright_far + 8, "bright side of the edge should flare brighter (halo)")
        self.assertLess(dark_near, dark_far - 8, "dark side of the edge should dip darker (halo)")
        self.assertLess(abs(bright_far - src[:, 112:124].mean()), 3, "far from the edge the halo kind changes nothing")

    def test_flat_crushes_local_contrast_but_keeps_the_mean(self):
        img = photo(3)
        out = dmg.damage(img, "flat", 3, random.Random(0))
        self.assertLess(highpass_energy(out), 0.8 * highpass_energy(img))
        self.assertLess(abs(np.asarray(out, dtype=np.float32).mean() - np.asarray(img, dtype=np.float32).mean()), 8)

    def test_clip_saturates_a_share_of_pixels(self):
        img = photo(4)
        arr = np.asarray(img)
        self.assertEqual(int((arr >= 254).any(axis=2).sum() + (arr <= 1).any(axis=2).sum()), 0, "the test photo has no clipped pixels")
        for seed in (0, 1, 2, 3):
            out = np.asarray(dmg.damage(img, "clip", 3, random.Random(seed)))
            share = ((out >= 254).any(axis=2) | (out <= 1).any(axis=2)).mean()
            self.assertGreater(share, 0.05, f"seed {seed}: {share:.3f} clipped")

    def test_overenhance_boosts_local_contrast_and_saturation(self):
        img = photo(5)
        out = dmg.damage(img, "overenhance", 3, random.Random(0))
        self.assertGreater(highpass_energy(out), 1.2 * highpass_energy(img))
        self.assertGreater(mean_chroma(out), 1.1 * mean_chroma(img))


class DegradeImagesHdrVariants(unittest.TestCase):
    def setUp(self):
        import degrade_images
        self.mod = degrade_images

    def test_hdr_and_v3_tables(self):
        self.assertEqual(len(self.mod.HDR_VARIANTS), 4 * 5)
        self.assertEqual(self.mod.HDR_VARIANTS["halo3"], ("halo", 3))
        self.assertEqual(len(self.mod.V3_VARIANTS), len(dmg.KINDS_V3) * 5)
        self.assertEqual(self.mod.V3_VARIANTS["pixelate2"], ("pixelate", 2))

    def test_variant_table_resolves_every_set_with_its_root(self):
        table, root, png_only, shared = self.mod.variant_table("hdr")
        self.assertEqual((table, root, png_only, shared), (self.mod.HDR_VARIANTS, "deghdr", True, True))
        table, root, png_only, shared = self.mod.variant_table("v3")
        self.assertEqual((table, root, png_only, shared), (self.mod.V3_VARIANTS, "deg3", True, True))
        table, root, png_only, shared = self.mod.variant_table("v2")
        self.assertEqual((table, root, png_only, shared), (self.mod.V2_VARIANTS, "deg2", True, True))
        table, root, png_only, shared = self.mod.variant_table("all")
        self.assertEqual((table, root, png_only, shared), (self.mod.VARIANTS, "deg", False, False))
        table, root, png_only, shared = self.mod.variant_table("blur1,jpeg2")
        self.assertEqual((root, png_only, shared), ("deg", False, False))
        with self.assertRaises(SystemExit):
            self.mod.variant_table("halo9")

    def test_hdr_bytes_are_a_png_of_the_same_size(self):
        import io
        img = photo(6, (64, 48))
        png = self.mod.degrade_v2(img, "clip", 2, np.random.default_rng(0))
        self.assertEqual(Image.open(io.BytesIO(png)).size, (64, 48))
        self.assertEqual(Image.open(io.BytesIO(png)).format, "PNG")


if __name__ == "__main__":
    unittest.main()
