"""One damage vocabulary for every place that makes damaged copies of a training photo: the same-scene ranking chains
of train_arm (--rank-weight, --damage-set v2) and the GRPO pair copies (degrade_images.py --variants v2).

The v1 set (train_arm.damage) is eight PIL-level kinds at three strengths: blur, noise, JPEG, brighten, darken, a
contrast drop, desaturation and random colour squares. KADID's weakest columns for every model on the board are the
global tonal and colour changes (brighten, contrast, colour shift, saturation, mean shift, colour quantisation) and
the structural ones (pixelation, local patches, colour blocks), most of which v1 never shows the model. The v2 set
maps each kind onto the KADIS-faithful operators of scripts/reasondata/synth/distort.py at their five levels, so a
level here is a KADID level: 1 is barely visible, 5 is severe.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

KINDS_V1 = ["blur", "noise", "jpeg", "brighten", "darken", "contrast", "desaturate", "blocks"]

# kind -> (distort.py leaf, forced options); the eight v1 names keep their meaning, the rest are new
V2_OPS = {
    "blur": ("gaussian_blur", {}),
    "noise": ("white_gaussian_noise", {}),
    "jpeg": ("jpeg", {}),
    "brighten": ("overexposure_brighten", {}),
    "darken": ("underexposure_darken", {}),
    "contrast": ("contrast_change", {"direction": "decrease"}),
    "desaturate": ("saturation_change", {"direction": "decrease"}),
    "blocks": ("local_block_distortion", {}),
    "contrast_up": ("contrast_change", {"direction": "increase"}),
    "saturate": ("saturation_change", {"direction": "increase"}),
    "color_shift": ("color_shift_cast", {}),
    "mean_up": ("mean_shift", {"direction": "up"}),
    "mean_down": ("mean_shift", {"direction": "down"}),
    "color_quant": ("color_quantization_dither", {}),
    "posterize": ("quantization_posterization", {}),
    "pixelate": ("pixelation", {}),
    "patches": ("non_eccentricity_patch", {}),
}
KINDS_V2 = list(V2_OPS)
LEVELS_V2 = (1, 2, 3, 4, 5)

# HDR / tone-mapping kinds (16 Nov): what a bad tone-mapping operator or exposure fusion does to a photograph. None of
# them is a KADID family; the 17-kind v2 set stays as it is (the SFT chains use it), v3 = v2 + these four. Levels
# follow the same rule: 1 barely visible, 5 severe. Implemented on the Lab L channel with distort.py's helpers.
#   halo         wide bright / dark bands either side of strong edges (local adaptation with a large kernel)
#   flat         local contrast crushed around a wide local mean, chroma eased off (the "flat" TMO look)
#   clip         the tonal range hard-clipped: highlights blown out or shadows blocked up (a bad exposure choice)
#   overenhance  medium-radius local contrast pushed hard and chroma boosted with it (the over-cooked HDR look)
KINDS_HDR = ["halo", "flat", "clip", "overenhance"]
KINDS_V3 = KINDS_V2 + KINDS_HDR

_OPERATORS = None


def _operators():
    """distort.py's operator table, imported on first use (it pulls scipy and the taxonomy, a few seconds)."""
    global _OPERATORS
    if _OPERATORS is None:
        reasondata = Path(__file__).resolve().parents[2] / "scripts" / "reasondata"
        for p in (reasondata, reasondata / "synth"):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        import distort  # scripts/reasondata/synth/distort.py

        _OPERATORS = distort.OPERATORS
    return _OPERATORS


def _distort():
    """scripts/reasondata/synth/distort.py itself (helpers: to_float, to_image, gauss, rgb_to_lab, lab_to_rgb)."""
    _operators()
    import distort

    return distort


def _sigma(x, frac, floor):
    h, w = x.shape[:2]
    return max(floor, frac * min(h, w))


def _hdr_halo(x, level, gen):
    """Band-pass overshoot on L: a difference of Gaussians (1.5 px against 5 % of the short side) scaled by the level.
    Flat regions and fine texture are untouched; strong edges get the wide bright flare and dark dip of a halo."""
    d = _distort()
    amount = [0.5, 0.9, 1.4, 2.0, 2.8][level - 1]
    lab = d.rgb_to_lab(x)
    L = lab[..., 0].astype(np.float32)
    band = d.gauss(L, 1.5) - d.gauss(L, _sigma(x, 0.05, 4.0))
    lab[..., 0] = np.clip(L + amount * band, 0.0, 100.0)
    return d.clip01(d.lab_to_rgb(lab))


def _hdr_flat(x, level, gen):
    """Local tone compression: detail around a wide local mean (4 % of the short side) is attenuated by the level,
    chroma eases off with it, the local mean itself stays."""
    d = _distort()
    a = [0.25, 0.4, 0.55, 0.7, 0.85][level - 1]
    lab = d.rgb_to_lab(x)
    L = lab[..., 0].astype(np.float32)
    base = d.gauss(L, _sigma(x, 0.04, 3.0))
    lab[..., 0] = np.clip(base + (L - base) * (1.0 - a), 0.0, 100.0)
    lab[..., 1:] *= 1.0 - a / 3.0
    return d.clip01(d.lab_to_rgb(lab))


def _hdr_clip(x, level, gen):
    """Hard clipping of the tonal range: highlights blown out (the top c of the range saturates) or shadows blocked up
    (the bottom c goes to black); the side is drawn from the rng, the rest of the range is stretched linearly."""
    mode = ("highlights", "shadows")[int(gen.integers(2))]
    c = ([0.10, 0.18, 0.28, 0.40, 0.52] if mode == "highlights" else [0.15, 0.25, 0.36, 0.48, 0.60])[level - 1]
    y = x / (1.0 - c) if mode == "highlights" else (x - c) / (1.0 - c)
    return np.clip(y, 0.0, 1.0).astype(np.float32)


def _hdr_overenhance(x, level, gen):
    """The over-cooked HDR look: local contrast around a medium local mean (1.5 % of the short side) multiplied by
    1 + a and chroma by 1 + a/4."""
    d = _distort()
    a = [0.6, 1.0, 1.5, 2.2, 3.0][level - 1]
    lab = d.rgb_to_lab(x)
    L = lab[..., 0].astype(np.float32)
    base = d.gauss(L, _sigma(x, 0.015, 2.0))
    lab[..., 0] = np.clip(base + (L - base) * (1.0 + a), 0.0, 100.0)
    lab[..., 1:] *= 1.0 + a / 4.0
    return d.clip01(d.lab_to_rgb(lab))


HDR_OPS = {"halo": _hdr_halo, "flat": _hdr_flat, "clip": _hdr_clip, "overenhance": _hdr_overenhance}


def damage(image, kind, level, rng):
    """`image` (PIL RGB) with one v2 or HDR damage kind at level 1..5. `rng` is a random.Random (train_arm's chains) or
    a numpy Generator (degrade_images); either fixes the random parts, so the same seed gives the same copy."""
    if kind not in V2_OPS and kind not in HDR_OPS:
        raise ValueError(f"unknown damage kind {kind!r}; known: {KINDS_V3}")
    if level not in LEVELS_V2:
        raise ValueError(f"damage level must be in {LEVELS_V2}, got {level!r}")
    gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng.randrange(1 << 30))
    if kind in HDR_OPS:
        d = _distort()
        return d.to_image(HDR_OPS[kind](d.to_float(image.convert("RGB")), level, gen)).convert("RGB")
    leaf, opts = V2_OPS[kind]
    out, _ = _operators()[leaf].apply(image.convert("RGB"), level, gen, **opts)
    return out.convert("RGB")
