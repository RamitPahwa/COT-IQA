"""Synthetic distortion operators for the COT-IQA reasoning dataset (scripts/reasondata/synth).

Ports of the 25 KADIS-700k MATLAB operators (kadis700k/code_imdistort/distortions/*.m; the five level tables come from
kadis700k/imdist_generator.m) plus python operators for the taxonomy leaves KADID does not cover. The vocabulary
(leaf ids, families, severity words) is scripts/reasondata/taxonomy.py.

Conventions. Every operator works on a float32 HxWx3 RGB array in [0,1], draws all randomness from the numpy
Generator it is given (structural choices such as angle, direction or pattern are drawn FIRST, so one seed gives the
same choice at every level), clips, and the public API returns uint8 RGB of the input size. Levels are 1..5 and map
to PROPOSED_SEVERITY[level] (slight .. extreme). `Operator.calibration` records whether KADID's level table was kept
("faithful"), changed because KADID's level 1 is invisible or its middle level is the identity ("recalibrated"), or
chosen here ("new": level 1 just visible on a 512-px image, level 5 severe but the scene still recognisable; the
KADIS pristine images are all 512x384, so that is the resolution the tables were tuned on).

Dependencies: Pillow (JPEG, JPEG 2000 via OpenJPEG, WebP), NumPy, SciPy. Nothing else.
"""
from __future__ import annotations

import io
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageFilter, features
from scipy import ndimage as ndi
from scipy.interpolate import CubicSpline
from scipy.signal import fftconvolve

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from taxonomy import LEAVES, PROPOSED_SEVERITY  # noqa: E402
from synth.saliency import box_mean, saliency_map  # noqa: E402

LEVELS = (1, 2, 3, 4, 5)
FAMILY: dict[str, str] = {leaf.id: leaf.family for leaf in LEAVES}
HAS_JP2K = bool(features.check("jpg_2000"))
HAS_WEBP = bool(features.check("webp"))
HAS_AVIF = bool(features.check("avif"))

Array = np.ndarray
OpFn = Callable[..., tuple[Array, dict]]


def severity_word(level: int | None) -> str:
    return PROPOSED_SEVERITY[0] if level is None else PROPOSED_SEVERITY[int(level)]


# --------------------------------------------------------------------------------------------------------------------
# array <-> image, colour spaces, small filters
# --------------------------------------------------------------------------------------------------------------------
def to_float(img: Image.Image | Array) -> Array:
    """Any PIL mode or uint8/float array -> float32 HxWx3 in [0,1]."""
    if isinstance(img, np.ndarray):
        a = img
        if a.dtype == np.uint8:
            a = a.astype(np.float32) / 255.0
        if a.ndim == 2:
            a = np.repeat(a[..., None], 3, axis=2)
        return np.ascontiguousarray(a[..., :3], dtype=np.float32)
    return np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0


def to_uint8(x: Array) -> Array:
    return (np.clip(x, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def to_image(x: Array) -> Image.Image:
    return Image.fromarray(to_uint8(x), "RGB")


def clip01(x: Array) -> Array:
    return np.clip(x, 0.0, 1.0).astype(np.float32, copy=False)


_M_RGB2XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                       [0.2126729, 0.7151522, 0.0721750],
                       [0.0193339, 0.1191920, 0.9503041]], dtype=np.float64)
_M_XYZ2RGB = np.linalg.inv(_M_RGB2XYZ)
_WHITE_D65 = np.array([0.95047, 1.0, 1.08883])
_LAB_D = 6.0 / 29.0


def srgb_to_linear(c: Array) -> Array:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: Array) -> Array:
    c = np.clip(c, 0.0, None)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def rgb_to_lab(rgb: Array) -> Array:
    """sRGB [0,1] -> CIELAB (D65), L in [0,100]; same convention as MATLAB rgb2lab."""
    xyz = srgb_to_linear(rgb.astype(np.float64)) @ _M_RGB2XYZ.T / _WHITE_D65
    f = np.where(xyz > _LAB_D ** 3, np.cbrt(xyz), xyz / (3 * _LAB_D * _LAB_D) + 4.0 / 29.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def lab_to_rgb(lab: Array) -> Array:
    fy = (lab[..., 0] + 16.0) / 116.0
    f = np.stack([fy + lab[..., 1] / 500.0, fy, fy - lab[..., 2] / 200.0], axis=-1)
    xyz = np.where(f > _LAB_D, f ** 3, 3 * _LAB_D * _LAB_D * (f - 4.0 / 29.0)) * _WHITE_D65
    return clip01(linear_to_srgb(xyz @ _M_XYZ2RGB.T))


def rgb_to_ycbcr(rgb: Array) -> Array:
    """Full-range (JPEG) YCbCr, all channels in [0,1]."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return np.stack([y, 0.5 + (b - y) * 0.564, 0.5 + (r - y) * 0.713], axis=-1).astype(np.float32)


def ycbcr_to_rgb(ycc: Array) -> Array:
    y, cb, cr = ycc[..., 0], ycc[..., 1] - 0.5, ycc[..., 2] - 0.5
    return np.stack([y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr, y + 1.772 * cb], axis=-1).astype(np.float32)


def luma(rgb: Array) -> Array:
    """MATLAB rgb2gray weights."""
    return (0.2989 * rgb[..., 0] + 0.5870 * rgb[..., 1] + 0.1140 * rgb[..., 2]).astype(np.float32)


def gauss(x: Array, sigma: float, truncate: float = 3.0) -> Array:
    """Gaussian filter with replicate ('nearest') padding like MATLAB imgaussfilt; per channel for HxWxC."""
    if sigma <= 0:
        return x.astype(np.float32, copy=True)
    s = (sigma, sigma, 0) if x.ndim == 3 else sigma
    return ndi.gaussian_filter(x, s, mode="nearest", truncate=truncate).astype(np.float32)


def conv2(x: Array, k: Array) -> Array:
    """2-D convolution of HxW or HxWxC with replicate padding (MATLAB imfilter(..., 'replicate', 'same'))."""
    kh, kw = k.shape
    top, left = kh // 2, kw // 2
    pad = ((top, kh - 1 - top), (left, kw - 1 - left)) + (((0, 0),) if x.ndim == 3 else ())
    xp = np.pad(x, pad, mode="edge")
    if x.ndim == 2:
        return fftconvolve(xp, k, mode="valid").astype(np.float32)
    return np.stack([fftconvolve(xp[..., c], k, mode="valid") for c in range(x.shape[2])], axis=-1).astype(np.float32)


def disk_kernel(radius: float, ss: int = 8) -> Array:
    """Anti-aliased disc like fspecial('disk', r) (area-sampled on an ss x ss sub-grid)."""
    r = int(math.ceil(radius))
    n = 2 * r + 1
    c = (np.arange(n * ss) + 0.5) / ss - (r + 0.5)
    yy, xx = np.meshgrid(c, c, indexing="ij")
    inside = (xx * xx + yy * yy <= radius * radius).astype(np.float32)
    k = inside.reshape(n, ss, n, ss).sum(axis=(1, 3))
    return (k / k.sum()).astype(np.float32)


def motion_kernel(length: float, angle_deg: float) -> Array:
    """Anti-aliased line segment like fspecial('motion', len, theta); theta counter-clockwise from the x axis."""
    half = (length - 1) / 2.0
    r = int(math.ceil(half))
    n = 2 * r + 1
    c = np.arange(n) - r
    yy, xx = np.meshgrid(c, c, indexing="ij")
    th = math.radians(angle_deg)
    ux, uy = math.cos(th), -math.sin(th)  # image rows grow downwards
    along = xx * ux + yy * uy
    perp = np.abs(-xx * uy + yy * ux)
    k = np.clip(1.0 - perp, 0, 1) * np.clip(half + 0.5 - np.abs(along), 0, 1)
    if k.sum() <= 0:
        k[r, r] = 1.0
    return (k / k.sum()).astype(np.float32)


def curves(x: Array, coef) -> Array:
    """Port of utils/curves.m: not-a-knot cubic spline through (0,0), the control point(s) and (1,1), clipped.

    scalar coef -> control point (0.5, coef); pair -> (0.3, coef[0]), (0.5, 0.5), (0.7, coef[1]).
    """
    coef = np.atleast_1d(np.asarray(coef, dtype=np.float64))
    if coef.size == 1:
        xs, ys = [0.0, 0.5, 1.0], [0.0, float(coef[0]), 1.0]
    else:
        xs, ys = [0.0, 0.3, 0.5, 0.7, 1.0], [0.0, float(coef[0]), 0.5, float(coef[1]), 1.0]
    cs = CubicSpline(xs, ys, bc_type="not-a-knot")
    lut_x = np.linspace(0.0, 1.0, 1025)
    lut_y = np.clip(cs(lut_x), 0.0, 1.0)
    return np.interp(np.clip(x, 0.0, 1.0), lut_x, lut_y).astype(np.float32)


def mapmm(a: Array) -> Array:
    """utils/mapmm.m: min-max normalise to [0,1]."""
    lo, hi = float(a.min()), float(a.max())
    return ((a - lo) / (hi - lo)).astype(np.float32) if hi > lo else a.astype(np.float32)


def pil_resize(x: Array, size: tuple[int, int], resample) -> Array:
    """Resize a float32 HxWx3 array with PIL per channel (mode F keeps precision); size = (w, h)."""
    chans = [np.asarray(Image.fromarray(np.ascontiguousarray(x[..., c])).resize(size, resample), dtype=np.float32)
             for c in range(x.shape[2])]
    return np.stack(chans, axis=-1)


def pil_roundtrip(x: Array, fmt: str, **save_kw) -> Array:
    buf = io.BytesIO()
    to_image(x).save(buf, fmt, **save_kw)
    buf.seek(0)
    with Image.open(buf) as im:
        return to_float(im)


def scale_about_centre(x: Array, s: float, order: int = 1, mode: str = "nearest") -> Array:
    """Zoom HxWxC by factor s about the image centre (output size unchanged)."""
    h, w = x.shape[:2]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    return ndi.affine_transform(x, [1.0 / s, 1.0 / s, 1.0], offset=[cy * (1 - 1 / s), cx * (1 - 1 / s), 0.0],
                                order=order, mode=mode).astype(np.float32)


def shift_replicate(x: Array, dy: int, dx: int) -> Array:
    """utils/imshift.m: integer shift with replicate padding."""
    return ndi.shift(x, (dy, dx, 0) if x.ndim == 3 else (dy, dx), order=0, mode="nearest").astype(np.float32)


def warp(x: Array, dy: Array, dx: Array, order: int = 1, mode: str = "nearest") -> Array:
    """Sample x at (row + dy, col + dx) for every pixel (imwarpmap with the sign convention z(p) = im(p - shift))."""
    h, w = x.shape[:2]
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    coords = [yy + dy, xx + dx]
    if x.ndim == 2:
        return ndi.map_coordinates(x, coords, order=order, mode=mode).astype(np.float32)
    out = np.empty_like(x)
    for c in range(x.shape[2]):
        out[..., c] = ndi.map_coordinates(x[..., c], coords, order=order, mode=mode)
    return out


def lowfreq_field(shape: tuple[int, int], rng: np.random.Generator, sigma: float) -> Array:
    """Zero-mean, unit-std smooth random field (Gaussian-filtered white noise)."""
    n = gauss(rng.standard_normal(shape, dtype=np.float32), sigma)
    return ((n - n.mean()) / (n.std() + 1e-8)).astype(np.float32)


def _py(o):
    """Make a params dict JSON-serialisable (numpy scalars / arrays -> python)."""
    if isinstance(o, dict):
        return {k: _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float):
        return round(o, 6)
    return o


# --------------------------------------------------------------------------------------------------------------------
# operator registry
# --------------------------------------------------------------------------------------------------------------------
@dataclass
class Operator:
    leaf: str
    family: str
    fn: OpFn
    source: str          # "kadis:<fn>" | "imagenet_c" | "python"
    calibration: str     # "faithful" | "recalibrated" | "new"
    note: str = ""
    directional: bool = False
    modes: tuple[str, ...] = ()   # structural variants drawn from the rng (recorded in params under `mode_kw`)
    mode_kw: str = "mode"         # keyword that forces a variant: op.apply(img, level, rng, **{op.mode_kw: variant})

    def apply(self, img: Image.Image | Array, level: int, rng: np.random.Generator, **opts) -> tuple[Image.Image, dict]:
        """Distort `img` at `level` (1..5). Returns (uint8 RGB image of the same size, params dict)."""
        if level not in LEVELS:
            raise ValueError(f"level must be in 1..5, got {level!r}")
        x = to_float(img)
        y, params = self.fn(x, int(level), rng, **opts)
        if y.shape != x.shape:
            raise RuntimeError(f"{self.leaf}: output shape {y.shape} != input {x.shape}")
        return to_image(y), _py(params)


OPERATORS: dict[str, Operator] = {}


def operator(leaf: str, source: str = "python", calibration: str = "new", note: str = "",
             directional: bool = False, modes: tuple[str, ...] = (), mode_kw: str = "mode"):
    def deco(fn: OpFn) -> OpFn:
        if leaf not in FAMILY:
            raise KeyError(f"{leaf} is not a taxonomy leaf")
        OPERATORS[leaf] = Operator(leaf, FAMILY[leaf], fn, source, calibration, note, directional, modes, mode_kw)
        return fn
    return deco


def _pick(rng: np.random.Generator, choices, forced=None):
    if forced is not None:
        if forced not in choices:
            raise ValueError(f"{forced!r} not in {choices}")
        return forced
    return choices[int(rng.integers(len(choices)))]


# --------------------------------------------------------------------------------------------------------------------
# noise
# --------------------------------------------------------------------------------------------------------------------
@operator("white_gaussian_noise", "kadis:imnoisegauss", "faithful")
def op_white_gaussian_noise(x, level, rng):
    var = [0.001, 0.002, 0.003, 0.005, 0.01][level - 1]
    sigma = math.sqrt(var)
    return clip01(x + rng.standard_normal(x.shape, dtype=np.float32) * sigma), {"variance": var, "sigma": sigma}


@operator("chroma_noise", "kadis:imnoisecolorcomp", "recalibrated",
          note="KADID adds variance 1e-4..3e-3 to all three YCbCr planes; the leaf is chroma-only noise, which at "
               "those variances is invisible, so the noise goes into Cb/Cr only with a larger sigma table.")
def op_chroma_noise(x, level, rng):
    sigma = [0.025, 0.045, 0.07, 0.10, 0.14][level - 1]
    ycc = rgb_to_ycbcr(x)
    ycc[..., 1:] += rng.standard_normal(ycc[..., 1:].shape, dtype=np.float32) * sigma
    return clip01(ycbcr_to_rgb(ycc)), {"sigma_cbcr": sigma, "space": "ycbcr"}


@operator("spatially_correlated_noise", "python", "new",
          note="white Gaussian noise low-pass filtered (sigma 1.5 px) and re-normalised to the target std.")
def op_spatially_correlated_noise(x, level, rng):
    sigma = [0.03, 0.05, 0.075, 0.11, 0.16][level - 1]
    corr = 1.5
    n = gauss(rng.standard_normal(x.shape, dtype=np.float32), corr)
    n = n / (n.std(axis=(0, 1), keepdims=True) + 1e-8) * sigma
    return clip01(x + n), {"sigma": sigma, "corr_sigma_px": corr}


@operator("masked_noise", "python", "new",
          note="noise amplitude = sigma_max x normalised smoothed luma gradient, so it hides in texture (TID2013 #4).")
def op_masked_noise(x, level, rng):
    sigma_max = [0.07, 0.11, 0.16, 0.23, 0.32][level - 1]
    gy, gx = np.gradient(luma(x))
    g = gauss(np.hypot(gx, gy).astype(np.float32), 2.0)
    w = np.clip(g / (np.percentile(g, 99) + 1e-6), 0.0, 1.0).astype(np.float32)
    n = rng.standard_normal(x.shape, dtype=np.float32) * sigma_max * w[..., None]
    return clip01(x + n), {"sigma_max": sigma_max, "mask_mean": float(w.mean())}


@operator("high_frequency_noise", "python", "new",
          note="white noise minus its Gaussian-blurred (sigma 1) version, re-normalised to the target std (TID2013 #5).")
def op_high_frequency_noise(x, level, rng):
    sigma = [0.03, 0.05, 0.07, 0.10, 0.14][level - 1]
    n = rng.standard_normal(x.shape, dtype=np.float32)
    n = n - gauss(n, 1.0)
    n = n / (n.std(axis=(0, 1), keepdims=True) + 1e-8) * sigma
    return clip01(x + n), {"sigma": sigma, "hp_sigma_px": 1.0}


@operator("impulse_noise", "kadis:imnoiseimpulse", "faithful",
          note="imnoise salt & pepper applied to the whole RGB array, i.e. independently per channel (coloured specks).")
def op_impulse_noise(x, level, rng):
    d = [0.001, 0.005, 0.01, 0.02, 0.03][level - 1]
    u = rng.random(x.shape, dtype=np.float32)
    y = x.copy()
    y[u < d / 2] = 0.0
    y[(u >= d / 2) & (u < d)] = 1.0
    return y, {"density": d}


@operator("multiplicative_speckle_noise", "kadis:imnoisemultiplicative", "faithful",
          note="imnoise speckle: J = I + sqrt(12 v) I (U - 0.5).")
def op_multiplicative_speckle_noise(x, level, rng):
    var = [0.001, 0.005, 0.01, 0.02, 0.05][level - 1]
    u = rng.random(x.shape, dtype=np.float32) - 0.5
    return clip01(x + math.sqrt(12 * var) * x * u), {"variance": var}


@operator("shot_poisson_noise", "python", "new",
          note="Poisson(I * photons) / photons per channel; photons per unit intensity 500 .. 12 (ImageNet-C uses 60 .. 3 at 224 px).")
def op_shot_poisson_noise(x, level, rng):
    photons = [500, 200, 80, 30, 12][level - 1]
    y = rng.poisson(np.clip(x, 0, 1) * photons).astype(np.float32) / photons
    return clip01(y), {"photons": photons, "sigma_at_midgrey": math.sqrt(0.5 * photons) / photons}


@operator("pink_noise", "python", "new",
          note="1/f amplitude spectrum (frequencies below 1/48 px^-1 clamped) shared by the three channels, re-normalised to the target std (CSIQ fnoise).")
def op_pink_noise(x, level, rng):
    sigma = [0.03, 0.05, 0.08, 0.12, 0.17][level - 1]
    h, w = x.shape[:2]
    white = rng.standard_normal((h, w), dtype=np.float32)
    F = np.fft.rfft2(white)
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    f = np.maximum(np.sqrt(fx * fx + fy * fy), 1.0 / 48.0)
    F = F / f
    F[0, 0] = 0.0
    n = np.fft.irfft2(F, s=(h, w)).astype(np.float32)
    n = (n - n.mean()) / (n.std() + 1e-8) * sigma
    return clip01(x + n[..., None]), {"sigma": sigma, "amplitude_exponent": 1.0, "f_floor": 1 / 48}


@operator("uniform_noise", "python", "new", note="U(-a, a) per channel with a = sigma sqrt(3) (same sigma ladder as the Gaussian leaves).")
def op_uniform_noise(x, level, rng):
    sigma = [0.03, 0.05, 0.07, 0.10, 0.14][level - 1]
    a = sigma * math.sqrt(3)
    return clip01(x + rng.uniform(-a, a, size=x.shape).astype(np.float32)), {"sigma": sigma, "half_range": a}


@operator("sensor_grain", "kadis:imgrains", "new",
          note="port of the imgrain idea: Lab L grain weighted by (1 - L) so it is strongest in the shadows, half fine and half "
               "slightly blurred (sigma 0.8), plus a/b chroma grain with the same weighting. KADIS never used this operator so the ladder is ours.")
def op_sensor_grain(x, level, rng):
    s = [0.035, 0.06, 0.09, 0.13, 0.18][level - 1]
    lab = rgb_to_lab(x)
    L = lab[..., 0] / 100.0
    fine = rng.standard_normal(L.shape, dtype=np.float32)
    coarse = gauss(rng.standard_normal(L.shape, dtype=np.float32), 0.8)
    coarse /= coarse.std() + 1e-8
    n = (0.5 * fine + 0.5 * coarse) / math.sqrt(0.5)
    wgt = (1.0 - L).astype(np.float32)
    lab[..., 0] = np.clip(L + s * n * wgt, 0, 1) * 100.0
    chroma = rng.standard_normal(lab[..., 1:].shape, dtype=np.float32) * (s * 30.0) * wgt[..., None]
    lab[..., 1:] += chroma
    return lab_to_rgb(lab), {"luma_sigma": s, "chroma_sigma_lab": s * 30.0, "dark_weighting": "1-L"}


@operator("pattern_noise_other", "python", "new", modes=("sine", "checker", "moire"), mode_kw="pattern",
          note="additive fixed-frequency pattern: a sine grating, a checkerboard or the product of two gratings.")
def op_pattern_noise_other(x, level, rng, pattern=None):
    pattern = _pick(rng, ("sine", "checker", "moire"), pattern)
    period = float(rng.uniform(5.0, 14.0))
    angle = float(rng.uniform(0.0, 180.0))
    cell = int(rng.integers(2, 7))
    amp = [0.02, 0.04, 0.07, 0.11, 0.16][level - 1]
    h, w = x.shape[:2]
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    th = math.radians(angle)
    if pattern == "sine":
        p = np.sin(2 * np.pi * (xx * math.cos(th) + yy * math.sin(th)) / period)
    elif pattern == "checker":
        p = ((np.floor(xx / cell) + np.floor(yy / cell)) % 2) * 2.0 - 1.0
    else:
        th2 = th + math.radians(float(rng.uniform(20.0, 70.0)))
        p = np.sin(2 * np.pi * (xx * math.cos(th) + yy * math.sin(th)) / period) * \
            np.sin(2 * np.pi * (xx * math.cos(th2) + yy * math.sin(th2)) / (period * 1.3))
    return clip01(x + amp * p[..., None].astype(np.float32)), \
        {"pattern": pattern, "amplitude": amp, "period_px": period, "angle_deg": angle, "cell_px": cell}


# --------------------------------------------------------------------------------------------------------------------
# blur
# --------------------------------------------------------------------------------------------------------------------
@operator("gaussian_blur", "kadis:imblurgauss", "recalibrated",
          note="KADID sigma 0.1, 0.5, 1, 2, 5: sigma 0.1 is the identity kernel, so level 1 is invisible. Ladder changed to "
               "0.6, 1.0, 1.8, 3.0, 5.0 (KADID's level 5 kept).")
def op_gaussian_blur(x, level, rng):
    sigma = [0.6, 1.0, 1.8, 3.0, 5.0][level - 1]
    return gauss(x, sigma, truncate=2.0), {"sigma": sigma}


@operator("defocus_blur", "kadis:imblurlens", "faithful", note="fspecial('disk', r) with r = 1, 2, 4, 6, 8.")
def op_defocus_blur(x, level, rng):
    radius = [1, 2, 4, 6, 8][level - 1]
    return clip01(conv2(x, disk_kernel(radius))), {"radius": radius}


@operator("motion_blur", "kadis:imblurmotion", "recalibrated",
          note="KADID length 1, 2, 4, 6, 10 with a random angle: length 1 is the identity kernel. Ladder changed to 3, 5, 8, 12, 16 px.")
def op_motion_blur(x, level, rng):
    angle = float(rng.uniform(0.0, 180.0))
    length = [3, 5, 8, 12, 16][level - 1]
    return clip01(conv2(x, motion_kernel(length, angle))), {"length": length, "angle_deg": angle}


@operator("zoom_blur", "imagenet_c", "new",
          note="mean of copies zoomed about the centre by factors 1 .. 1 + z, z = 0.008 .. 0.09 (ImageNet-C's 0.11 .. 0.26 at 224 px is far too strong "
               "at 512 px: its first level already reads as 'strong'); step count grows with the corner displacement.")
def op_zoom_blur(x, level, rng):
    z = [0.008, 0.015, 0.03, 0.055, 0.09][level - 1]
    h, w = x.shape[:2]
    steps = int(np.clip(round(z * max(h, w) / 4.0), 4, 16))
    acc = x.astype(np.float32).copy()
    for s in np.linspace(1.0, 1.0 + z, steps + 1)[1:]:
        acc += scale_about_centre(x, float(s))
    return clip01(acc / (steps + 1)), {"max_zoom": z, "steps": steps}


@operator("glass_blur", "imagenet_c", "new",
          note="Gaussian blur, then `iters` rounds of random integer pixel displacement within +-delta (vectorised gather), then blur again; "
               "(sigma, delta, iters) = (0.5,1,1) (0.8,2,1) (1,2,2) (1.3,3,2) (1.6,4,3), softer than ImageNet-C's 224-px table.")
def op_glass_blur(x, level, rng):
    sigma, delta, iters = [(0.5, 1, 1), (0.8, 2, 1), (1.0, 2, 2), (1.3, 3, 2), (1.6, 4, 3)][level - 1]
    h, w = x.shape[:2]
    y = gauss(x, sigma)
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    for _ in range(iters):
        dy = rng.integers(-delta, delta + 1, size=(h, w))
        dx = rng.integers(-delta, delta + 1, size=(h, w))
        y = y[np.clip(yy + dy, 0, h - 1), np.clip(xx + dx, 0, w - 1)]
    return gauss(y, sigma), {"sigma": sigma, "max_delta": delta, "iterations": iters}


@operator("jitter", "kadis:imjitter", "recalibrated",
          note="imscatter: 5 rounds of per-pixel Gaussian displacement (std = amount px) with bicubic resampling. KADID amount "
               "0.05, 0.1, 0.2, 0.5, 1: the first two are invisible at 512 px. Ladder changed to 0.25, 0.4, 0.6, 0.85, 1.2.")
def op_jitter(x, level, rng):
    amount = [0.25, 0.4, 0.6, 0.85, 1.2][level - 1]
    h, w = x.shape[:2]
    y = x
    for _ in range(5):
        dy = rng.standard_normal((h, w), dtype=np.float32) * amount
        dx = rng.standard_normal((h, w), dtype=np.float32) * amount
        y = warp(y, dy, dx, order=3, mode="nearest")
    return clip01(y), {"amount_px": amount, "iterations": 5}


@operator("smoothing_filter", "python", "new", modes=("median", "mean"), mode_kw="filter",
          note="median (PIL rank filter) or mean (box) filter of size 3, 5, 7, 9, 13.")
def op_smoothing_filter(x, level, rng, filter=None):
    kind = _pick(rng, ("median", "mean"), filter)
    size = [3, 5, 7, 9, 13][level - 1]
    if kind == "median":
        y = to_float(to_image(x).filter(ImageFilter.MedianFilter(size)))
    else:
        y = ndi.uniform_filter(x, size=(size, size, 1), mode="nearest").astype(np.float32)
    return y, {"filter": kind, "size": size}


@operator("downsampling_reconstruction", "python", "new", note="LANCZOS downscale by 1.5, 2, 3, 4, 6 then bicubic upscale back.")
def op_downsampling_reconstruction(x, level, rng):
    f = [1.5, 2.0, 3.0, 4.0, 6.0][level - 1]
    h, w = x.shape[:2]
    small = pil_resize(x, (max(1, round(w / f)), max(1, round(h / f))), Image.Resampling.LANCZOS)
    return clip01(pil_resize(small, (w, h), Image.Resampling.BICUBIC)), {"factor": f, "down": "lanczos", "up": "bicubic"}


@operator("denoising_oversmoothing", "kadis:imdenoise", "recalibrated",
          note="KADID adds Gaussian noise of variance 0.01 .. 0.15 and runs DnCNN. No DnCNN here: the same noise is added and then removed with an "
               "3x3 median and then an edge-aware blend of a light blur at edges and a strong blur (sigma 1.3 .. 4.5) in flat areas, which wipes "
               "texture and leaves faint blotches.")
def op_denoising_oversmoothing(x, level, rng):
    var = [0.01, 0.03, 0.05, 0.1, 0.15][level - 1]
    sig_flat = [1.3, 1.9, 2.6, 3.4, 4.5][level - 1]
    noisy = clip01(x + rng.standard_normal(x.shape, dtype=np.float32) * math.sqrt(var))
    noisy = to_float(to_image(noisy).filter(ImageFilter.MedianFilter(3)))
    gy, gx = np.gradient(luma(x))
    e = gauss(np.hypot(gx, gy).astype(np.float32), 1.5)
    e = np.clip(e / (np.percentile(e, 98) + 1e-6), 0.0, 1.0).astype(np.float32)[..., None]
    y = e * gauss(noisy, 0.8) + (1.0 - e) * gauss(noisy, sig_flat)
    return clip01(y), {"noise_variance": var, "flat_sigma": sig_flat, "edge_sigma": 0.8}


@operator("aliasing_jaggies", "python", "new",
          note="point-sampled (NEAREST, no anti-alias) downscale by 1.5, 2, 3, 4, 6 then bilinear upscale: staircase edges and moire without "
               "the mosaic blocks of pixelation (KADID #21 already is nearest/nearest). Factors 2 and 2.5 tied in PSNR, hence the wider ladder.")
def op_aliasing_jaggies(x, level, rng):
    f = [1.5, 2.0, 3.0, 4.0, 6.0][level - 1]
    h, w = x.shape[:2]
    small = pil_resize(x, (max(1, round(w / f)), max(1, round(h / f))), Image.Resampling.NEAREST)
    return clip01(pil_resize(small, (w, h), Image.Resampling.BILINEAR)), {"factor": f, "down": "nearest", "up": "bilinear"}


# --------------------------------------------------------------------------------------------------------------------
# compression
# --------------------------------------------------------------------------------------------------------------------
@operator("jpeg", "kadis:imcompressjpeg", "faithful", note="libjpeg quality 43, 36, 24, 7, 4 (4:2:0).")
def op_jpeg(x, level, rng):
    q = [43, 36, 24, 7, 4][level - 1]
    return pil_roundtrip(x, "JPEG", quality=q), {"quality": q}


if HAS_JP2K:
    @operator("jpeg2000", "kadis:imcompressjp2k", "faithful",
              note="OpenJPEG, irreversible 9/7 wavelet, compression ratio 16, 32, 45, 120, 400 (MATLAB imwrite 'CompressionRatio').")
    def op_jpeg2000(x, level, rng):
        ratio = [16, 32, 45, 120, 400][level - 1]
        y = pil_roundtrip(x, "JPEG2000", quality_mode="rates", quality_layers=[ratio], irreversible=True)
        return y, {"compression_ratio": ratio}

_CODECS = tuple(c for c, ok in (("avif", HAS_AVIF), ("webp", HAS_WEBP)) if ok)
if _CODECS:
    @operator("modern_codec", "python", "new", modes=_CODECS, mode_kw="codec",
              note="AVIF (AV1 intra, quality 60, 40, 25, 12, 3; smooth, banded, large-block seams) or WebP (VP8 intra, quality 50, 25, 10, 3, 0; "
                   "WebP alone never gets worse than about 26 dB on a 512-px image), chosen per image and recorded.")
    def op_modern_codec(x, level, rng, codec=None):
        codec = _pick(rng, _CODECS, codec)
        if codec == "avif":
            q = [60, 40, 25, 12, 3][level - 1]
            return pil_roundtrip(x, "AVIF", quality=q, speed=8), {"codec": codec, "quality": q}
        q = [50, 25, 10, 3, 0][level - 1]
        return pil_roundtrip(x, "WEBP", quality=q, method=4), {"codec": codec, "quality": q}


@operator("color_quantization_dither", "kadis:imcolorquantize", "faithful",
          note="rgb2ind(I, n) with its default Floyd-Steinberg dither, n = 64, 48, 32, 16, 8 colours (PIL median cut).")
def op_color_quantization_dither(x, level, rng):
    n = [64, 48, 32, 16, 8][level - 1]
    img = to_image(x)
    palette = img.quantize(colors=n, method=Image.Quantize.MEDIANCUT)  # PIL ignores `dither` unless a palette is passed
    q = img.quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG)
    return to_float(q.convert("RGB")), {"colors": n, "dither": "floyd-steinberg"}


def _kmeans_thresholds(hist: Array, k: int, iters: int = 60) -> Array:
    """k thresholds minimising within-class variance on a 256-bin histogram (multi-level Otsu = 1-D k-means)."""
    bins = (np.arange(256) + 0.5) / 256.0
    cdf = np.cumsum(hist) / hist.sum()
    cent = np.interp((np.arange(k + 1) + 0.5) / (k + 1), cdf, bins)
    for _ in range(iters):
        edges = (cent[:-1] + cent[1:]) / 2
        lab = np.searchsorted(edges, bins)
        new = cent.copy()
        for j in range(k + 1):
            m = lab == j
            if hist[m].sum() > 0:
                new[j] = (hist[m] * bins[m]).sum() / hist[m].sum()
        if np.allclose(new, cent, atol=1e-6):
            break
        cent = new
    return (cent[:-1] + cent[1:]) / 2


@operator("quantization_posterization", "kadis:imnoisequantize", "faithful",
          note="multithresh(I, n) over the pooled RGB values with n = 20, 16, 13, 10, 7 thresholds (multi-Otsu via 1-D k-means), then "
               "imquantize with values [0, t2 .. tn, 1]: each band takes its upper threshold.")
def op_quantization_posterization(x, level, rng):
    n = [20, 16, 13, 10, 7][level - 1]
    hist = np.bincount(to_uint8(x).ravel(), minlength=256).astype(np.float64)
    t = _kmeans_thresholds(hist, n)
    values = np.concatenate([[0.0], t[1:], [1.0]]).astype(np.float32)
    idx = np.searchsorted(t, x, side="right")  # band k: t[k-1] < x <= t[k]
    return values[idx], {"thresholds": n, "grey_levels": n + 1}


@operator("compression_of_noisy_image", "python", "new", note="Gaussian noise (sigma 0.03 .. 0.14) then JPEG quality 45 .. 8 (TID2013 #21).")
def op_compression_of_noisy_image(x, level, rng):
    sigma = [0.03, 0.05, 0.07, 0.10, 0.14][level - 1]
    q = [45, 35, 25, 15, 8][level - 1]
    noisy = clip01(x + rng.standard_normal(x.shape, dtype=np.float32) * sigma)
    return pil_roundtrip(noisy, "JPEG", quality=q), {"noise_sigma": sigma, "jpeg_quality": q}


# --------------------------------------------------------------------------------------------------------------------
# transmission
# --------------------------------------------------------------------------------------------------------------------
@operator("local_block_distortion", "kadis:imcolorblock", "faithful",
          note="2, 4, 6, 8, 10 random 32x32 rectangles (scaled with the short side / 384); each is either a flat random colour (KADID) or the "
               "same content shifted in intensity by +-0.25 .. 0.5.")
def op_local_block_distortion(x, level, rng):
    n = [2, 4, 6, 8, 10][level - 1]
    h, w = x.shape[:2]
    size = max(8, int(round(32 * min(h, w) / 384.0)))
    y = x.copy()
    blocks = []
    for _ in range(n):
        bx = int(rng.integers(0, max(1, w - size + 1)))
        by = int(rng.integers(0, max(1, h - size + 1)))
        if rng.random() < 0.5:
            col = rng.random(3).astype(np.float32)
            y[by:by + size, bx:bx + size] = col
            blocks.append({"x": bx, "y": by, "size": size, "mode": "flat", "color": col.tolist()})
        else:
            shift = float(rng.choice([-1, 1]) * rng.uniform(0.25, 0.5))
            y[by:by + size, bx:bx + size] = np.clip(x[by:by + size, bx:bx + size] + shift, 0, 1)
            blocks.append({"x": bx, "y": by, "size": size, "mode": "intensity_shift", "shift": shift})
    return y, {"n_blocks": n, "block_size": size, "blocks": blocks}


@operator("non_eccentricity_patch", "kadis:imnoneccentricity", "faithful",
          note="20, 40, 60, 80, 100 16x16 patches each copied to a position within +-8 px.")
def op_non_eccentricity_patch(x, level, rng):
    n = [20, 40, 60, 80, 100][level - 1]
    ps, radius = 16, 16
    h, w = x.shape[:2]
    y = x.copy()
    for _ in range(n):
        xs = int(round(rng.random() * (w - ps - 2 * radius))) + radius
        ys = int(round(rng.random() * (h - ps - 2 * radius))) + radius
        patch = y[ys:ys + ps, xs:xs + ps].copy()
        xd = int(round((rng.random() - 0.5) * radius + xs))
        yd = int(round((rng.random() - 0.5) * radius + ys))
        y[yd:yd + ps, xd:xd + ps] = patch
    return y, {"n_patches": n, "patch_size": ps, "radius": radius}


@operator("ghosting", "python", "new", note="blend of a copy shifted by 3 .. 16 px (random direction) with weight 0.12 .. 0.45.")
def op_ghosting(x, level, rng):
    angle = float(rng.uniform(0.0, 360.0))
    alpha = [0.12, 0.2, 0.28, 0.36, 0.45][level - 1]
    r = [3, 5, 8, 12, 16][level - 1]
    dy, dx = int(round(r * math.sin(math.radians(angle)))), int(round(r * math.cos(math.radians(angle))))
    if dy == 0 and dx == 0:
        dx = r
    y = (1 - alpha) * x + alpha * shift_replicate(x, dy, dx)
    return clip01(y), {"alpha": alpha, "shift_px": r, "dx": dx, "dy": dy}


# --------------------------------------------------------------------------------------------------------------------
# colour
# --------------------------------------------------------------------------------------------------------------------
@operator("saturation_change", "kadis:imsaturate", "recalibrated", directional=True, modes=("decrease", "increase"), mode_kw="direction",
          note="Lab a/b scaled (imsaturate). KADID #8 increase 1, 2, 3, 6, 9 (level 1 is the identity, 6 and 9 are both fully clipped neon) -> "
               "1.4, 1.8, 2.5, 3.5, 6; KADID #7 decrease is HSV S x 0.4, 0.2, 0.1, 0, -0.4 (level 1 already strong, level 5 inverts hue) -> "
               "Lab chroma x 0.75, 0.55, 0.35, 0.15, 0.")
def op_saturation_change(x, level, rng, direction=None):
    direction = _pick(rng, ("decrease", "increase"), direction)
    factor = ([0.75, 0.55, 0.35, 0.15, 0.0] if direction == "decrease" else [1.4, 1.8, 2.5, 3.5, 6.0])[level - 1]
    lab = rgb_to_lab(x)
    lab[..., 1:] *= factor
    return lab_to_rgb(lab), {"direction": direction, "chroma_factor": factor, "space": "lab"}


@operator("color_shift_cast", "python", "new",
          note="uniform white-balance error: per-channel gains 1 + m v with a random zero-mean tint direction v (|v|max = 1) and m = 0.04 .. 0.26. "
               "KADID's imcolorshift is a spatial shift of the green channel at edges (fringing), which is not this leaf.")
def op_color_shift_cast(x, level, rng):
    v = rng.standard_normal(3)
    v -= v.mean()
    v /= np.abs(v).max() + 1e-8
    m = [0.04, 0.08, 0.13, 0.19, 0.26][level - 1]
    gains = (1.0 + m * v).astype(np.float32)
    return clip01(x * gains), {"magnitude": m, "gains": gains.tolist()}


@operator("chromatic_aberration", "python", "new",
          note="R scaled by 1 + k and B by 1 - k about the centre (lateral CA), k = 0.002 .. 0.016, i.e. 0.6 .. 5 px fringes at the corners of a 512x384 frame.")
def op_chromatic_aberration(x, level, rng):
    k = [0.002, 0.004, 0.007, 0.011, 0.016][level - 1]
    y = x.copy()
    y[..., 0] = scale_about_centre(x[..., 0:1], 1.0 + k)[..., 0]
    y[..., 2] = scale_about_centre(x[..., 2:3], 1.0 - k)[..., 0]
    h, w = x.shape[:2]
    return clip01(y), {"radial_scale": k, "corner_shift_px": k * math.hypot(h / 2, w / 2)}


@operator("color_diffusion", "kadis:imcolordiffuse", "recalibrated",
          note="Lab a/b Gaussian-blurred with sigma 1.5 amount + 2 = 3.5, 6.5, 11, 14, 20 (KADID amounts 1, 3, 6, 8, 12). KADID also multiplies "
               "a/b by `amount` (a x12 saturation boost that swamps the bleeding); here the gain is tamed to 1, 1.2, 1.4, 1.7, 2 so the smeared colour "
               "stays visible without turning into saturation_change.")
def op_color_diffusion(x, level, rng):
    amount = [1, 3, 6, 8, 12][level - 1]
    gain = [1.0, 1.2, 1.4, 1.7, 2.0][level - 1]
    sigma = 1.5 * amount + 2
    lab = rgb_to_lab(x)
    lab[..., 1:] = gauss(lab[..., 1:].astype(np.float32), sigma) * gain
    return lab_to_rgb(lab), {"sigma": sigma, "kadid_amount": amount, "chroma_gain": gain}


# --------------------------------------------------------------------------------------------------------------------
# tone
# --------------------------------------------------------------------------------------------------------------------
@operator("overexposure_brighten", "kadis:imbrighten", "faithful", directional=True,
          note="curves(I, 0.5 + a/2) per channel blended 2:1 with the same curve on Lab L; a = 0.1, 0.2, 0.4, 0.7, 1.1.")
def op_overexposure_brighten(x, level, rng):
    a = [0.1, 0.2, 0.4, 0.7, 1.1][level - 1]
    j = curves(x, 0.5 + a / 2)
    lab = rgb_to_lab(x)
    lab[..., 0] = curves(lab[..., 0] / 100.0, 0.5 + a / 2) * 100.0
    return clip01((2 * j + lab_to_rgb(lab)) / 3), {"amount": a, "direction": "increase"}


@operator("underexposure_darken", "kadis:imdarken", "faithful", directional=True,
          note="curves(I, 0.5 - a/2) per channel; a = 0.05, 0.1, 0.2, 0.4, 0.8.")
def op_underexposure_darken(x, level, rng):
    a = [0.05, 0.1, 0.2, 0.4, 0.8][level - 1]
    return curves(x, 0.5 - a / 2), {"amount": a, "direction": "decrease"}


@operator("mean_shift", "kadis:immeanshift", "recalibrated", directional=True, modes=("up", "down"), mode_kw="direction",
          note="KADID adds 0.15, 0.08, 0, -0.08, -0.15 (level 3 is the identity, levels mix directions). Here |shift| = 0.04, 0.08, 0.13, 0.19, 0.26 "
               "with a random sign recorded as `direction`.")
def op_mean_shift(x, level, rng, direction=None):
    direction = _pick(rng, ("up", "down"), direction)
    s = [0.04, 0.08, 0.13, 0.19, 0.26][level - 1]
    shift = s if direction == "up" else -s
    return clip01(x + shift), {"direction": direction, "shift": shift}


@operator("contrast_change", "kadis:imcontrastc", "recalibrated", directional=True, modes=("decrease", "increase"), mode_kw="direction",
          note="curves(I, [0.25 - a/4, 0.75 + a/4]). KADID a = 0.3, 0.15, 0, -0.4, -0.6 (level 3 is the identity, levels mix directions). Here "
               "increase a = 0.08, 0.15, 0.25, 0.4, 0.6 and decrease a = -0.3, -0.45, -0.6, -0.75, -0.9 (the curve is much more visible for positive a), "
               "sign recorded as `direction`.")
def op_contrast_change(x, level, rng, direction=None):
    direction = _pick(rng, ("decrease", "increase"), direction)
    a = ([0.08, 0.15, 0.25, 0.4, 0.6] if direction == "increase" else [-0.3, -0.45, -0.6, -0.75, -0.9])[level - 1]
    return curves(x, [0.25 - a / 4, 0.75 + a / 4]), {"direction": direction, "amount": a}


@operator("oversharpening", "kadis:imsharpenHi", "faithful",
          note="imsharpen on Lab L: unsharp mask with Gaussian radius 3 and amount 1, 2, 3, 6, 12.")
def op_oversharpening(x, level, rng):
    amount = [1, 2, 3, 6, 12][level - 1]
    lab = rgb_to_lab(x)
    L = lab[..., 0].astype(np.float32)
    lab[..., 0] = np.clip(L + amount * (L - gauss(L, 3.0)), 0.0, 100.0)
    return lab_to_rgb(lab), {"amount": amount, "radius": 3.0}


@operator("uneven_illumination", "python", "new", modes=("vignette", "flare", "both"),
          note="vignetting (corners darkened by 15 .. 80 % with an off-centre optical axis) and/or an additive warm flare blob (amplitude 0.12 .. 0.6).")
def op_uneven_illumination(x, level, rng, mode=None):
    mode = _pick(rng, ("vignette", "flare", "both"), mode)
    h, w = x.shape[:2]
    cy, cx = h * (0.5 + rng.uniform(-0.15, 0.15)), w * (0.5 + rng.uniform(-0.15, 0.15))
    fy, fx = h * rng.uniform(0.0, 1.0), w * rng.uniform(0.0, 1.0)
    fr = min(h, w) * rng.uniform(0.25, 0.45)
    v = [0.15, 0.3, 0.45, 0.6, 0.8][level - 1]
    amp = [0.12, 0.22, 0.32, 0.45, 0.6][level - 1]
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    y = x.copy()
    params = {"mode": mode}
    if mode in ("vignette", "both"):
        r2 = ((yy - cy) ** 2 + (xx - cx) ** 2) / (0.25 * (h * h + w * w))
        y = y * (1.0 - v * np.clip(r2, 0, 1))[..., None]
        params.update({"vignette_strength": v, "axis": [cx, cy]})
    if mode in ("flare", "both"):
        blob = np.exp(-((yy - fy) ** 2 + (xx - fx) ** 2) / (2 * fr * fr)).astype(np.float32)
        y = y + amp * blob[..., None] * np.array([1.0, 0.95, 0.85], np.float32)
        params.update({"flare_amplitude": amp, "flare_centre": [fx, fy], "flare_sigma_px": fr})
    return clip01(y), params


# --------------------------------------------------------------------------------------------------------------------
# spatial
# --------------------------------------------------------------------------------------------------------------------
@operator("pixelation", "kadis:impixelate", "faithful",
          note="nearest downscale to z = 0.95 - s^0.6 of the size (s = 0.01, 0.05, 0.1, 0.2, 0.5 -> z = 0.89, 0.78, 0.70, 0.57, 0.29) then nearest upscale.")
def op_pixelation(x, level, rng):
    s = [0.01, 0.05, 0.1, 0.2, 0.5][level - 1]
    z = 0.95 - s ** 0.6
    h, w = x.shape[:2]
    small = pil_resize(x, (max(1, round(w * z)), max(1, round(h * z))), Image.Resampling.NEAREST)
    return pil_resize(small, (w, h), Image.Resampling.NEAREST), {"strength": s, "scale": z}


@operator("geometric_warp", "python", "new", modes=("elastic", "affine"),
          note="elastic: smooth random displacement field (sigma 24 px) with amplitude 1.5 .. 12 px; affine: rotation 0.8 .. 8 deg plus shear "
               "0.01 .. 0.08 about the centre (0.5 deg was invisible without the reference); reflect fill.")
def op_geometric_warp(x, level, rng, mode=None):
    mode = _pick(rng, ("elastic", "affine"), mode)
    h, w = x.shape[:2]
    if mode == "elastic":
        alpha = [1.5, 3.0, 5.0, 8.0, 12.0][level - 1]
        dy = lowfreq_field((h, w), rng, 24.0) * alpha
        dx = lowfreq_field((h, w), rng, 24.0) * alpha
        return warp(x, dy, dx, order=1, mode="reflect"), {"mode": mode, "amplitude_px": alpha, "field_sigma_px": 24.0}
    sign_r, sign_s = rng.choice([-1, 1]), rng.choice([-1, 1])
    rot = [0.8, 1.5, 3.0, 5.0, 8.0][level - 1] * sign_r
    shear = [0.01, 0.02, 0.035, 0.055, 0.08][level - 1] * sign_s
    th = math.radians(rot)
    A = np.array([[math.cos(th), -math.sin(th) + shear], [math.sin(th), math.cos(th)]])  # output -> input, (row, col)
    c = np.array([(h - 1) / 2.0, (w - 1) / 2.0])
    offset = c - A @ c
    M = np.eye(3)
    M[:2, :2] = A
    y = ndi.affine_transform(x, M, offset=[offset[0], offset[1], 0.0], order=1, mode="reflect").astype(np.float32)
    return clip01(y), {"mode": mode, "rotation_deg": float(rot), "shear": float(shear)}


@operator("occlusion", "python", "new",
          note="one dark, irregular, soft-edged blob (radial bump + low-frequency noise thresholded at the quantile) covering 5, 9, 14, 21, 30 % of the frame.")
def op_occlusion(x, level, rng):
    frac = [0.05, 0.09, 0.14, 0.21, 0.30][level - 1]
    h, w = x.shape[:2]
    cy, cx = h * rng.uniform(0.1, 0.9), w * rng.uniform(0.1, 0.9)
    colour = np.array([0.10, 0.06, 0.05], np.float32) * rng.uniform(0.3, 1.0)
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    field = -((yy - cy) ** 2 + (xx - cx) ** 2) / (0.5 * min(h, w)) ** 2 + 0.35 * lowfreq_field((h, w), rng, 20.0)
    thr = np.quantile(field, 1.0 - frac)
    m = gauss((field >= thr).astype(np.float32), 6.0)[..., None]
    return clip01(x * (1 - m) + colour * m), {"area_frac": frac, "centre": [cx, cy], "color": colour.tolist()}


# --------------------------------------------------------------------------------------------------------------------
# environment
# --------------------------------------------------------------------------------------------------------------------
@operator("haze_fog", "python", "new",
          note="I t + A (1 - t), A ~ U(0.8, 0.95) grey, t = exp(-beta d) with a smooth depth field (farther towards the top + low-frequency noise); "
               "beta = 0.2, 0.45, 0.85, 1.5, 2.5 (mean transmission about 0.88 .. 0.2).")
def op_haze_fog(x, level, rng):
    beta = [0.2, 0.45, 0.85, 1.5, 2.5][level - 1]
    h, w = x.shape[:2]
    A = float(rng.uniform(0.80, 0.95))
    yy = np.linspace(1.0, 0.0, h, dtype=np.float32)[:, None] * np.ones((1, w), np.float32)
    d = np.clip(0.45 + 0.4 * yy + 0.2 * lowfreq_field((h, w), rng, 40.0), 0.05, 1.5)
    t = np.exp(-beta * d).astype(np.float32)[..., None]
    return clip01(x * t + A * (1 - t)), {"beta": beta, "airlight": A, "mean_transmission": float(t.mean())}


@operator("weather_particles", "python", "new", modes=("rain", "snow"),
          note="rain: sparse bright specks (0.0015 .. 0.016 of pixels) motion-blurred into near-vertical streaks (length 8 .. 24 px), screen-blended; "
               "snow: soft bright flakes (0.0008 .. 0.008 of pixels, sigma 1 .. 2.4 px) plus a light veil.")
def op_weather_particles(x, level, rng, mode=None):
    mode = _pick(rng, ("rain", "snow"), mode)
    h, w = x.shape[:2]
    density = ([0.0015, 0.003, 0.006, 0.010, 0.016] if mode == "rain" else [0.0008, 0.0016, 0.003, 0.005, 0.008])[level - 1]
    seeds = (rng.random((h, w), dtype=np.float32) < density).astype(np.float32) * rng.uniform(0.5, 1.0, (h, w)).astype(np.float32)
    if mode == "rain":
        length = [8, 12, 16, 20, 24][level - 1]
        angle = 90.0 + float(rng.normal(0.0, 12.0))
        layer = conv2(seeds, motion_kernel(length, angle)) * length * 0.9
        params = {"mode": mode, "density": density, "streak_length": length, "angle_deg": angle}
    else:
        size = [1.0, 1.3, 1.6, 2.0, 2.4][level - 1]
        layer = gauss(seeds, size) * (2 * math.pi * size * size) * 0.9
        params = {"mode": mode, "density": density, "flake_sigma_px": size}
    layer = np.clip(layer, 0, 1)[..., None]
    y = x + layer * (1 - x)
    if mode == "snow":
        veil = 0.03 * level
        y = y * (1 - veil) + veil
        params["veil"] = veil
    return clip01(y), params


# --------------------------------------------------------------------------------------------------------------------
# composition helpers
# --------------------------------------------------------------------------------------------------------------------
REGION_AREA_FRAC = (0.15, 0.45)     # default box area as a fraction of the frame
REGION_FEATHER = 12                 # Gaussian feather of the box mask (sigma = feather / 2 px)
PLACEMENTS = ("random", "salient", "nonsalient", "given")


def apply_regional(img, op: Operator | str, level: int, rng: np.random.Generator, area_frac=REGION_AREA_FRAC,
                   feather: int = REGION_FEATHER, box=None, placement: str | None = None, saliency=None,
                   **opts) -> tuple[Image.Image, dict]:
    """Apply `op` inside one axis-aligned box, blended with a feathered mask.

    Without `box` the box is drawn at random (area fraction in `area_frac`, aspect exp(U(-0.6, 0.6)), uniform
    position), exactly as before. With `box` = (x, y, w, h) px (e.g. from `saliency.place_box`) that box is used and
    `placement` should say how it was chosen ("salient" | "nonsalient" | "random"; "given" when not stated). The
    operator runs on the whole image and is masked in, so spatial operators keep their geometry. `params` gains
    `region` = {x, y, w, h, feather, area_frac}, `placement`, `box_saliency` (mean of `saliency.saliency_map` inside
    the box; pass the map as `saliency` to avoid recomputing it) and `image_saliency_mean`.
    """
    if isinstance(op, str):
        op = OPERATORS[op]
    if level not in LEVELS:
        raise ValueError(f"level must be in 1..5, got {level!r}")
    x = to_float(img)
    h, w = x.shape[:2]
    if box is None:
        frac = float(rng.uniform(*area_frac))
        aspect = math.exp(float(rng.uniform(-0.6, 0.6)))
        bw = int(round(min(w, math.sqrt(frac * h * w * aspect))))
        bh = int(round(min(h, frac * h * w / max(bw, 1))))
        bw, bh = max(bw, 8), max(bh, 8)
        x0 = int(rng.integers(0, w - bw + 1))
        y0 = int(rng.integers(0, h - bh + 1))
        placement = placement or "random"
    else:
        x0, y0, bw, bh = (int(v) for v in box)
        if bw < 1 or bh < 1 or x0 < 0 or y0 < 0 or x0 + bw > w or y0 + bh > h:
            raise ValueError(f"box {box!r} does not fit a {w}x{h} image")
        frac = bw * bh / float(h * w)
        placement = placement or "given"
    if placement not in PLACEMENTS:
        raise ValueError(f"placement must be one of {PLACEMENTS}, got {placement!r}")
    y, params = op.fn(x, int(level), rng, **opts)
    m = np.zeros((h, w), np.float32)
    m[y0:y0 + bh, x0:x0 + bw] = 1.0
    if feather > 0:
        m = ndi.gaussian_filter(m, feather / 2.0, mode="constant")
    out = x * (1 - m[..., None]) + y * m[..., None]
    sal = saliency_map(x) if saliency is None else np.asarray(saliency, dtype=np.float32)
    if sal.shape != (h, w):
        raise ValueError(f"saliency map {sal.shape} does not match the image {(h, w)}")
    params = dict(params)
    params["region"] = {"x": x0, "y": y0, "w": bw, "h": bh, "feather": feather, "area_frac": frac}
    params["placement"] = placement
    params["box_saliency"] = round(box_mean(sal, (x0, y0, bw, bh)), 4)
    params["image_saliency_mean"] = round(float(sal.mean()), 4)
    return to_image(out), _py(params)


def apply_chain(img, steps, rng: np.random.Generator) -> tuple[Image.Image, list[dict]]:
    """Apply [(leaf, level), ...] in order, staying in float between steps. Returns (image, [{leaf, level, params}, ...])."""
    x = to_float(img)
    log = []
    for leaf, level in steps:
        if level not in LEVELS:
            raise ValueError(f"level must be in 1..5, got {level!r}")
        x, params = OPERATORS[leaf].fn(x, int(level), rng)
        log.append({"leaf": leaf, "level": int(level), "params": _py(params)})
    return to_image(x), log


SKIPPED: dict[str, str] = {
    "comfort_noise": "codec-synthesised texture; needs a specific codec (no operator)",
    "channel_bit_errors": "needs a real bitstream to corrupt (JPEG2000 / H.264 decoder behaviour); out of scope for a pixel operator",
    "learned_codec": "needs a trained neural codec",
    "screen_content_codec": "screen-content material; out of photographic scope",
    "stitching_projection": "needs multi-view / 360 content",
    "rendering_artifacts": "needs a renderer",
    "gamut_mapping": "no agreed pixel-level operator; covered loosely by saturation_change / color_shift_cast",
    "tone_mapping": "needs HDR source material",
    "super_resolution_artifacts": "needs an SR network",
    "restoration_artifacts": "needs a restoration network",
    "retouching_filter": "stylistic recipes, not a graded degradation",
    "generative_structure_artifacts": "needs a generative model",
    "generative_texture_artifacts": "needs a generative model",
    "none": "pristine (written by make_set --pristine)",
    "intentional_effect": "not a degradation",
}


def describe() -> list[dict]:
    """One row per operator for the README / manifest header."""
    return [{"leaf": op.leaf, "family": op.family, "source": op.source, "calibration": op.calibration,
             "directional": op.directional, "modes": list(op.modes), "mode_kw": op.mode_kw, "note": op.note}
            for op in OPERATORS.values()]


__all__ = ["OPERATORS", "Operator", "LEVELS", "SKIPPED", "apply_regional", "apply_chain", "severity_word", "describe",
           "REGION_AREA_FRAC", "REGION_FEATHER", "PLACEMENTS",
           "to_float", "to_image", "HAS_JP2K", "HAS_WEBP", "HAS_AVIF"]
