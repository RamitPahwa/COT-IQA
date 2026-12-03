"""Cheap bottom-up saliency and saliency-aware box placement for the regional synthesis (NumPy + SciPy only).

`saliency_map(img)` is a 50/50 mix of two maps, each normalised to [0,1]:

* spectral residual (Hou and Zhang, CVPR 2007): the luminance is downscaled to 64 px wide, the log-amplitude spectrum
  minus its 3x3 box-filtered version is put back with the original phase, inverse-FFT'd, squared, Gaussian-smoothed
  and bilinearly upsampled to the input size. It fires on whatever is spectrally unusual: the subject against a
  repetitive or smooth background.
* local contrast: the standard deviation of luminance in a ~16 px window (edges, texture, high-contrast detail).

`place_box(sal, area_frac, mode, rng)` draws a box size (aspect ratio w/h log-uniform in [0.6, 1.7], area fraction
uniform in `area_frac`) and places it at the grid position (stride 16 px) with the highest ("salient") or lowest
("nonsalient") mean saliency, ties broken at random, or anywhere ("random", the old regional behaviour). The box
is (x, y, w, h) in pixels; the mean saliency inside is `box_mean(sal, box)`.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ASPECT_RANGE = (0.6, 1.7)   # box w/h
STRIDE = 16                 # candidate grid, px
SR_WIDTH = 64               # spectral residual working width (Hou and Zhang use 64 px)
SR_SIGMA = 3.0              # Gaussian smoothing of the residual map, px at the 64-px scale
CONTRAST_WINDOW = 16        # local-std window, px at full resolution


def _luma(img) -> np.ndarray:
    """PIL image or HxW / HxWx3 uint8 / float array -> float32 luminance in [0,1]."""
    if isinstance(img, Image.Image):
        a = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    else:
        a = np.asarray(img)
        a = a.astype(np.float32) / 255.0 if a.dtype == np.uint8 else a.astype(np.float32, copy=False)
    if a.ndim == 2:
        return np.clip(a, 0.0, 1.0)
    a = a[..., :3]
    return np.clip(0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2], 0.0, 1.0).astype(np.float32)


def _unit(x: np.ndarray, hi_pct: float | None = None) -> np.ndarray:
    """Min-max normalise to [0,1]; with hi_pct the top is a percentile (robust to a few hot pixels)."""
    lo = float(x.min())
    hi = float(np.percentile(x, hi_pct)) if hi_pct is not None else float(x.max())
    if hi - lo <= 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def spectral_residual(y: np.ndarray) -> np.ndarray:
    """Hou and Zhang spectral residual saliency of a float luminance image at the input size, in [0,1] (99.5th pct = 1)."""
    h, w = y.shape
    sw = min(SR_WIDTH, w)
    sh = max(8, round(h * sw / w))
    small = np.asarray(Image.fromarray(y, mode="F").resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float64)
    f = np.fft.fft2(small)
    log_amp = np.log(np.abs(f) + 1e-8)
    phase = np.angle(f)
    residual = log_amp - ndi.uniform_filter(log_amp, size=3, mode="wrap")
    sal = np.abs(np.fft.ifft2(np.exp(residual + 1j * phase))) ** 2
    sal = ndi.gaussian_filter(sal, SR_SIGMA, mode="nearest")
    sal = np.asarray(Image.fromarray(sal.astype(np.float32), mode="F").resize((w, h), Image.Resampling.BILINEAR))
    return _unit(sal, hi_pct=99.5)   # a single hot spot must not flatten the rest of the map


def local_contrast(y: np.ndarray, window: int = CONTRAST_WINDOW) -> np.ndarray:
    """Local standard deviation of luminance in a `window` px box, lightly smoothed, in [0,1] (99.5th percentile = 1)."""
    mu = ndi.uniform_filter(y, size=window, mode="reflect")
    mu2 = ndi.uniform_filter(y * y, size=window, mode="reflect")
    std = np.sqrt(np.maximum(mu2 - mu * mu, 0.0))
    std = ndi.gaussian_filter(std, window / 4.0, mode="reflect")
    return _unit(std, hi_pct=99.5)


def saliency_map(img) -> np.ndarray:
    """float32 HxW saliency in [0,1]: 0.5 spectral residual + 0.5 local contrast, re-normalised."""
    y = _luma(img)
    sal = 0.5 * spectral_residual(y) + 0.5 * local_contrast(y)
    return _unit(sal)


def box_mean(sal: np.ndarray, box) -> float:
    x, y, w, h = (int(v) for v in box)
    return float(sal[y:y + h, x:x + w].mean())


def draw_box_size(shape: tuple[int, int], area_frac, rng: np.random.Generator, aspect=ASPECT_RANGE,
                  min_side: int = 8) -> tuple[int, int, float]:
    """(w, h, area_frac) for an image of `shape` = (H, W); aspect w/h log-uniform in `aspect`, area uniform in `area_frac`."""
    h, w = shape
    lo, hi = (area_frac, area_frac) if np.isscalar(area_frac) else area_frac
    frac = float(rng.uniform(lo, hi))
    ar = math.exp(float(rng.uniform(math.log(aspect[0]), math.log(aspect[1]))))
    bw = int(round(min(w, math.sqrt(frac * h * w * ar))))
    bh = int(round(min(h, frac * h * w / max(bw, 1))))
    return max(min(bw, w), min_side), max(min(bh, h), min_side), frac


def place_box(sal: np.ndarray, area_frac=(0.15, 0.45), mode: str = "random", rng: np.random.Generator | None = None,
              stride: int = STRIDE) -> tuple[int, int, int, int]:
    """(x, y, w, h): box of random size whose mean saliency is maximal ("salient"), minimal ("nonsalient") or
    unconstrained ("random") over positions on a `stride` px grid (plus the far edge); ties are broken randomly."""
    if mode not in ("random", "salient", "nonsalient"):
        raise ValueError(f"mode must be random | salient | nonsalient, got {mode!r}")
    rng = np.random.default_rng() if rng is None else rng
    h, w = sal.shape
    bw, bh, _ = draw_box_size((h, w), area_frac, rng)
    if mode == "random":
        return int(rng.integers(0, w - bw + 1)), int(rng.integers(0, h - bh + 1)), bw, bh
    xs = list(range(0, w - bw + 1, stride))
    ys = list(range(0, h - bh + 1, stride))
    if xs[-1] != w - bw:
        xs.append(w - bw)
    if ys[-1] != h - bh:
        ys.append(h - bh)
    # integral image -> mean saliency of every candidate at once
    ii = np.zeros((h + 1, w + 1), np.float64)
    ii[1:, 1:] = np.cumsum(np.cumsum(sal, axis=0), axis=1)
    xa, ya = np.asarray(xs)[None, :], np.asarray(ys)[:, None]
    sums = ii[ya + bh, xa + bw] - ii[ya, xa + bw] - ii[ya + bh, xa] + ii[ya, xa]
    means = sums / float(bw * bh)
    target = means.max() if mode == "salient" else means.min()
    tie = np.argwhere(np.abs(means - target) <= 1e-6)
    iy, ix = tie[int(rng.integers(len(tie)))]
    return int(xs[ix]), int(ys[iy]), bw, bh


__all__ = ["saliency_map", "spectral_residual", "local_contrast", "place_box", "box_mean", "draw_box_size",
           "ASPECT_RANGE", "STRIDE"]
