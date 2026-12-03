"""Strict score parsing, correlation metrics and grouped bootstrap for IQA evaluation.

Nothing here fits a mapping on test data: predictions are used exactly as the
model emitted them. Failed parses stay as None and count against coverage;
they are never replaced with random or median scores.
"""
from __future__ import annotations

import math
import re
from typing import Any, Callable, Sequence

import numpy as np
from scipy import stats

DIRECT_PATTERN = re.compile(r"\s*(?:<answer>\s*)?([1-5](?:\.\d{1,3})?)\s*(?:</answer>)?\s*")
ANSWER_PATTERN = re.compile(r"<answer>\s*([^<]*?)\s*</answer>", re.S)


def _in_scale(value: float) -> bool:
    return math.isfinite(value) and 1.0 <= value <= 5.0


def parse_direct(text: str) -> float | None:
    """Accept only a bare number on the 1-5 scale, optionally wrapped in <answer>."""
    match = DIRECT_PATTERN.fullmatch(text)
    if match is None:
        return None
    value = float(match.group(1))
    return value if _in_scale(value) else None


def parse_reasoning(text: str) -> float | None:
    """Require exactly one <answer>number</answer> block, after any reasoning."""
    blocks = ANSWER_PATTERN.findall(text)
    if len(blocks) != 1:
        return None
    if not re.fullmatch(r"[1-5](?:\.\d{1,3})?", blocks[0]):
        return None
    value = float(blocks[0])
    return value if _in_scale(value) else None


def parse_output(text: str, mode: str) -> float | None:
    if mode == "direct":
        return parse_direct(text)
    if mode == "reasoning":
        return parse_reasoning(text)
    raise ValueError(f"unknown mode: {mode}")


def coverage(scores: Sequence[float | None]) -> dict[str, Any]:
    total = len(scores)
    valid = sum(score is not None for score in scores)
    return {"total": total, "valid": valid,
            "coverage": valid / total if total else 0.0}


def srcc(y: np.ndarray, p: np.ndarray) -> float:
    if len(y) < 2 or np.ptp(y) == 0 or np.ptp(p) == 0:
        return float("nan")
    return float(stats.spearmanr(y, p).correlation)


def plcc(y: np.ndarray, p: np.ndarray) -> float:
    if len(y) < 2 or np.ptp(y) == 0 or np.ptp(p) == 0:
        return float("nan")
    return float(stats.pearsonr(y, p).statistic)


METRICS: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {"srcc": srcc, "plcc": plcc}


def paired_valid(labels: Sequence[float], preds: Sequence[float | None],
                 groups: Sequence[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep only examples with a valid prediction. Coverage is reported separately."""
    keep = [i for i, p in enumerate(preds) if p is not None]
    y = np.asarray([labels[i] for i in keep], dtype=float)
    p = np.asarray([preds[i] for i in keep], dtype=float)
    g = np.asarray([groups[i] for i in keep])
    return y, p, g


def _group_index(groups: np.ndarray) -> list[np.ndarray]:
    _, inverse = np.unique(groups, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    counts = np.bincount(inverse)
    return np.split(order, np.cumsum(counts)[:-1])


def grouped_bootstrap(y: np.ndarray, p: np.ndarray, groups: np.ndarray,
                      n_boot: int = 1000, seed: int = 17) -> dict[str, dict[str, float]]:
    """Resample whole groups (image or reference) with replacement; 95% percentile CI."""
    rng = np.random.default_rng(seed)
    blocks = _group_index(groups)
    draws = {name: [] for name in METRICS}
    for _ in range(n_boot):
        chosen = rng.integers(0, len(blocks), size=len(blocks))
        idx = np.concatenate([blocks[c] for c in chosen])
        for name, fn in METRICS.items():
            draws[name].append(fn(y[idx], p[idx]))
    out = {}
    for name, fn in METRICS.items():
        values = np.asarray(draws[name], dtype=float)
        values = values[np.isfinite(values)]
        out[name] = {
            "point": fn(y, p),
            "ci95_low": float(np.percentile(values, 2.5)) if len(values) else float("nan"),
            "ci95_high": float(np.percentile(values, 97.5)) if len(values) else float("nan"),
        }
    return out


def paired_difference(labels: Sequence[float], preds_a: Sequence[float | None],
                      preds_b: Sequence[float | None], groups: Sequence[str],
                      n_boot: int = 1000, seed: int = 17) -> dict[str, Any]:
    """Compare two arms (B minus A) on the examples both produced valid scores for."""
    both = [i for i in range(len(labels)) if preds_a[i] is not None and preds_b[i] is not None]
    y = np.asarray([labels[i] for i in both], dtype=float)
    a = np.asarray([preds_a[i] for i in both], dtype=float)
    b = np.asarray([preds_b[i] for i in both], dtype=float)
    g = np.asarray([groups[i] for i in both])
    rng = np.random.default_rng(seed)
    blocks = _group_index(g)
    draws = {name: [] for name in METRICS}
    for _ in range(n_boot):
        chosen = rng.integers(0, len(blocks), size=len(blocks))
        idx = np.concatenate([blocks[c] for c in chosen])
        for name, fn in METRICS.items():
            draws[name].append(fn(y[idx], b[idx]) - fn(y[idx], a[idx]))
    out = {"n_shared_valid": len(both)}
    for name, fn in METRICS.items():
        values = np.asarray(draws[name], dtype=float)
        values = values[np.isfinite(values)]
        out[name] = {
            "diff": fn(y, b) - fn(y, a),
            "ci95_low": float(np.percentile(values, 2.5)) if len(values) else float("nan"),
            "ci95_high": float(np.percentile(values, 97.5)) if len(values) else float("nan"),
        }
    return out
