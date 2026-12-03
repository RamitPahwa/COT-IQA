"""Exact GRPO rewards for synthetic images whose distortion is known (G5).

The Fable v4 verified records carry each synthetic image's ground truth: distortion leaf and family, level 1-5,
severity word, and for regional distortions the pixel box. That becomes the grader set of `cotiqa.grpo_reward`
(no learned grader), and a chain is rewarded for naming the true family (type F1), placing it (region IoU of its
cited coarse box against the true box; a global distortion is the whole frame) and grading it (severity within one
rank). Pristine images have an empty grader: citing nothing is a perfect type score. The score itself is rewarded
by `level_concordance`: across the synthetic images of a step, a higher level should get a lower score.
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from cotiqa.grpo_reward import FAM_IX, LEAF_IX, SEV_IX, reward
import taxonomy as T  # scripts/reasondata, put on sys.path by cotiqa.grpo_reward

EXACT_WEIGHTS = {"type": 0.3, "region": 0.2, "severity": 0.1}


def _object(leaf: str, severity: str, box):
    fam = T.family_of(leaf) if leaf in LEAF_IX else None
    if fam not in FAM_IX:
        return None
    return {"family": FAM_IX[fam], "leaf": LEAF_IX[leaf], "severity": SEV_IX.get(severity, -1), "box": box}


def grader_from_ground_truth(gt: dict, image_path: Path):
    """Grader objects of one synthetic image; [] for a pristine image, None when it cannot be graded."""
    d = gt.get("distortion") or {}
    kind = d.get("kind")
    if kind == "pristine":
        return []
    if kind == "mixture":
        objs = [_object(c["leaf"], T.PROPOSED_SEVERITY[min(int(c.get("level") or 0), 5)], [0.5, 0.5, 1.0, 1.0]) for c in d.get("chain", [])]
        objs = [o for o in objs if o is not None]
        return objs or None
    box = [0.5, 0.5, 1.0, 1.0]
    if kind == "regional" and d.get("region"):
        with Image.open(image_path) as im:
            w, h = im.size
        r = d["region"]
        box = [(r["x"] + r["w"] / 2) / w, (r["y"] + r["h"] / 2) / h, r["w"] / w, r["h"] / h]
    o = _object(d.get("leaf", ""), d.get("severity", ""), box)
    return [o] if o is not None else None


def load_synthetic(records: str, data_root: str, token_index, holdout: set):
    """[{id, image, level, grader}] for verified synthetic records with a token cache entry, minus the holdout."""
    rows = []
    for line in Path(records).read_text().splitlines():
        r = json.loads(line)
        if r.get("dataset") not in ("synth_v1", "synth_where_v1") or not (r.get("verification") or {}).get("pass"):
            continue
        if r["id"] in holdout or r["id"] not in token_index:
            continue
        grader = grader_from_ground_truth(r["ground_truth"], Path(data_root) / r["image"])
        if grader is None:
            continue
        level = (r["ground_truth"].get("distortion") or {}).get("level")
        rows.append({"id": r["id"], "image": r["image"], "level": level, "grader": grader})
    return rows


def exact_reward(text: str, grader: list):
    """(total, parts) of the type / region / severity terms, 0 when the answer does not parse."""
    return reward(text, 0.0, grader, weights=EXACT_WEIGHTS)


def level_concordance(pred: float, level, others, min_gap: int = 1):
    """Share of other synthetic images (level_b, mean answer_b) this answer orders as the levels do (higher level,
    lower score); ties count half; 0.5 when there is nothing to compare."""
    if level is None:
        return 0.5
    pairs = [(lv, p) for lv, p in others if lv is not None and abs(lv - level) >= min_gap]
    if not pairs:
        return 0.5
    return sum(0.5 if pred == p else float((pred - p) * (lv - level) > 0) for lv, p in pairs) / len(pairs)
