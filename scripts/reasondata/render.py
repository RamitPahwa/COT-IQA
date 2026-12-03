"""Render a structured rationale (dataset/schema/rationale_record.schema.json) into the three-section text the
models are trained on (REASONING_PROMPT in src/cotiqa/vlm.py), plus the <answer> tag; and map a set's score to 1-5."""
from __future__ import annotations

SEV_WORD = {"none": "no", "slight": "slight", "moderate": "moderate", "strong": "strong", "severe": "severe", "extreme": "extreme"}


def render_rationale(r: dict) -> str:
    obs = []
    for o in r["observations"]:
        where = o["location"]["description"].rstrip(".")
        sev = SEV_WORD[o["severity"]]
        obs.append(f"{o['aspect'].replace('_', ' ')}: {sev} ({where}); {o['evidence'].rstrip('.')}.")
    summary = r["global_impression"].strip() + " " + " ".join(obs)
    d = r.get("distortion_identified")
    if d and d.get("type_name"):
        summary += f" The dominant degradation is {d['type_name']}."
    pos = " ".join(s.strip() for s in r["directions_for_improvement"])
    neg = " ".join(s.strip() for s in r["issues_to_avoid"])
    return (f"Image Quality Summary:\n{summary}\n\nDirections for Improvement (positive-only, grounded):\n{pos}\n\n"
            f"Issues to Avoid (negative-only, grounded):\n{neg}")


def to_1_5(score: float, score_range, higher_is_better: bool) -> float:
    """Linear map of a set's native scale onto 1-5 with 5 best. Exact for ACR sets, approximate for DMOS / Elo."""
    lo, hi = float(score_range[0]), float(score_range[1])
    x = (float(score) - lo) / (hi - lo) if hi > lo else 0.5
    if not higher_is_better: x = 1.0 - x
    return round(1.0 + 4.0 * min(max(x, 0.0), 1.0), 3)
