"""Sampling weights for GRPO prompts: oversample rare MOS bands and the images the SFT model gets most wrong.

    python scripts/grpo/prompt_weights.py --manifest data/manifests/train_gr.jsonl \
        --decode runs/prompt_weights/train_gr.reasoning.jsonl --out runs/prompt_weights/weights.json

weight = band(mos) * (|SFT error| + floor), normalised to mean 1. band(mos) = (1 / share of the MOS band)^alpha, so with
alpha 0.5 a band half as common is sampled ~1.4 times as often (Zoom-IQA's progressive re-sampling raises the
under-represented score intervals). The SFT error comes from one greedy decode of the prompt images with the
starting checkpoint; an unparsed answer counts as the largest error. Images missing from the decode get the
band weight alone.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

BANDS = (1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 5.01)


def band_of(mos: float) -> int:
    return next(i for i in range(len(BANDS) - 1) if BANDS[i] <= mos < BANDS[i + 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True); ap.add_argument("--decode", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--alpha", type=float, default=0.5); ap.add_argument("--floor", type=float, default=0.1)
    a = ap.parse_args()
    rows = [json.loads(line) for line in Path(a.manifest).read_text().splitlines() if line.strip()]
    mos = {r["id"]: float(r.get("label", r.get("score"))) for r in rows}
    decode = {r["id"]: r for r in map(json.loads, Path(a.decode).read_text().splitlines())}
    share = Counter(band_of(m) for m in mos.values())
    errors = {i: abs(r["pred"] - mos[i]) for i, r in decode.items() if i in mos and r.get("pred") is not None}
    worst = max(errors.values()) if errors else 1.0
    w = {}
    for i, m in mos.items():
        band = (len(mos) / share[band_of(m)]) ** a.alpha
        err = errors.get(i, worst if i in decode else None)
        w[i] = band * ((err if err is not None else 0.0) + a.floor) if i in decode else band * a.floor
    mean = sum(w.values()) / len(w)
    w = {i: v / mean for i, v in w.items()}
    Path(a.out).write_text(json.dumps(w))
    top = sorted(w.values())[-len(w) // 10:]
    print(json.dumps({"images": len(w), "decoded": len(errors), "mean_abs_error": sum(errors.values()) / max(len(errors), 1),
                      "top_decile_weight_share": sum(top) / sum(w.values()), "band_share": dict(sorted(share.items()))}), flush=True)


if __name__ == "__main__":
    main()
