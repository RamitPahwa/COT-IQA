"""SRCC / PLCC of a decode file (decode_adapter.py output), optionally paired against a reference decode.

    python scripts/score.py runs/a/koniq_test.reasoning.jsonl --reference runs/b/koniq_test.reasoning.jsonl

Parse failures count against coverage and are never filled in. The paired difference uses the examples both
files parsed, with a bootstrap over content ids.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cotiqa.evaluation import paired_difference, parse_output, plcc, srcc  # noqa: E402


def load(path):
    rows = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            pred = r.get("pred")
            if pred is None and r.get("raw_output") is not None:
                pred = parse_output(r["raw_output"], r.get("mode", "reasoning"))
            rows[r["id"]] = (float(r["label"]), pred, r.get("content_id", r["id"]))
    return rows


def metrics(rows):
    valid = [(y, p) for y, p, _ in rows.values() if p is not None]
    y, p = np.array([v[0] for v in valid]), np.array([v[1] for v in valid])
    return {"n": len(rows), "valid": len(valid), "srcc": srcc(y, p), "plcc": plcc(y, p)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("decode")
    ap.add_argument("--reference")
    ap.add_argument("--out")
    a = ap.parse_args()
    run = load(a.decode)
    report = {"run": metrics(run)}
    if a.reference:
        ref = load(a.reference)
        ids = sorted(set(run) & set(ref))
        report["reference"] = metrics({i: ref[i] for i in ids})
        # run minus reference
        report["paired"] = paired_difference([run[i][0] for i in ids], [ref[i][1] for i in ids],
                                             [run[i][1] for i in ids], [run[i][2] for i in ids])
    text = json.dumps(report, indent=2, default=float)
    print(text)
    if a.out:
        Path(a.out).write_text(text)


if __name__ == "__main__":
    main()
