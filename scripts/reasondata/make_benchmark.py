"""Reasoning benchmark from synthetic ground truth: multiple-choice questions a rationale must get right.

Q1 type: which degradation does the image show (4 options: the truth, one same-category distractor, two others).
Q2 severity: slight / moderate / strong / severe (from the level).
Q3 pair: of two images with the same content and distortion, which is more degraded (levels differ by >= 2).

python -I scripts/reasondata/make_benchmark.py --manifest data/manifests/kadid_test.jsonl --out dataset/bench/kadid_mcq.jsonl --seed 0
"""
from __future__ import annotations
import argparse, json, random, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from distortions import KADID, distortion_from_id  # noqa: E402


def main():
    p = argparse.ArgumentParser(); p.add_argument("--manifest", required=True); p.add_argument("--out", required=True); p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(); rng = random.Random(a.seed)
    rows = [json.loads(l) for l in open(a.manifest)]
    names = sorted({v[0] for v in KADID.values()}); by_cat = defaultdict(list)
    for tn, cat in KADID.values(): by_cat[cat].append(tn)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); n = 0
    by_content = defaultdict(list)
    with open(a.out, "w") as out:
        for r in rows:
            d = distortion_from_id(r["dataset"], r["id"])
            if not d or not d.get("type_name"): continue
            same = [t for t in by_cat[d["category"]] if t != d["type_name"]]
            others = [t for t in names if t not in by_cat[d["category"]]]
            opts = [d["type_name"]] + rng.sample(same, min(1, len(same))) + rng.sample(others, 3 - min(1, len(same)))
            rng.shuffle(opts)
            out.write(json.dumps({"qid": f"{r['id']}#type", "id": r["id"], "image": r["image"], "question": "Which degradation does this image show?", "options": opts, "answer": opts.index(d["type_name"])}) + "\n"); n += 1
            if d.get("severity"):
                sev = ["slight", "moderate", "strong", "severe"]
                out.write(json.dumps({"qid": f"{r['id']}#severity", "id": r["id"], "image": r["image"], "question": f"How severe is the {d['type_name']} in this image?", "options": sev, "answer": sev.index(d["severity"])}) + "\n"); n += 1
            by_content[(r.get("content_id"), d["type_name"])].append((d["level"], r))
        for (cid, tn), items in by_content.items():
            items.sort(key=lambda x: x[0])
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    if items[j][0] - items[i][0] < 2: continue
                    first = rng.random() < 0.5; A, B = (items[i][1], items[j][1]) if first else (items[j][1], items[i][1])
                    out.write(json.dumps({"qid": f"{A['id']}|{B['id']}#pair", "ids": [A["id"], B["id"]], "images": [A["image"], B["image"]], "question": f"Both images show {tn}. Which is more degraded?", "options": ["first", "second"], "answer": 1 if first else 0}) + "\n"); n += 1
    print(json.dumps({"out": a.out, "questions": n}))


if __name__ == "__main__":
    main()
