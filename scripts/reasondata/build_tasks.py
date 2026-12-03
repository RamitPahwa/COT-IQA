"""Build generator-agnostic rationale tasks from a manifest: one JSON line per image with the facts the generator
may see (score on 1-5 where a human rating exists, distortion label where the file name or the manifest carries one,
optional saliency hints) and the prompt.

No API is called here. A generator script reads tasks, writes records in the schema, and verify_rationale.py checks them.

python -I scripts/reasondata/build_tasks.py --manifest data/manifests/kadid_test.jsonl --out dataset/tasks/kadid.jsonl \
    [--saliency-maps runs/saliency/s1_sal3_s17_maps_koniq_test.npz --top-cells 6] [--limit 100] [--no-distortion-facts]
    [--prompt-id explain_v3] [--severity-scale v3] [--score-range -1 0] [--vocab]
Synthesized sets (scripts/reasondata/synth/make_set.py manifests, rows with "leaf"):
python -I scripts/reasondata/build_tasks.py --manifest data/synth_v1/manifest.jsonl --dataset-name synth_v1 \
    --data-prefix synth_v1/ --out dataset/tasks/synth_v1.jsonl --prompt-id explain_v3 --vocab
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from distortions import distortion_from_id, synth_distortion  # noqa: E402
from render import to_1_5  # noqa: E402


def saliency_hints(z, idx, grid=(24, 32), top=6):
    """Top native-scale cells of a saliency map as (row, col) in a 24 x 32 grid, with their mass."""
    w = z["weights"][idx].astype(np.float32); s = z["scale_ids"][idx]; m = w[s == 2][: grid[0] * grid[1]]
    if m.size == 0: return []
    order = np.argsort(m)[::-1][:top]
    return [{"scale": "native", "grid": list(grid), "cells": [[int(i // grid[1]), int(i % grid[1])] for i in order], "mass": round(float(m[order].sum() / (m.sum() + 1e-9)), 3)}]


def vocabulary_text():
    from taxonomy import LEAVES  # noqa: E402
    return ", ".join(l.name for l in LEAVES if l.id != "intentional_effect")


def distortion_fact(dist: dict) -> str:
    """One sentence of ground truth for the generator, covering single, regional, mixture and pristine cases."""
    name = dist.get("leaf_name") or dist.get("type_name")
    fam = dist.get("family") or dist.get("category")
    if dist.get("kind") == "pristine" or dist.get("leaf") == "none":
        return "The image is an undistorted original."
    if dist.get("kind") == "mixture" and dist.get("chain"):
        from distortions import LEAF_BY_ID, level_severity  # noqa: E402
        parts = []
        for c in dist["chain"]:
            nm = LEAF_BY_ID[c["leaf"]].name if c["leaf"] in LEAF_BY_ID else c["leaf"]
            parts.append(f"{nm} (level {c['level']} of 5, {level_severity(c['level'])})" if c.get("level") else nm)
        return "The image was degraded synthetically in this order: " + ", then ".join(parts) + "."
    direction = {"increase": " (increased)", "decrease": " (decreased)"}.get(dist.get("direction") or "", "")
    s = f"The image was degraded synthetically with: {name}{direction} (category {fam})"
    if dist.get("level"):
        s += f", level {dist['level']} of {dist['level_scale'][1]} ({dist['severity']})"
    s += "."
    if dist.get("kind") == "regional" and dist.get("region"):
        r = dist["region"]
        if all(k in r for k in ("w", "h")) and r.get("image_w") and r.get("image_h"):
            frac = round(100 * r["w"] * r["h"] / (r["image_w"] * r["image_h"]))
            s += f" The degradation is confined to one rectangular region covering about {frac}% of the image; the rest is untouched."
        else:
            s += " The degradation is confined to one rectangular region of the image; the rest is untouched."
    return s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True); p.add_argument("--out", required=True); p.add_argument("--limit", type=int, default=0)
    p.add_argument("--saliency-maps", default=None); p.add_argument("--top-cells", type=int, default=6)
    p.add_argument("--no-distortion-facts", action="store_true", help="hide the distortion label from the generator (blind variant)")
    p.add_argument("--prompt-id", default="explain_v3", help="dataset/prompts/<id>.txt")
    p.add_argument("--severity-scale", choices=["v2", "v3"], default="v3", help="severity words for levels 1-5 (v2 = records before 2026-10-25)")
    p.add_argument("--score-range", nargs=2, type=float, default=None, help="native score range for the whole manifest (overrides min-max)")
    p.add_argument("--vocab", action="store_true", help="fill {vocabulary} in the prompt with the taxonomy leaf names")
    p.add_argument("--dataset-name", default=None, help="dataset name for rows that lack one (synthesized sets)")
    p.add_argument("--data-prefix", default="", help="prefix for image paths that are relative to the set folder, e.g. synth_v1/")
    a = p.parse_args()
    PROMPT = open(ROOT / f"dataset/prompts/{a.prompt_id}.txt").read()
    if "{vocabulary}" in PROMPT:
        PROMPT = PROMPT.replace("{vocabulary}", vocabulary_text() if a.vocab else "motion blur, JPEG blocking, colour cast, over-sharpening")
    z = np.load(a.saliency_maps, allow_pickle=True) if a.saliency_maps else None
    zidx = {str(i): k for k, i in enumerate(z["ids"])} if z is not None else {}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    rows_all = [json.loads(l) for l in open(a.manifest) if l.strip()]
    labels = [float(r["label"]) for r in rows_all if r.get("score") is None and r.get("label") is not None]
    label_range = list(a.score_range) if a.score_range else ([min(labels), max(labels)] if labels else None)
    n = 0
    with open(a.out, "w") as out:
        for row in rows_all:
            ds = row.get("dataset") or a.dataset_name or "unknown"
            rid = row["id"] if "/" in str(row["id"]) else f"{ds}/{row['id']}"
            image = row["image"] if not a.data_prefix else a.data_prefix + row["image"]
            score = row.get("score", row.get("label")); rng = row.get("raw_score_range") or ([1, 5] if row.get("score") is not None else label_range)
            hib = row.get("higher_is_better", True)
            s15 = to_1_5(score, rng, hib) if (score is not None and rng is not None) else None
            dist = synth_distortion(row, a.severity_scale) if row.get("leaf") else distortion_from_id(ds, rid, a.severity_scale)
            if dist and dist.get("region") and isinstance(dist["region"], dict) and row.get("width") and row.get("height"):
                dist["region"].setdefault("image_w", row["width"]); dist["region"].setdefault("image_h", row["height"])
            approx = row.get("score") is None and score is not None
            if s15 is not None:
                facts = [f"Human quality rating: {s15:.2f} on a 1 (bad) to 5 (excellent) scale" + (" (mapped from the set's own scale, approximate)." if approx else ".")]
            elif score is not None:
                facts = [f"Human quality rating: {score} ({row.get('label_source', 'native scale')})."]
            else:
                facts = ["No human quality rating is available for this image; estimate the score yourself from what you see."]
            if dist and dist.get("type_name") and not a.no_distortion_facts:
                facts.append(distortion_fact(dist))
            hints = {}
            if z is not None and rid in zidx:
                hints["saliency_regions"] = saliency_hints(z, zidx[rid], top=a.top_cells)
                facts.append("A quality model attends most to these cells of a 24 x 32 grid over the image (row, column, from the top left): " + ", ".join(f"({r},{c})" for r, c in hints["saliency_regions"][0]["cells"]) + ". Use them only as a hint of where to look; describe regions by content.")
            cond = ["image"] + (["score"] if score is not None else []) + (["distortion_label"] if dist and dist.get("type_name") and not a.no_distortion_facts else []) + (["saliency_hints"] if hints else [])
            score_type = "none" if score is None else ("elo" if str(row.get("label_source", "")).lower().startswith("pipal") else "mos")
            task = {"id": rid, "dataset": ds, "image": image, "split": row.get("split"),
                    "ground_truth": {"score": score, "score_range": rng, "higher_is_better": hib, "score_type": score_type, "score_1_5": s15,
                                     "distortion": dist, "reference_available": bool(dist), "generation_prompt": row.get("prompt")},
                    "hints": hints, "prompt_id": a.prompt_id, "severity_scale": a.severity_scale, "conditioned_on": cond,
                    "prompt": PROMPT.replace("{facts}", "\n".join("- " + f for f in facts))}
            out.write(json.dumps(task, ensure_ascii=False) + "\n"); n += 1
            if a.limit and n >= a.limit: break
    print(json.dumps({"out": a.out, "tasks": n, "severity_scale": a.severity_scale, "prompt_id": a.prompt_id}))


if __name__ == "__main__":
    main()
