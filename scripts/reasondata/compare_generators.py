"""Compare generators on the same images: verified explain records (one file per generator), optionally per distortion leaf.

For each generator: verification pass rate, type / category match and severity within one rank over every labelled
(synthetic) record and over KADID alone, advice-like share, observations per record, mean words; blind: SRCC / MAE /
bias vs MOS per dataset and blind type accuracy. Pairwise: agreement on the dominant distortion category and Jaccard
overlap of the aspect sets flagged. --by-leaf adds one row per taxonomy leaf (or legacy type name) and generator:
n, type, category, severity ok, blind type, blind SRCC where there are scores.

python -I scripts/reasondata/compare_generators.py --ids gold_ids.json --gen q8b=... --gen fable=... [--by-leaf] [--tsv out.tsv]
"""
import argparse, json, sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent))
from distortions import SEVERITY_RANK  # noqa: E402, F401


def load(path, ids):
    out = {}
    for l in open(path):
        if not l.strip(): continue
        r = json.loads(l)
        if ids is None or r["id"] in ids: out[r["id"]] = r
    return out


def leaf_key(r):
    d = (r.get("ground_truth") or {}).get("distortion") or {}
    if not d.get("type_name"): return None
    if d.get("kind") == "mixture": return "mixture"
    k = d.get("leaf") or d.get("type_name")
    return k + (" (regional)" if d.get("kind") == "regional" else "")


def rates(R):
    """type / category / severity / blind-type rates over labelled records R."""
    lv = [r["verification"]["distortion_match"]["level"] for r in R if r["verification"].get("distortion_match")]
    sev = [r["verification"]["severity_match"] for r in R if r["verification"].get("severity_match") is not None]
    bl = [r["verification"].get("blind_distortion_match") for r in R if r["verification"].get("blind_distortion_match")]
    out = {"n": len(R)}
    if lv: out.update(type=round(lv.count("type") / len(lv), 3), category=round(lv.count("category") / len(lv), 3), wrong=round(lv.count("none") / len(lv), 3))
    if sev: out.update(sev_ok=round(float(np.mean([s is True for s in sev])), 3))
    if bl: out.update(blind_type=round(bl.count("type") / len(bl), 3), blind_category=round(bl.count("category") / len(bl), 3), blind_n=len(bl))
    wp = [r["verification"]["where_precision"] for r in R if r["verification"].get("where_precision") is not None]
    wb = [r["verification"]["where_box_hit"] for r in R if r["verification"].get("where_box_hit") is not None]
    if wp: out["where_prec"] = round(float(np.mean(wp)), 3)
    if wb: out["where_box"] = round(float(np.mean(wb)), 3)
    D = [r for r in R if r["verification"].get("blind_score_1_5") is not None and (r.get("ground_truth") or {}).get("score_1_5") is not None]
    if len(D) > 7:
        gt = np.array([r["ground_truth"]["score_1_5"] for r in D]); b = np.array([float(r["verification"]["blind_score_1_5"]) for r in D])
        out.update(blind_srcc=round(float(spearmanr(b, gt).correlation), 3), blind_mae=round(float(np.abs(b - gt).mean()), 3))
    return out


def main():
    p = argparse.ArgumentParser(); p.add_argument("--ids", default=None, help="JSON list of image ids to restrict to"); p.add_argument("--gen", action="append", required=True, help="NAME=verified.jsonl")
    p.add_argument("--by-leaf", action="store_true"); p.add_argument("--tsv", default=None, help="write the per-leaf table here")
    a = p.parse_args(); ids = set(json.load(open(a.ids))) if a.ids else None
    gens = {}
    for spec in a.gen:
        name, path = spec.split("=", 1); gens[name] = load(path, ids)
    common = set.intersection(*[set(g) for g in gens.values()]); print(json.dumps({"generators": list(gens), "common_images": len(common)}))
    for name, G in gens.items():
        R = [G[i] for i in sorted(common)]; V = [r["verification"] for r in R]
        lab = [r for r in R if leaf_key(r)]; kad = [r for r in R if r["dataset"] == "kadid10k"]
        out = {"generator": name, "n": len(R), "pass": round(float(np.mean([v["pass"] for v in V])), 3), "advice_share": round(sum(v.get("advice_like", 0) for v in V) / max(1, sum(v.get("advice_items", 0) for v in V)), 3),
               "obs_per_record": round(float(np.mean([len((r.get("rationale") or {}).get("observations", [])) for r in R])), 2),
               "words_per_record": round(float(np.mean([len(json.dumps(r.get("rationale") or {}).split()) for r in R])), 1)}
        if lab: out["labelled"] = rates(lab)
        if kad:
            k = rates(kad); out.update(kadid_n=k["n"], kadid_type=k.get("type"), kadid_category=k.get("category"), kadid_sev_ok=k.get("sev_ok"), blind_kadid_type=k.get("blind_type"), blind_kadid_category=k.get("blind_category"))
        for ds in sorted({r["dataset"] for r in R}):
            D = [r for r in R if r["dataset"] == ds and r["verification"].get("blind_score_1_5") is not None and r["ground_truth"].get("score_1_5") is not None]
            if len(D) > 3:
                gt = np.array([r["ground_truth"]["score_1_5"] for r in D]); b = np.array([float(r["verification"]["blind_score_1_5"]) for r in D])
                out[f"blind_{ds}"] = {"n": len(D), "srcc": round(float(spearmanr(b, gt).correlation), 3), "mae": round(float(np.abs(b - gt).mean()), 3), "bias": round(float((b - gt).mean()), 3)}
        print(json.dumps(out))
    for x, y in combinations(gens, 2):
        cat_agree = asp_j = n = 0
        for i in common:
            rx, ry = gens[x][i].get("rationale") or {}, gens[y][i].get("rationale") or {}
            cx, cy = (rx.get("distortion_identified") or {}).get("category"), (ry.get("distortion_identified") or {}).get("category")
            cat_agree += (cx == cy); ax = {o["aspect"] for o in rx.get("observations", []) if o.get("severity") != "none"}; ay = {o["aspect"] for o in ry.get("observations", []) if o.get("severity") != "none"}
            asp_j += len(ax & ay) / max(1, len(ax | ay)); n += 1
        print(json.dumps({"pair": f"{x} vs {y}", "category_agreement": round(cat_agree / max(1, n), 3), "aspect_jaccard": round(asp_j / max(1, n), 3)}))
    if a.by_leaf:
        groups = defaultdict(lambda: defaultdict(list))
        for name, G in gens.items():
            for i in common:
                k = leaf_key(G[i])
                if k: groups[k][name].append(G[i])
        names = list(gens); cols = ["type", "category", "sev_ok", "blind_type", "blind_srcc", "where_prec", "where_box"]
        header = ["leaf", "n"] + [f"{c}:{g}" for c in cols for g in names]
        lines = ["\t".join(header)]
        for k in sorted(groups, key=lambda s: (s == "mixture", s)):
            per = {g: rates(groups[k][g]) for g in names}
            n0 = per[names[0]]["n"]
            row = [k, str(n0)] + [("" if per[g].get(c) is None else f"{per[g][c]:.2f}") for c in cols for g in names]
            lines.append("\t".join(row))
        table = "\n".join(lines); print(table)
        if a.tsv:
            Path(a.tsv).write_text(table + "\n"); print("wrote", a.tsv)


if __name__ == "__main__":
    main()
