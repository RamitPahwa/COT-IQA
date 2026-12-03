"""Verify generated rationale records against the schema and the ground truth.

Layers: (1) schema; (2) distortion agreement with the file-name ground truth on synthetic sets (type / category /
none, through the synonym tables); (3) severity within one rank of the ground-truth level; (4) the rationale's
score within --tol of the known score on the 1-5 scale; (5) if a blind score is present, its error too.
Writes the records back with a filled `verification` block and prints a summary.

python -I scripts/reasondata/verify_rationale.py --in records.jsonl --out verified.jsonl [--tol 0.5]
"""
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from distortions import SEVERITY_RANK, match_distortion  # noqa: E402

try:
    import jsonschema
except Exception:  # optional
    jsonschema = None
SCHEMA = json.load(open(Path(__file__).resolve().parents[2] / "dataset/schema/rationale_record.schema.json"))
REQUIRED_RAT = ["global_impression", "observations", "directions_for_improvement", "issues_to_avoid", "score"]


def schema_ok(rec):
    if jsonschema is not None:
        try:
            jsonschema.validate(rec, SCHEMA); return True, None
        except jsonschema.ValidationError as e:
            return False, e.message
    r = rec.get("rationale") or {}
    missing = [k for k in REQUIRED_RAT if k not in r]
    if missing: return False, f"missing {missing}"
    if not isinstance(r["observations"], list) or not r["observations"]: return False, "no observations"
    if not (1 <= float(r["score"]) <= 5): return False, "score out of range"
    return True, None


def where_scores(rec, r, vis):
    """Where-to-look checks from the observations' grid_cells: precision against the top visibility cells and the
    visibility mass they cover relative to uniform (needs --visibility), and for region-confined synthesized cases the
    share of named cells that touch the ground-truth box."""
    out = {"where_cells": None, "where_precision": None, "where_mass_ratio": None, "where_box_hit": None}
    cells = []
    for o in r.get("observations", []) or []:
        loc = (o or {}).get("location") if isinstance(o, dict) else None
        for c in (loc or {}).get("grid_cells") or []:
            if isinstance(c, (list, tuple)) and len(c) == 2:
                try: cells.append((int(c[0]), int(c[1])))
                except Exception: pass
    cells = sorted(set(cells))
    if not cells: return out
    out["where_cells"] = len(cells)
    vm = (vis or {}).get(rec["id"])
    rows, cols = (vm["grid"] if vm else (6, 8))
    valid = [c for c in cells if 0 <= c[0] < rows and 0 <= c[1] < cols]
    if vm and valid:
        top = {tuple(c) for c in vm["top_cells"]}; w = vm["weights"]
        out["where_precision"] = round(sum(c in top for c in valid) / len(valid), 3)
        out["where_mass_ratio"] = round(sum(w[c[0] * cols + c[1]] for c in valid) / (len(valid) / (rows * cols)), 3)
    d = rec["ground_truth"].get("distortion") or {}
    reg = d.get("region")
    if d.get("kind") == "regional" and reg and valid:
        W, H = reg.get("image_w") or 512, reg.get("image_h") or 384   # synthesized sets come from 512 x 384 KADIS references
        cw, ch = W / cols, H / rows
        x0, y0, x1, y1 = reg["x"], reg["y"], reg["x"] + reg["w"], reg["y"] + reg["h"]
        box_cells = {(rr, cc) for rr in range(rows) for cc in range(cols) if cc * cw < x1 and (cc + 1) * cw > x0 and rr * ch < y1 and (rr + 1) * ch > y0}
        out["where_box_hit"] = round(sum(c in box_cells for c in valid) / len(valid), 3)
    return out


def verify(rec, tol, vis=None):
    v = {}
    ok, why = schema_ok(rec); v["schema_ok"] = ok
    if not ok: v["schema_error"] = why
    gt, r = rec["ground_truth"], rec.get("rationale") or {}
    exp = gt.get("distortion")
    text = " ".join([r.get("global_impression", "")] + [o.get("evidence", "") + " " + o["location"].get("description", "") for o in r.get("observations", []) if isinstance(o, dict)]
                    + r.get("issues_to_avoid", []))
    lvl = match_distortion(exp, r.get("distortion_identified"), text)
    v["distortion_match"] = None if lvl is None else {"expected": exp["type_name"], "found": (r.get("distortion_identified") or {}).get("type_name"), "match": lvl != "none", "level": lvl}
    if exp and exp.get("severity") and r.get("observations"):
        worst = max(SEVERITY_RANK.get(o.get("severity", "none"), 0) for o in r["observations"] if isinstance(o, dict))
        v["severity_match"] = abs(worst - SEVERITY_RANK[exp["severity"]]) <= 1
    else:
        v["severity_match"] = None
    s15 = gt.get("score_1_5")
    v["score_abs_err"] = None if s15 is None or "score" not in r else round(abs(float(r["score"]) - float(s15)), 3)
    b = (rec.get("verification") or {}).get("blind_score_1_5")
    v["blind_score_1_5"] = b
    v["blind_score_abs_err"] = None if b is None or s15 is None else round(abs(float(b) - float(s15)), 3)
    bd = (rec.get("verification") or {}).get("blind_distortion"); v["blind_distortion"] = bd
    v["blind_distortion_match"] = None if bd is None else match_distortion(exp, None, bd)   # type / category / none, None without truth
    v["human"] = (rec.get("verification") or {}).get("human")
    advice = re.compile(r"^\s*(use|apply|increase|reduce|adjust|ensure|avoid|do not|don't|consider|try|shoot|set|lower|raise|choose|keep|make sure)\b", re.I)
    items = list(r.get("directions_for_improvement", [])) + list(r.get("issues_to_avoid", []))
    v["advice_like"] = sum(bool(advice.match(x)) for x in items if isinstance(x, str)); v["advice_items"] = len(items)
    v.update(where_scores(rec, r, vis))
    v["pass"] = bool(ok and (v["distortion_match"] is None or v["distortion_match"]["match"]) and (v["severity_match"] in (None, True))
                     and (v["score_abs_err"] is None or v["score_abs_err"] <= tol))
    return v


def main():
    p = argparse.ArgumentParser(); p.add_argument("--in", dest="inp", required=True); p.add_argument("--out", required=True); p.add_argument("--tol", type=float, default=0.5)
    p.add_argument("--visibility", default=None, help="visibility_maps.py output; enables where_precision / where_mass_ratio from grid_cells")
    a = p.parse_args()
    vis = None
    if a.visibility:
        vis = {}
        for l in open(a.visibility):
            if l.strip():
                m = json.loads(l); vis[m["id"]] = m
    wprec, wbox = [], []
    n = agg = 0; counts = {"schema_ok": 0, "pass": 0, "dist_type": 0, "dist_category": 0, "dist_none": 0, "dist_na": 0, "sev_ok": 0, "sev_bad": 0, "advice_like": 0, "advice_items": 0, "blind_dist_type": 0, "blind_dist_category": 0, "blind_dist_none": 0}; errs = []; berrs = []
    with open(a.out, "w") as out:
        for line in open(a.inp):
            if not line.strip(): continue
            rec = json.loads(line); v = verify(rec, a.tol, vis); rec["verification"] = v; out.write(json.dumps(rec, ensure_ascii=False) + "\n"); n += 1
            if v.get("where_precision") is not None: wprec.append(v["where_precision"])
            if v.get("where_box_hit") is not None: wbox.append(v["where_box_hit"])
            counts["schema_ok"] += v["schema_ok"]; counts["pass"] += v["pass"]
            dm = v["distortion_match"]
            counts["dist_na" if dm is None else {"type": "dist_type", "category": "dist_category", "none": "dist_none"}[dm["level"]]] += 1
            if v["severity_match"] is True: counts["sev_ok"] += 1
            elif v["severity_match"] is False: counts["sev_bad"] += 1
            if v["score_abs_err"] is not None: errs.append(v["score_abs_err"])
            counts["advice_like"] += v["advice_like"]; counts["advice_items"] += v["advice_items"]
            if v["blind_distortion_match"] in ("type", "category", "none"): counts["blind_dist_" + v["blind_distortion_match"]] += 1
            if v["blind_score_abs_err"] is not None: berrs.append(v["blind_score_abs_err"])
    summary = {"n": n, **counts, "score_mae": round(sum(errs) / len(errs), 3) if errs else None, "blind_score_mae": round(sum(berrs) / len(berrs), 3) if berrs else None, "tol": a.tol,
               "where_n": len(wprec), "where_precision": round(sum(wprec) / len(wprec), 3) if wprec else None, "where_box_n": len(wbox), "where_box_hit": round(sum(wbox) / len(wbox), 3) if wbox else None}
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
