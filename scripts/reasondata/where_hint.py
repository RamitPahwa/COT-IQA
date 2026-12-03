"""Inference-time where-hints from the model's own saliency-register map, and a location scorer shared by all hint conditions.

build   turn a maps npz (dump_register_maps.py) into a position fact per task and write a hint task file:
        the native-scale map is pooled onto the 6 x 8 grid (as maps_vs_text.py), its top-k cells give a coarse position
        (vertical third x horizontal third of the cells' centroid) and the cell list; the fact is appended to the task's
        known facts. --hint-style words | cells | both; --oracle uses the ground-truth box instead (upper bound).
score   location accuracy of records against the regional ground truth: (a) coarse words in the location descriptions
        of the region/object observations (vertical third and horizontal third of the box centre; both axes right),
        (b) grid-cell metrics when cells are present (box hit, precision against the visibility top 8).

python -I scripts/reasondata/where_hint.py build --tasks dataset/tasks/gold2_where_v4.jsonl --maps 'runs/where_s17/maps/where_e1_maps_gold2_where_v4*.npz' --manifest data/manifests/gold2_where_v4.jsonl --kind regional --out dataset/tasks/gold2_regional_maphint_v4.jsonl
python -I scripts/reasondata/where_hint.py score --records A=rec1.jsonl --records B=rec2.jsonl --manifest data/manifests/gold2_where_v4.jsonl [--visibility dataset/where/visibility_gold2_synth.jsonl]
"""
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from maps_vs_text import load_maps, topk_cells, box_cells, text_cells, ROWS, COLS, N_CELLS  # noqa: E402

VERT = ["top", "middle", "bottom"]; HORZ = ["left", "centre", "right"]
VERT_WORDS = {"top": r"\b(top|upper|above|high(er)? up)\b", "middle": r"\b(middle|mid|centre|center|central|midway)\b", "bottom": r"\b(bottom|lower|low(er)? down|beneath|foot)\b"}
HORZ_WORDS = {"left": r"\b(left)\b", "centre": r"\b(centre|center|central|middle)\b", "right": r"\b(right)\b"}


def third(v, n):
    """0, 1, 2 for the lower, middle, upper third of [0, n)."""
    return min(2, int(3 * v / n))


def position_of_box(region, size):
    W, H = size; cx, cy = region["x"] + region["w"] / 2, region["y"] + region["h"] / 2
    return VERT[third(cy, H)], HORZ[third(cx, W)]


def position_of_cells(cells):
    r = np.mean([c[0] + 0.5 for c in cells]); c = np.mean([c[1] + 0.5 for c in cells])
    return VERT[third(r, ROWS)], HORZ[third(c, COLS)]


def words(v, h):
    if v == "middle" and h == "centre": return "centre"
    return f"{v} {h}".replace("middle centre", "centre")


def fact_from_map(pooled, k, style, source_words):
    cells = topk_cells(pooled, k); v, h = position_of_cells(cells)
    mass = float(sum(pooled[c[0] * COLS + c[1]] for c in cells))
    parts = []
    if style in ("words", "both"):
        parts.append(f"{source_words} points to the {words(v, h)} part of the image as the place where the degradation is most visible")
    if style in ("cells", "both"):
        cl = ", ".join(f"({r},{c})" for r, c in cells)
        parts.append(("its strongest cells on a 6-row by 8-column grid (row, column, row 0 at the top, column 0 at the left) are " if parts else f"{source_words} attends most to these cells of a 6-row by 8-column grid over the image (row, column, row 0 at the top, column 0 at the left): ") + cl)
    return "- " + "; ".join(parts) + ". Use this only as a hint of where to look; describe the region by its content.", {"cells": cells, "position": [v, h], "mass_top": round(mass, 4)}


def fact_from_box(region, size):
    v, h = position_of_box(region, size)
    return f"- The degraded region sits in the {words(v, h)} part of the image and covers about {round(100 * region['w'] * region['h'] / (size[0] * size[1]))}% of the area; the rest of the image is untouched.", {"position": [v, h]}


def cmd_build(a):
    rows = {r["id"]: r for r in (json.loads(l) for l in open(a.manifest) if l.strip())}
    maps = None if a.oracle else load_maps(a.maps, rows)
    n = 0
    with open(a.out, "w") as out:
        for l in open(a.tasks):
            if not l.strip(): continue
            t = json.loads(l); d = t["ground_truth"].get("distortion") or {}
            if a.kind and d.get("kind") != a.kind: continue
            r = rows.get(t["id"])
            if a.oracle:
                if not (r and r.get("region")): continue
                fact, hint = fact_from_box(r["region"], r["size"]); hint["source"] = "oracle_box"
            else:
                m = maps.get(t["id"])
                if m is None: continue
                fact, hint = fact_from_map(m["pooled"], a.top_k, a.hint_style, a.source_words); hint["source"] = a.maps
            marker = "\n\nWrite a JSON object"
            assert marker in t["prompt"], t["id"]
            t["prompt"] = t["prompt"].replace(marker, "\n" + fact + marker, 1)
            t["hints"] = {**(t.get("hints") or {}), "where_hint": hint}
            t["prompt_id"] = f"{t.get('prompt_id', 'explain')}_{'oraclehint' if a.oracle else 'maphint_' + a.hint_style}"
            t["conditioned_on"] = list(t.get("conditioned_on", [])) + ["where_hint"]
            out.write(json.dumps(t, ensure_ascii=False) + "\n"); n += 1
    print(json.dumps({"out": a.out, "tasks": n}))


def coarse_words_right(rec, region, size):
    """Do the region/object observations name the box's vertical and horizontal third? (any region observation counts)."""
    v, h = position_of_box(region, size)
    descs = [(o.get("location") or {}).get("description", "") for o in (rec.get("rationale") or {}).get("observations", []) if isinstance(o, dict) and (o.get("location") or {}).get("kind") in ("region", "object")]
    descs += [rec.get("rationale", {}).get("global_impression", "")] if a_glob else []
    text = " ".join(descs).lower()
    vr = bool(re.search(VERT_WORDS[v], text)); hr = bool(re.search(HORZ_WORDS[h], text))
    return vr, hr


a_glob = False


def cmd_score(a):
    rows = {r["id"]: r for r in (json.loads(l) for l in open(a.manifest) if l.strip())}
    vis = {}
    if a.visibility:
        for l in open(a.visibility):
            if l.strip():
                m = json.loads(l); vis[m["id"]] = {"top": {tuple(c) for c in m["top_cells"]}, "w": m["weights"]}
    table = []
    for spec in a.records:
        name, path = spec.split("=", 1)
        recs = [json.loads(l) for l in open(path) if l.strip()]
        recs = [r for r in recs if (rows.get(r["id"]) or {}).get("region")]
        if a.ids:
            keep = set(json.load(open(a.ids))); recs = [r for r in recs if r["id"] in keep]
        n = len(recs); both = vert = horz = 0; hits = []; precs = []; n_cells = 0; type_ok = 0; sev_ok = 0
        for r in recs:
            m = rows[r["id"]]; vr, hr = coarse_words_right(r, m["region"], m["size"])
            vert += vr; horz += hr; both += vr and hr
            cells = text_cells(r)
            if cells:
                n_cells += 1; box = box_cells(m["region"], m["size"]); hits.append(sum(c in box for c in cells) / len(cells))
                vm = vis.get(r["id"])
                if vm: precs.append(sum(c in vm["top"] for c in cells) / len(cells))
            v = r.get("verification") or {}
            dm = v.get("distortion_match") or {}
            type_ok += dm.get("level") == "type"; sev_ok += v.get("severity_match") is True
        table.append({"condition": name, "n": n, "both_axes": both, "vertical": vert, "horizontal": horz, "with_cells": n_cells,
                      "box_hit": round(float(np.mean(hits)), 3) if hits else None, "cell_precision": round(float(np.mean(precs)), 3) if precs else None,
                      "type_match": type_ok, "severity_ok": sev_ok})
    print("condition\tn\tboth_axes\tvertical\thorizontal\twith_cells\tbox_hit\tcell_precision\ttype_match\tseverity_ok")
    for t in table:
        print("\t".join(str(t[k]) if t[k] is not None else "" for k in ["condition", "n", "both_axes", "vertical", "horizontal", "with_cells", "box_hit", "cell_precision", "type_match", "severity_ok"]))
    if a.out:
        Path(a.out).write_text(json.dumps(table, indent=1) + "\n")


def main():
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--tasks", required=True); b.add_argument("--maps", default=None, help="glob of dump_register_maps npz files"); b.add_argument("--manifest", required=True, help="rows with region and size")
    b.add_argument("--kind", default="regional", help="only tasks of this distortion kind ('' = all)"); b.add_argument("--out", required=True); b.add_argument("--top-k", type=int, default=4)
    b.add_argument("--hint-style", choices=["words", "cells", "both"], default="words"); b.add_argument("--oracle", action="store_true", help="hint from the ground-truth box instead of a map")
    b.add_argument("--source-words", default="A saliency model trained to locate degradations", help="how the fact names the hint's source")
    s = sub.add_parser("score"); s.add_argument("--records", action="append", required=True, help="NAME=records.jsonl"); s.add_argument("--manifest", required=True); s.add_argument("--visibility", default=None); s.add_argument("--ids", default=None, help="JSON list of ids to restrict to"); s.add_argument("--out", default=None)
    a = p.parse_args()
    if a.cmd == "build":
        if not a.oracle and not a.maps: p.error("build needs --maps or --oracle")
        cmd_build(a)
    else:
        cmd_score(a)


if __name__ == "__main__":
    main()
