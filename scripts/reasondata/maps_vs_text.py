"""Saliency-register maps versus VLM text grid cells on the same images, with the text where-metrics.

For every image the adapter's native-scale register map (dump_register_maps.py npz) is pooled onto the 6 x 8 visibility
grid (train_arm.token_cells) and its top-k cells are scored exactly like the text's observations[].location.grid_cells in
verify_rationale.where_scores():
    precision   share of the k cells inside the visibility top 8 (`top_cells`)
    mass_ratio  visibility mass under the k cells / (k / 48)              (uniform = 1)
    box_hit     share of the k cells touching the ground-truth box, regional images only (cell / box overlap test)
k is 4, 8, and the number of valid cells each generator named for that image (text rows and k=text rows therefore cover
only the images where the generator named at least one in-range cell). Also: the visibility oracle (the target's own
top-k cells) and the uniform-chance expectation (precision 8/48, mass_ratio sum(w), box_hit |box cells|/48).
Means with n are grouped by kind: single (synth_v1 single-distortion + real-dataset rows, also split as single:synth
and single:real), regional, pristine, all. Spearman correlations between the maps' native mass inside the GT box
(patch-centre test, as summarize_where_maps.py box) and the text box_hit are printed for regional images.

python -I scripts/reasondata/maps_vs_text.py --tasks dataset/tasks/gold2_where_v4.jsonl \
    --manifest data/manifests/gold2_where_v4.jsonl --visibility dataset/where/visibility_gold2_synth.jsonl \
    --records fable=dataset/records/gold2_where_v4.fable.verified.jsonl --records q8b=dataset/records/gold2_where_v4.q8b.verified.jsonl \
    --maps base="runs/where_s17/maps/base_maps_gold2_where_v4*.npz" --maps where_e1="runs/where_s17/maps/where_e1_maps_gold2_where_v4*.npz" \
    --out-tsv dataset/results/gold2_where_v4_maps_vs_text.tsv --out-md dataset/results/gold2_where_v4_maps_vs_text.md
"""
from __future__ import annotations
import argparse, glob, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from train_arm import token_cells, WHERE_GRID  # noqa: E402

ROWS, COLS = WHERE_GRID
N_CELLS = ROWS * COLS
NATIVE = 2
KS = (4, 8)


def read_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def text_cells(rec):
    """Valid (in-range, de-duplicated) grid cells named by the rationale's observations: as where_scores()."""
    cells = []
    for o in (rec.get("rationale") or {}).get("observations", []) or []:
        loc = (o or {}).get("location") if isinstance(o, dict) else None
        for c in (loc or {}).get("grid_cells") or []:
            if isinstance(c, (list, tuple)) and len(c) == 2:
                try: cells.append((int(c[0]), int(c[1])))
                except Exception: pass
    cells = sorted(set(cells))
    return [c for c in cells if 0 <= c[0] < ROWS and 0 <= c[1] < COLS]


def box_cells(region, size):
    """Grid cells whose rectangle overlaps the GT box: the test of where_scores() (image size from the manifest)."""
    W, H = size
    cw, ch = W / COLS, H / ROWS
    x0, y0, x1, y1 = region["x"], region["y"], region["x"] + region["w"], region["y"] + region["h"]
    return {(rr, cc) for rr in range(ROWS) for cc in range(COLS) if cc * cw < x1 and (cc + 1) * cw > x0 and rr * ch < y1 and (rr + 1) * ch > y0}


def score_cells(cells, vm, box):
    """(precision, mass_ratio, box_hit) of a cell set against a visibility map {top, w}; box_hit None without a box."""
    k = len(cells)
    prec = sum(c in vm["top"] for c in cells) / k
    mass = sum(vm["w"][c[0] * COLS + c[1]] for c in cells) / (k / N_CELLS)
    hit = None if box is None else sum(c in box for c in cells) / k
    return prec, mass, hit


def topk_cells(grid48, k):
    order = np.argsort(-np.asarray(grid48, np.float64), kind="stable")[:k]
    return [(int(i // COLS), int(i % COLS)) for i in order]


def load_maps(pattern, rows):
    """{id: {pooled (48,), box_mass}} of the native-scale map over every npz matching the glob."""
    out = {}
    for path in sorted(glob.glob(pattern)):
        z = np.load(path, allow_pickle=True)
        ids, W, S, H = [str(i) for i in z["ids"]], z["weights"].astype(np.float64), z["scale_ids"], z["hse"]
        for n, i in enumerate(ids):
            keep = S[n] == NATIVE
            w = W[n][keep]; w = w / max(w.sum(), 1e-12)
            cells = token_cells(S[n], np.ones_like(keep), H[n], NATIVE)[keep]
            pooled = np.bincount(cells, weights=w, minlength=N_CELLS)
            box_mass = None
            r = rows.get(i)
            if r is not None and r.get("region"):
                col_h = H[n][keep] % 10
                drops = np.flatnonzero(col_h[1:] < col_h[:-1]) + 1
                count_w = int(drops[0]) if len(drops) else len(w); count_h = len(w) // count_w
                W_px, H_px = r["size"]
                cx = (np.arange(len(w)) % count_w + 0.5) * (W_px / count_w); cy = (np.arange(len(w)) // count_w + 0.5) * (H_px / count_h)
                b = r["region"]
                inb = (cx >= b["x"]) & (cx < b["x"] + b["w"]) & (cy >= b["y"]) & (cy < b["y"] + b["h"])
                box_mass = float(w[inb].sum())
            out[i] = {"pooled": pooled, "box_mass": box_mass}
    if not out:
        raise SystemExit(f"no maps match {pattern}")
    return out


def spearman(x, y):
    from scipy.stats import spearmanr
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan"), float("nan")
    r = spearmanr(x, y)
    return float(r.correlation), float(r.pvalue)


def fmt(v):
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tasks", required=True); p.add_argument("--manifest", required=True); p.add_argument("--visibility", required=True)
    p.add_argument("--records", action="append", required=True, help="GEN=verified.jsonl (text grid cells)")
    p.add_argument("--maps", action="append", required=True, help="TAG=glob of dump_register_maps.py npz files")
    p.add_argument("--out-tsv", default=None); p.add_argument("--out-md", default=None)
    p.add_argument("--where-train", default=None, help="where-loss training manifest, for the contamination note (dataset / kind counts)")
    a = p.parse_args()

    tasks = {t["id"]: t for t in read_jsonl(a.tasks)}
    rows = {r["id"]: r for r in read_jsonl(a.manifest)}
    vis = {}
    for m in read_jsonl(a.visibility):
        if m["id"] in tasks:
            w = [float(v) for v in m["weights"]]
            vis[m["id"]] = {"top": {tuple(c) for c in m["top_cells"]}, "w": w}
    gens = {}
    for spec in a.records:
        g, path = spec.split("=", 1)
        gens[g] = {r["id"]: r for r in read_jsonl(path)}
    maps = {}
    for spec in a.maps:
        tag, pattern = spec.split("=", 1)
        maps[tag] = load_maps(pattern, rows)

    # per image: kind groups, box cells, text cells
    ids = [i for i in tasks if i in vis]
    info = {}
    for i in ids:
        r = rows[i]; kind = r["kind"]
        groups = ["all", kind]
        if kind == "single":
            groups.append("single:synth" if r["dataset"] == "synth_v1" else "single:real")
        box = box_cells(r["region"], r["size"]) if kind == "regional" and r.get("region") else None
        info[i] = {"groups": groups, "box": box, "contaminated": bool(r.get("in_where_train"))}

    # rows of the table: name -> {id: (prec, mass, hit)}
    table = {}
    mismatches = 0
    for g, recs in gens.items():
        scores = {}
        for i in ids:
            cells = text_cells(recs[i])
            if not cells: continue
            s = score_cells(cells, vis[i], info[i]["box"])
            v = recs[i].get("verification") or {}
            for key, val in zip(("where_precision", "where_mass_ratio", "where_box_hit"), s):
                if v.get(key) is not None and val is not None and abs(float(v[key]) - val) > 2e-3:
                    mismatches += 1
            scores[i] = s
        table[f"{g} text"] = scores
    for tag, m in maps.items():
        for k in KS:
            table[f"{tag} map k{k}"] = {i: score_cells(topk_cells(m[i]["pooled"], k), vis[i], info[i]["box"]) for i in ids if i in m}
        for g, recs in gens.items():
            scores = {}
            for i in ids:
                if i not in m: continue
                k = len(text_cells(recs[i]))
                if k: scores[i] = score_cells(topk_cells(m[i]["pooled"], min(k, N_CELLS)), vis[i], info[i]["box"])
            table[f"{tag} map k={g} cells"] = scores
    for k in KS:
        table[f"oracle k{k}"] = {i: score_cells(topk_cells(vis[i]["w"], k), vis[i], info[i]["box"]) for i in ids}
    for g, recs in gens.items():
        scores = {}
        for i in ids:
            k = len(text_cells(recs[i]))
            if k: scores[i] = score_cells(topk_cells(vis[i]["w"], min(k, N_CELLS)), vis[i], info[i]["box"])
        table[f"oracle k={g} cells"] = scores
    table["chance (uniform)"] = {i: (len(vis[i]["top"]) / N_CELLS, float(sum(vis[i]["w"])), None if info[i]["box"] is None else len(info[i]["box"]) / N_CELLS) for i in ids}

    group_names = ["all", "single", "single:synth", "single:real", "regional", "pristine"]
    metrics = [("precision", 0), ("mass_ratio", 1)]
    header = ["row"]
    for gname in group_names:
        header += [f"{gname}:n", f"{gname}:precision", f"{gname}:mass_ratio"]
    header += ["regional:box_hit"]
    lines = ["\t".join(header)]
    summary = {}
    for name, scores in table.items():
        cells = [name]; summary[name] = {}
        for gname in group_names:
            sel = [scores[i] for i in scores if gname in info[i]["groups"]]
            cells.append(str(len(sel)))
            for mname, j in metrics:
                vals = [s[j] for s in sel]
                mean = float(np.mean(vals)) if vals else None
                summary[name][f"{gname}:{mname}"] = mean; cells.append(fmt(mean))
            summary[name][f"{gname}:n"] = len(sel)
        hits = [scores[i][2] for i in scores if "regional" in info[i]["groups"] and scores[i][2] is not None]
        bh = float(np.mean(hits)) if hits else None
        summary[name]["regional:box_hit"] = bh; cells.append(fmt(bh))
        lines.append("\t".join(cells))
    tsv = "\n".join(lines) + "\n"
    print(tsv)
    if mismatches:
        print(f"WARNING: {mismatches} recomputed text metrics differ from the stored verification values", file=sys.stderr)
    else:
        print("recomputed text metrics match the stored verification values", file=sys.stderr)

    # regional: box mass of the maps vs the text box_hit (Spearman)
    reg_ids = [i for i in ids if "regional" in info[i]["groups"]]
    corr_lines = []
    for tag, m in maps.items():
        bm = {i: m[i]["box_mass"] for i in reg_ids if i in m and m[i]["box_mass"] is not None}
        area = [rows[i]["region"].get("area_frac", rows[i]["region"]["w"] * rows[i]["region"]["h"] / (rows[i]["size"][0] * rows[i]["size"][1])) for i in bm]
        corr_lines.append(f"{tag} map: native mass inside the GT box = {np.mean(list(bm.values())):.3f} (box area {np.mean(area):.3f}; "
                          f"{np.mean([bm[i] > a_ for i, a_ in zip(bm, area)]):.2f} of images above area), n = {len(bm)}")
        for g in gens:
            common = [i for i in bm if i in table[f"{g} text"]]
            rho, pv = spearman([bm[i] for i in common], [table[f"{g} text"][i][2] for i in common])
            corr_lines.append(f"Spearman({tag} map box mass, {g} text box_hit) = {rho:.3f} (p = {pv:.3g}, n = {len(common)})")
    for g1, g2 in [(x, y) for x in gens for y in gens if x < y]:
        common = [i for i in reg_ids if i in table[f"{g1} text"] and i in table[f"{g2} text"]]
        rho, pv = spearman([table[f"{g1} text"][i][2] for i in common], [table[f"{g2} text"][i][2] for i in common])
        corr_lines.append(f"Spearman({g1} text box_hit, {g2} text box_hit) = {rho:.3f} (p = {pv:.3g}, n = {len(common)})")
    print("\n".join(corr_lines))

    # counts for the notes
    kinds = {}
    for i, r in rows.items():
        key = (r["kind"], "synth_v1" if r["dataset"] == "synth_v1" else "real")
        kinds.setdefault(key, [0, 0, 0]); kinds[key][0] += 1; kinds[key][1] += int(bool(r.get("in_where_train"))); kinds[key][2] += int(i in vis)
    named = {g: sum(bool(text_cells(recs[i])) for i in ids) for g, recs in gens.items()}
    no_vis = [i for i in tasks if i not in vis]

    if a.out_tsv:
        Path(a.out_tsv).write_text(tsv)
    if a.out_md:
        md = ["# gold2_where_v4: saliency-register maps versus text grid cells", "",
              f"{len(tasks)} task rows ({len(ids)} with a visibility map; without one: {', '.join(no_vis) if no_vis else 'none'}). "
              "Maps: native-scale register map pooled onto the 6 x 8 grid, top-k cells scored with the where_scores() definitions "
              "(precision against the visibility top 8, visibility mass / (k/48), share of cells touching the GT box). "
              f"Text cells exist only where the generator named at least one in-range grid cell: " + ", ".join(f"{g} {n}/{len(ids)}" for g, n in named.items()) + ".", "",
              "Rows by kind (n, in where_train = seen by the where_e1 adapter during training; the baseline saw none):", ""]
        md += ["| kind | source | n | in where_train | with visibility |", "|---|---|---|---|---|"]
        for (kind, src), (n, c, v) in sorted(kinds.items()):
            md.append(f"| {kind} | {src} | {n} | {c} | {v} |")
        md.append("")
        if a.where_train:
            wt = {}
            for r in read_jsonl(a.where_train):
                key = (r["dataset"], r.get("kind")); wt[key] = wt.get(key, 0) + 1
            md.append("- where_train rows by (dataset, kind): " + ", ".join(f"{d} {k} {n}" for (d, k), n in sorted(wt.items()))
                      + "; the regional and pristine rows above are not in it, the synth_where_v1 regional images come from the same generator and box construction as the synth_v1 regional rows.")
        n_uniform = sum(len(set(vis[i]["w"])) == 1 for i in ids if rows[i]["kind"] == "pristine")
        n_prist = sum(rows[i]["kind"] == "pristine" for i in ids)
        md.append(f"- Pristine visibility maps are exactly uniform ({n_uniform}/{n_prist} with all 48 weights equal): their `top_cells` are a tie-break artefact, "
                  "so pristine precision does not measure pointing and pristine mass_ratio is 1 for any cell set.")
        md.append("- For k > 8 precision is capped at 8/k (valid cells per image: fable mean 12.2, median 12, 97 percent of images above 8; q8b mean 7.9, median 6, 38 percent above 8); the oracle rows show the cap.")
        md += ["", "## Means (n in parentheses)", ""]
        cols = [("single", "precision"), ("single", "mass_ratio"), ("regional", "precision"), ("regional", "mass_ratio"), ("regional", "box_hit"), ("pristine", "precision"), ("pristine", "mass_ratio")]
        md.append("| row | " + " | ".join(f"{g} {m}" for g, m in cols) + " |")
        md.append("|---|" + "---|" * len(cols))
        for name, s in summary.items():
            vals = []
            for g, m in cols:
                v = s.get(f"{g}:{m}"); n = s.get(f"{g}:n")
                vals.append("" if v is None else f"{v:.3f} ({n})")
            md.append(f"| {name} | " + " | ".join(vals) + " |")
        md += ["", "single split by source (precision / mass_ratio):", "", "| row | single:synth (in where_train) | single:real |", "|---|---|---|"]
        for name, s in summary.items():
            def pair(g):
                return "" if s.get(f"{g}:precision") is None else f"{s[f'{g}:precision']:.3f} / {s[f'{g}:mass_ratio']:.3f} ({s[f'{g}:n']})"
            md.append(f"| {name} | {pair('single:synth')} | {pair('single:real')} |")
        md += ["", "Chance: precision 8/48 = 0.167, mass_ratio 1.0, box_hit = share of grid cells touching the box. Oracle: the visibility map's own top-k cells.", "",
               "## Regional images: map box mass versus text box_hit", ""] + [f"- {l}" for l in corr_lines]
        md += ["", f"Full table: `{a.out_tsv}`." if a.out_tsv else ""]
        Path(a.out_md).write_text("\n".join(md).rstrip() + "\n")


if __name__ == "__main__":
    main()
