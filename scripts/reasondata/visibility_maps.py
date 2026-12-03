"""Distortion visibility maps: where a synthetic degradation is actually visible, from the pristine reference.

For every task whose dataset has reference images (KADID-10k, TID2013, CSIQ, LIVE release 2, synth_v1) compute a local
SSIM map between reference and distorted image (luminance, Gaussian window sigma 1.5), turn it into a local error map
(1 - SSIM), pool it to a coarse grid (default 6 rows x 8 columns) and normalise to a distribution over cells. The result is
an objective "where to look" target: for region-confined synthesized cases it should concentrate inside the box, for
global distortions it shows where the degradation is visible (noise in shadows and sky, blocking in flat gradients).

Output: one JSON line per task {id, dataset, leaf, kind, grid, weights (row-major), top_cells, mass_top, entropy,
mass_in_box (regional only), uniform_mass_top}. Usage:
python -I scripts/reasondata/visibility_maps.py --tasks dataset/tasks/gold2.jsonl dataset/tasks/synth_v1.jsonl --out dataset/where/visibility.jsonl
"""
from __future__ import annotations
import argparse, json, math, re, sys
import os
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

DATA = Path(os.environ.get("COTIQA_DATA", "data"))
_live_refs = None


def live_ref(image_rel: str):
    """LIVE release 2: refnames_all.mat is ordered jp2k(227), jpeg(233), wn(174), gblur(174), fastfading(174)."""
    global _live_refs
    if _live_refs is None:
        import scipy.io as sio
        m = sio.loadmat(DATA / "eval/LIVEIQA_release2/refnames_all.mat")["refnames_all"]
        _live_refs = [str(x[0]) for x in m[0]]
    folder, name = image_rel.split("/")[-2], image_rel.split("/")[-1]
    off = {"jp2k": 0, "jpeg": 227, "wn": 460, "gblur": 634, "fastfading": 808}[folder]
    k = int(re.search(r"img(\d+)", name).group(1)) - 1
    return DATA / "eval/LIVEIQA_release2/refimgs" / _live_refs[off + k]


def reference_for(task: dict):
    ds, img = task["dataset"], task["image"]
    name = img.split("/")[-1]
    if ds.startswith("synth"):
        ref = (task["ground_truth"].get("distortion") or {}).get("ref") or task.get("ref")
        if ref is None:
            # look it up in the synth manifest once
            return None
        return DATA / "kadis/kadis700k/ref_imgs" / ref
    if ds.startswith("tid2013"):   # reference files are I01.BMP ... I24.BMP but i25.bmp: match case-insensitively
        want = name.split("_")[0].lower() + ".bmp"
        for f in (DATA / "eval/tid2013/reference_images").iterdir():
            if f.name.lower() == want: return f
        return None
    if ds.startswith("csiq"):
        return DATA / "eval/CSIQ/src_imgs" / (name.split(".")[0] + ".png")
    if ds.startswith("live"):
        return live_ref(img)
    if ds.startswith("kadid"):
        return DATA / "kadid10k/images" / (name.split("_")[0] + ".png")
    return None


def gray(path: Path, size=None):
    im = Image.open(path).convert("L")
    if size is not None and im.size != size:
        im = im.resize(size, Image.BICUBIC)
    return np.asarray(im, dtype=np.float32) / 255.0


def ssim_map(x: np.ndarray, y: np.ndarray, sigma=1.5):
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mx, my = gaussian_filter(x, sigma), gaussian_filter(y, sigma)
    sxx = gaussian_filter(x * x, sigma) - mx * mx
    syy = gaussian_filter(y * y, sigma) - my * my
    sxy = gaussian_filter(x * y, sigma) - mx * my
    return ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))


def pool(err: np.ndarray, rows: int, cols: int):
    h, w = err.shape
    hh, ww = (h // rows) * rows, (w // cols) * cols
    e = err[:hh, :ww].reshape(rows, hh // rows, cols, ww // cols).mean(axis=(1, 3))
    return e


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", required=True); p.add_argument("--out", required=True)
    p.add_argument("--rows", type=int, default=6); p.add_argument("--cols", type=int, default=8); p.add_argument("--top", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    synth_refs = {}
    for mp in DATA.glob("synth_*/manifest.jsonl"):   # every synthesized set keeps its pristine reference name per row
        setname = mp.parent.name
        for l in open(mp):
            r = json.loads(l); synth_refs[f"{setname}/{r['id']}"] = r["ref"]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    n = skipped = 0; seen = set()
    with open(a.out, "w") as out:
        for tf in a.tasks:
            for line in open(tf):
                t = json.loads(line)
                if t["id"] in seen: continue
                seen.add(t["id"])
                d = t["ground_truth"].get("distortion") or {}
                if t["dataset"].startswith("synth"):
                    ref = synth_refs.get(t["id"])
                    refp = DATA / "kadis/kadis700k/ref_imgs" / ref if ref else None
                else:
                    refp = reference_for(t)
                if refp is None or not refp.exists():
                    skipped += 1; continue
                dist = gray(DATA / t["image"]); refi = gray(refp, size=(dist.shape[1], dist.shape[0]))
                err = np.clip(1.0 - ssim_map(refi, dist), 0.0, 2.0)
                cells = pool(err, a.rows, a.cols); total = float(cells.sum())
                w = (cells / total).ravel() if total > 1e-9 else np.full(a.rows * a.cols, 1.0 / (a.rows * a.cols))
                order = np.argsort(w)[::-1]; top = order[: a.top]
                ent = float(-(w[w > 0] * np.log(w[w > 0])).sum())
                rec = {"id": t["id"], "dataset": t["dataset"], "leaf": d.get("leaf"), "kind": d.get("kind", "single" if d else None), "level": d.get("level"),
                       "grid": [a.rows, a.cols], "weights": [round(float(v), 5) for v in w], "top_cells": [[int(i // a.cols), int(i % a.cols)] for i in top],
                       "mass_top": round(float(w[top].sum()), 4), "uniform_mass_top": round(a.top / (a.rows * a.cols), 4), "entropy": round(ent, 3),
                       "uniform_entropy": round(math.log(a.rows * a.cols), 3), "mean_err": round(float(err.mean()), 4)}
                reg = d.get("region")
                if d.get("kind") == "regional" and reg:
                    x, y, bw, bh = reg["x"], reg["y"], reg["w"], reg["h"]
                    inside = float(err[y:y + bh, x:x + bw].sum()); rec["mass_in_box"] = round(inside / max(1e-9, float(err.sum())), 4)
                    rec["box_area_frac"] = round(bw * bh / (err.shape[0] * err.shape[1]), 4)
                out.write(json.dumps(rec) + "\n"); n += 1
                if a.limit and n >= a.limit: break
    print(json.dumps({"out": a.out, "maps": n, "skipped_no_reference": skipped}))


if __name__ == "__main__":
    main()
