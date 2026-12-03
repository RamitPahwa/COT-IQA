"""Build a graded, labelled synthetic-distortion set from the KADIS-700k pristine images.

    python scripts/reasondata/synth/make_set.py --refs-dir data/kadis/kadis700k/ref_imgs \
        --out-dir data/synth_v1 --per-leaf 6 --levels 1-5 --mixtures 120 --regional 120 \
        --pristine 60 --max-side 1024 --seed 2026

    # regional-only set with saliency-aware, paired box placement (synth_where_v1)
    python scripts/reasondata/synth/make_set.py --refs-dir <ref_imgs> --out-dir <dir> --per-leaf 0 --mixtures 0 \
        --pristine 0 --regional 3000 --regional-placement both --max-side 1024 --seed 2027 \
        --exclude-refs-from data/synth_v1/manifest.jsonl --preview-sheet <png>

Writes <out-dir>/images/<leaf>/<id>.png (id = S<6-digit counter>, mixtures go under the joined leaf, e.g.
gaussian_blur+jpeg, pristine copies under none/), <out-dir>/manifest.jsonl with one row per image
{id, image, ref, leaf, family, level, severity, params, region, chain, kind, size}, <out-dir>/operators.json (the operator
table from distort.describe()) and <out-dir>/run.json (arguments, counts, elapsed seconds).

Kinds: "single" (one operator on the whole frame; directional / multi-mode operators alternate their variants across the
per-leaf images), "regional" (one operator inside a feathered box, `region` = {x, y, w, h, feather, area_frac} px; the box
is placed by synth.saliency.place_box according to --regional-placement, recorded with the mean saliency inside it as
params.placement / params.box_saliency / params.image_saliency_mean; "both" emits salient / non-salient pairs that share
leaf, level and variant, params.pair = pair number), "mixture" (an ordered chain from MIXTURE_PIPELINES, `chain` =
[{leaf, level, params}, ...], level null, severity = word of the strongest step), "pristine" (leaf none, level 0).
Every job is seeded from (--seed, job index), so the set is reproducible and each image is independent of the worker
count. Refs are drawn without replacement across the whole run as long as the pool allows, preferring refs whose long
side is >= --min-long-side (all 140k KADIS refs are 512x384, so that preference is moot there); --exclude-refs-from
keeps the refs of earlier manifests out of the pool.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from synth.distort import (LEVELS, OPERATORS, REGION_AREA_FRAC, apply_chain, apply_regional, describe,  # noqa: E402
                           severity_word)
from synth.saliency import place_box, saliency_map  # noqa: E402
from taxonomy import LEAF_BY_ID  # noqa: E402

REGIONAL_LEAVES = ["gaussian_blur", "defocus_blur", "motion_blur", "white_gaussian_noise", "sensor_grain", "impulse_noise",
                   "jpeg", "jpeg2000", "pixelation", "overexposure_brighten", "underexposure_darken", "contrast_change",
                   "saturation_change", "oversharpening", "color_quantization_dither"]
REGIONAL_LEVELS = "2-5"      # level 1 confined to a box is often invisible
PLACEMENT_CHOICES = ("random", "salient", "nonsalient", "both")
# name -> ordered groups; one leaf is drawn from each group (LIVE-MD: blur -> jpeg / blur -> noise; MDID: contrast -> jp2k -> noise)
MIXTURE_PIPELINES: dict[str, list[list[str]]] = {
    "blur>jpeg": [["gaussian_blur", "defocus_blur", "motion_blur"], ["jpeg"]],
    "blur>noise": [["gaussian_blur", "defocus_blur", "motion_blur"], ["white_gaussian_noise", "shot_poisson_noise", "sensor_grain"]],
    "noise>jpeg": [["white_gaussian_noise", "chroma_noise", "sensor_grain"], ["jpeg"]],
    "contrast>jpeg2000>noise": [["contrast_change"], ["jpeg2000"], ["white_gaussian_noise"]],
    "darken>noise": [["underexposure_darken"], ["white_gaussian_noise", "shot_poisson_noise", "sensor_grain"]],
    "downsample>jpeg": [["downsampling_reconstruction"], ["jpeg"]],
}
MIXTURE_LEVEL_WEIGHTS = [0.25, 0.25, 0.2, 0.2, 0.1]   # keep most chains below "extreme" so both steps stay legible
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


def parse_levels(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    bad = [k for k in out if k not in LEVELS]
    if bad:
        raise SystemExit(f"levels must be within 1..5, got {bad}")
    return sorted(set(out))


def load_ref(path: Path, max_side: int) -> Image.Image:
    img = Image.open(path).convert("RGB")
    if max(img.size) > max_side:
        s = max_side / max(img.size)
        img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.Resampling.LANCZOS)
    return img


def regional_jobs(args, rng: np.random.Generator) -> list[dict]:
    """--regional jobs spread evenly over (leaf, level) cells (shuffled round robin). With --regional-placement both,
    consecutive jobs form a salient / non-salient pair sharing leaf, level and variant."""
    if args.regional <= 0:
        return []
    leaves = [l.strip() for l in args.regional_leaves.split(",") if l.strip()] or list(REGIONAL_LEAVES)
    missing = [l for l in leaves if l not in OPERATORS]
    if missing:
        raise SystemExit(f"no operator for regional leaves {missing}; available: {sorted(OPERATORS)}")
    levels = parse_levels(args.regional_levels)
    cells = [(leaf, level) for leaf in leaves for level in levels]
    both = args.regional_placement == "both"
    n_units = math.ceil(args.regional / 2) if both else args.regional
    seq: list[tuple[str, int]] = []
    while len(seq) < n_units:
        seq.extend(cells[i] for i in rng.permutation(len(cells)))
    seq = seq[:n_units]
    per_leaf: Counter = Counter()
    jobs: list[dict] = []
    for unit, (leaf, level) in enumerate(seq):
        op = OPERATORS[leaf]
        variant = op.modes[per_leaf[leaf] % len(op.modes)] if op.modes else None
        per_leaf[leaf] += 1
        placements = ("salient", "nonsalient") if both else (args.regional_placement,)
        for pl in placements:
            jobs.append({"kind": "regional", "leaf": leaf, "level": level, "variant": variant, "placement": pl,
                         "pair": unit if both else None})
    return jobs[:args.regional]


def build_jobs(args, rng: np.random.Generator) -> list[dict]:
    leaves = [l for l in args.leaves.split(",") if l] or list(OPERATORS)
    missing = [l for l in leaves if l not in OPERATORS]
    if missing:
        raise SystemExit(f"no operator for {missing}; available: {sorted(OPERATORS)}")
    levels = parse_levels(args.levels)
    jobs: list[dict] = []
    for leaf in leaves:
        op = OPERATORS[leaf]
        for level in levels:
            for i in range(args.per_leaf):
                variant = op.modes[i % len(op.modes)] if op.modes else None
                jobs.append({"kind": "single", "leaf": leaf, "level": level, "variant": variant})
    jobs.extend(regional_jobs(args, rng))
    pipelines = {n: g for n, g in MIXTURE_PIPELINES.items() if all(any(l in OPERATORS for l in grp) for grp in g)}
    names = sorted(pipelines)
    for _ in range(args.mixtures):
        name = names[int(rng.integers(len(names)))]
        steps = []
        for grp in pipelines[name]:
            opts = [l for l in grp if l in OPERATORS]
            leaf = opts[int(rng.integers(len(opts)))]
            steps.append((leaf, int(rng.choice(LEVELS, p=MIXTURE_LEVEL_WEIGHTS))))
        jobs.append({"kind": "mixture", "pipeline": name, "steps": steps})
    for _ in range(args.pristine):
        jobs.append({"kind": "pristine"})
    return jobs


def refs_in_manifests(spec: str) -> set[str]:
    """Ref file names used by the manifest.jsonl files in a comma list (for --exclude-refs-from)."""
    used: set[str] = set()
    for part in (p.strip() for p in spec.split(",") if p.strip()):
        with open(part) as fh:
            for line in fh:
                if line.strip():
                    used.add(json.loads(line)["ref"])
    return used


def choose_refs(refs_dir: Path, n: int, rng: np.random.Generator, min_long_side: int, strategy: str,
                exclude: set[str] | frozenset[str] = frozenset()) -> list[Path]:
    """n ref paths: a random permutation, big (long side >= min_long_side) ones first, without replacement while possible."""
    refs = sorted(p for p in refs_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS and p.name not in exclude)
    if not refs:
        raise SystemExit(f"no images in {refs_dir}")
    perm = [refs[i] for i in rng.permutation(len(refs))]
    if strategy == "any":
        return [perm[i % len(perm)] for i in range(n)]
    pool = perm[:min(len(perm), max(n * 2, n + 64))]
    big, small = [], []
    for p in pool:
        with Image.open(p) as im:
            (big if max(im.size) >= min_long_side else small).append(p)
    ordered = big + small
    if len(ordered) >= n:
        return ordered[:n]
    # fewer refs than jobs: cycle through fresh permutations so repeats are spread evenly
    out = list(ordered)
    while len(out) < n:
        out.extend(perm[i] for i in rng.permutation(len(perm)))
    return out[:n]


def run_job(task: tuple) -> dict:
    idx, job, ref, seed, out_dir, max_side = task
    rng = np.random.default_rng([seed, idx])
    img = load_ref(Path(ref), max_side)
    sid = f"S{idx + 1:06d}"
    row: dict = {"id": sid, "ref": Path(ref).name, "region": None, "chain": None, "kind": job["kind"], "size": list(img.size)}
    kind = job["kind"]
    if kind == "pristine":
        out, leaf, family, level, params = img, "none", LEAF_BY_ID["none"].family, 0, {}
    elif kind == "mixture":
        out, chain = apply_chain(img, job["steps"], rng)
        leaf = "+".join(l for l, _ in job["steps"])
        family, level = "mixture", None
        params = {"pipeline": job["pipeline"]}
        row["chain"] = chain
        row["severity"] = severity_word(max(k for _, k in job["steps"]))
    else:
        op = OPERATORS[job["leaf"]]
        opts = {op.mode_kw: job["variant"]} if job.get("variant") else {}
        if kind == "regional":
            placement = job.get("placement", "random")
            sal = saliency_map(img)
            box = place_box(sal, REGION_AREA_FRAC, placement, rng)
            out, params = apply_regional(img, op, job["level"], rng, box=box, placement=placement, saliency=sal, **opts)
            row["region"] = params.pop("region")
            if job.get("pair") is not None:
                params["pair"] = int(job["pair"])
        else:
            out, params = op.apply(img, job["level"], rng, **opts)
        leaf, family, level = op.leaf, op.family, job["level"]
    row.update({"leaf": leaf, "family": family, "level": level, "params": params})
    row.setdefault("severity", severity_word(level))
    rel = Path("images") / leaf / f"{sid}.png"
    (Path(out_dir) / rel).parent.mkdir(parents=True, exist_ok=True)
    out.save(Path(out_dir) / rel, compress_level=6)
    row["image"] = str(rel)
    order = ["id", "image", "ref", "leaf", "family", "level", "severity", "params", "region", "chain", "kind", "size"]
    return {k: row[k] for k in order}


def _spread(items: list, k: int) -> list:
    if len(items) <= k:
        return list(items)
    return [items[int(round(i * (len(items) - 1) / (k - 1)))] for i in range(k)]


def write_placement_sheet(rows: list[dict], out_dir: Path, refs_dir: Path, path: Path, per_group: int = 12,
                          ncol: int = 6, tile_w: int = 336) -> None:
    """Contact sheet of regional images: box drawn in red, saliency map (same box) inset in the corner farthest from
    the box. Salient rows first, then non-salient (then random, if any); `per_group` tiles per placement."""
    groups = [(pl, _spread([r for r in rows if r["kind"] == "regional" and r["params"].get("placement") == pl], per_group))
              for pl in ("salient", "nonsalient", "random")]
    groups = [(pl, rs) for pl, rs in groups if rs]
    if not groups:
        return
    font = ImageFont.load_default(size=13)
    cap_h, head_h, pad = 36, 26, 4
    first = Image.open(out_dir / groups[0][1][0]["image"])
    tile_h = round(tile_w * first.height / first.width)
    n_rows = sum(math.ceil(len(rs) / ncol) for _, rs in groups)
    sheet = Image.new("RGB", (ncol * (tile_w + pad), len(groups) * head_h + n_rows * (tile_h + cap_h + pad)), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    y = 0
    for pl, rs in groups:
        draw.text((6, y + 5), f"{pl}  ({len(rs)} shown; red box = distorted region, inset = saliency map)", fill=(255, 255, 255), font=font)
        y += head_h
        for i, r in enumerate(rs):
            img = Image.open(out_dir / r["image"]).convert("RGB")
            sal = saliency_map(Image.open(refs_dir / r["ref"]))
            sx, sy = tile_w / img.width, tile_h / img.height
            tile = img.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            td = ImageDraw.Draw(tile)
            b = r["region"]
            bx0, by0, bx1, by1 = b["x"] * sx, b["y"] * sy, (b["x"] + b["w"]) * sx - 1, (b["y"] + b["h"]) * sy - 1
            td.rectangle([bx0, by0, bx1, by1], outline=(255, 40, 40), width=2)
            # saliency inset at the corner farthest from the box centre
            iw, ih = tile_w // 3, tile_h // 3
            inset = Image.fromarray((np.clip(sal, 0, 1) * 255).astype(np.uint8)).resize((iw - 2, ih - 2), Image.Resampling.BILINEAR).convert("RGB")
            isx, isy = (iw - 2) / img.width, (ih - 2) / img.height
            ImageDraw.Draw(inset).rectangle([b["x"] * isx, b["y"] * isy, (b["x"] + b["w"]) * isx - 1, (b["y"] + b["h"]) * isy - 1],
                                            outline=(255, 40, 40), width=1)
            cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
            corners = [(0, 0), (tile_w - iw, 0), (0, tile_h - ih), (tile_w - iw, tile_h - ih)]
            ox, oy = max(corners, key=lambda c: (c[0] + iw / 2 - cx) ** 2 + (c[1] + ih / 2 - cy) ** 2)
            framed = Image.new("RGB", (iw, ih), (255, 255, 255))
            framed.paste(inset, (1, 1))
            tile.paste(framed, (ox, oy))
            col, rowi = i % ncol, i // ncol
            x0, y0 = col * (tile_w + pad), y + rowi * (tile_h + cap_h + pad)
            sheet.paste(tile, (x0, y0))
            var = r["params"].get("direction") or r["params"].get("mode") or ""
            draw.text((x0 + 4, y0 + tile_h + 2), f"{r['id']}  {r['leaf']}{(' ' + var) if var else ''}  L{r['level']}", fill=(230, 230, 230), font=font)
            draw.text((x0 + 4, y0 + tile_h + 2 + cap_h // 2), f"box saliency {r['params']['box_saliency']:.2f}   image mean {r['params']['image_saliency_mean']:.2f}",
                      fill=(190, 190, 190), font=font)
        y += math.ceil(len(rs) / ncol) * (tile_h + cap_h + pad)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refs-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--per-leaf", type=int, default=6, help="images per (leaf, level)")
    ap.add_argument("--levels", default="1-5")
    ap.add_argument("--mixtures", type=int, default=0, help="ordered two/three-step chains from MIXTURE_PIPELINES")
    ap.add_argument("--regional", type=int, default=0, help="single operators applied inside a feathered box")
    ap.add_argument("--regional-placement", choices=PLACEMENT_CHOICES, default="random",
                    help="where the box goes (saliency.place_box); both = alternating salient / non-salient pairs")
    ap.add_argument("--regional-leaves", default=",".join(REGIONAL_LEAVES), help="comma list of leaves for the regional images")
    ap.add_argument("--regional-levels", default=REGIONAL_LEVELS, help="levels for the regional images (default 2-5)")
    ap.add_argument("--pristine", type=int, default=0, help="resized pristine copies (leaf none, level 0)")
    ap.add_argument("--max-side", type=int, default=1024, help="LANCZOS-resize refs so the long side is at most this")
    ap.add_argument("--min-long-side", type=int, default=768, help="prefer refs at least this large")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--leaves", default="", help="comma list restricting the single-operator leaves")
    ap.add_argument("--refs-per-leaf-strategy", choices=["distinct", "any"], default="distinct",
                    help="distinct: every job gets a different ref while the pool lasts; any: refs drawn with replacement")
    ap.add_argument("--exclude-refs-from", default="", help="comma list of manifest.jsonl files whose refs must not be reused")
    ap.add_argument("--preview-sheet", default="", help="write a contact sheet of the regional images (box + saliency inset) here")
    ap.add_argument("--workers", type=int, default=0, help="processes (default: min(32, cpu count))")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    jobs = build_jobs(args, rng)
    exclude = refs_in_manifests(args.exclude_refs_from) if args.exclude_refs_from else set()
    refs = choose_refs(Path(args.refs_dir), len(jobs), rng, args.min_long_side, args.refs_per_leaf_strategy, exclude)
    tasks = [(i, job, str(ref), args.seed, str(out_dir), args.max_side) for i, (job, ref) in enumerate(zip(jobs, refs))]
    workers = args.workers or min(32, os.cpu_count() or 1)
    print(f"{len(jobs)} jobs ({Counter(j['kind'] for j in jobs)}), {len(set(refs))} distinct refs"
          f"{f' ({len(exclude)} excluded)' if exclude else ''}, {workers} workers", flush=True)

    rows: list[dict] = []
    with Pool(workers) as pool, (out_dir / "manifest.jsonl").open("w") as fh:
        for n, row in enumerate(pool.imap(run_job, tasks, chunksize=4), 1):
            rows.append(row)
            fh.write(json.dumps(row) + "\n")
            if n % 200 == 0 or n == len(tasks):
                print(f"  {n}/{len(tasks)}  {time.time() - t0:.0f}s", flush=True)

    elapsed = time.time() - t0
    size_bytes = sum((out_dir / r["image"]).stat().st_size for r in rows)
    regional = [r for r in rows if r["kind"] == "regional"]
    summary = {"args": vars(args), "n_images": len(rows), "per_kind": dict(Counter(r["kind"] for r in rows)),
               "per_leaf": dict(sorted(Counter(r["leaf"] for r in rows).items())), "distinct_refs": len(set(r["ref"] for r in rows)),
               "total_bytes": size_bytes, "elapsed_s": round(elapsed, 1)}
    if regional:
        summary["regional"] = {
            "per_placement": dict(Counter(r["params"]["placement"] for r in regional)),
            "per_level": dict(sorted(Counter(r["level"] for r in regional).items())),
            "mean_box_saliency": {pl: round(float(np.mean([r["params"]["box_saliency"] for r in regional if r["params"]["placement"] == pl])), 4)
                                  for pl in sorted(set(r["params"]["placement"] for r in regional))}}
    (out_dir / "run.json").write_text(json.dumps(summary, indent=1))
    (out_dir / "operators.json").write_text(json.dumps(describe(), indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_leaf"}, indent=1))
    print(f"{size_bytes / 1e9:.2f} GB in {elapsed:.0f}s -> {out_dir / 'manifest.jsonl'}")
    if args.preview_sheet and regional:
        write_placement_sheet(rows, out_dir, Path(args.refs_dir), Path(args.preview_sheet))
        print(f"preview sheet -> {args.preview_sheet}")


if __name__ == "__main__":
    main()
