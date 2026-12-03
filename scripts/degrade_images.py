"""Degraded copies of manifest images, for the score-sensitivity check and the degraded-pair GRPO reward.

    python scripts/degrade_images.py --manifest data/manifests/koniq_val_clean.jsonl --variants all \
        --out-manifest data/manifests/deg_val_clean.jsonl --zoom-boxes data/zoom/sel32_zoom2.jsonl
    python scripts/degrade_images.py --manifest data/manifests/koniq_train.jsonl --variants v2 --copies-per-image 2 \
        --workers 16 --out-manifest data/manifests/deg_train_v2.jsonl

Each copy is written under <data-root>/deg/<variant>/ (v2: <data-root>/deg2/<variant>/) and gets a manifest row
{id: "deg/<variant>/<original id>", image, pair_of: <original id>, variant, kind, level, score: the original's MOS
(reference only; a degraded copy has no label)}. With --zoom-boxes, the copy's id is appended to that box file with
its original's box (degradation does not move content), so a zoom model decodes it with the same crop.
--one-per-image draws one variant per image (seeded); --copies-per-image N draws N distinct variants per image.

Variants: the old table (`all`, or names from it) is Gaussian blur (sigma 1 and 2 px), Gaussian noise (sigma 4 and 8
on 0-255) and JPEG re-encoding (quality 50 and 25); blur and noise copies are PNG, the JPEG copy is the re-encoding
itself. `v2` is cotiqa.damage's vocabulary: 17 kinds (the eight v1 kinds plus contrast increase, over-saturation,
colour shift, mean shift up and down, colour quantisation, posterisation, pixelation and local patches) at KADID
levels 1..5, named <kind><level>; every v2 copy is saved as PNG so no compression is added on top of the damage.
`hdr` is its four tone-mapping kinds (halo, flat, clip, overenhance; copies under deghdr/) and `v3` the union of
v2 and hdr (deg3/), both PNG at levels 1..5 as well.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cotiqa.damage import KINDS_HDR, KINDS_V2, KINDS_V3, LEVELS_V2  # noqa: E402
from cotiqa.data import read_manifest  # noqa: E402

VARIANTS = {"blur1": ("blur", 1.0), "blur2": ("blur", 2.0), "noise1": ("noise", 4.0), "noise2": ("noise", 8.0),
            "jpeg1": ("jpeg", 50), "jpeg2": ("jpeg", 25)}
V2_VARIANTS = {f"{kind}{level}": (kind, level) for kind in KINDS_V2 for level in LEVELS_V2}
HDR_VARIANTS = {f"{kind}{level}": (kind, level) for kind in KINDS_HDR for level in LEVELS_V2}
V3_VARIANTS = {f"{kind}{level}": (kind, level) for kind in KINDS_V3 for level in LEVELS_V2}
# set name -> (variant table, copy root under data-root, PNG only, copies made by the shared cotiqa.damage module)
SETS = {"all": (VARIANTS, "deg", False, False), "v2": (V2_VARIANTS, "deg2", True, True),
        "hdr": (HDR_VARIANTS, "deghdr", True, True), "v3": (V3_VARIANTS, "deg3", True, True)}


def variant_table(spec):
    """The (table, root, png_only, shared) of a set name (all, v2, hdr, v3) or of a comma list of old-table names."""
    if spec in SETS:
        return SETS[spec]
    table, root, png_only, shared = SETS["all"]
    names = spec.split(",")
    for v in names:
        if v not in table:
            raise SystemExit(f"unknown variant {v!r}")
    return {v: table[v] for v in names}, root, png_only, shared


def degrade(image, kind, level, rng):
    """The degraded copy as file bytes (PNG for blur and noise, the JPEG re-encoding itself for jpeg): the old table."""
    from PIL import Image, ImageFilter

    buf = io.BytesIO()
    if kind == "blur":
        image.filter(ImageFilter.GaussianBlur(radius=level)).save(buf, format="PNG")
    elif kind == "noise":
        arr = np.asarray(image, dtype=np.float32) + rng.normal(0.0, level, size=(image.height, image.width, 3))
        Image.fromarray(np.clip(arr, 0, 255).round().astype(np.uint8)).save(buf, format="PNG")
    else:
        image.save(buf, format="JPEG", quality=int(level))
    return buf.getvalue()


def degrade_v2(image, kind, level, rng):
    """A v2 copy (cotiqa.damage) as PNG bytes."""
    from cotiqa.damage import damage

    buf = io.BytesIO()
    damage(image, kind, level, rng).save(buf, format="PNG")
    return buf.getvalue()


def plan_copies(rows, names, copies_per_image, seed):
    """[(row, variant name)]: every name per row when copies_per_image is 0, one seeded draw per row when it is 1 (the
    old --one-per-image), else that many distinct seeded draws per row."""
    pick = random.Random(seed)
    if copies_per_image == 0:
        return [(row, v) for row in rows for v in names]
    if copies_per_image == 1:
        return [(row, pick.choice(names)) for row in rows]
    return [(row, v) for row in rows for v in pick.sample(names, copies_per_image)]


def copy_row(row, variant, spec, root="deg", png_only=False):
    """The manifest row of one copy; the file is <root>/<variant>/<original stem>.png, or .jpg for an old-table JPEG."""
    kind, level = spec
    stem = Path(row["image"]).with_suffix("")
    suffix = ".jpg" if (kind == "jpeg" and not png_only) else ".png"
    return {"id": f"{root}/{variant}/{row['id']}", "dataset": row["dataset"], "image": f"{root}/{variant}/{stem}{suffix}",
            "content_id": row["content_id"], "split": row["split"], "pair_of": row["id"], "variant": variant, "kind": kind,
            "level": level, "score": row.get("score")}


def _write_copy(job):
    """One copy on disk (a pool worker): (data_root, source image, out path, kind, level, seed key, shared module)."""
    from PIL import Image

    data_root, src, rel, kind, level, key, v2 = job
    path = Path(data_root) / rel
    if path.exists():
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    image = Image.open(Path(data_root) / src).convert("RGB")
    path.write_bytes((degrade_v2 if v2 else degrade)(image, kind, level, rng))
    return 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--data-root", default="data")
    p.add_argument("--variants", default="all", help="comma list of " + ",".join(VARIANTS) + ", all, v2 (cotiqa.damage, 17 kinds x 5 levels), hdr (its 4 HDR kinds) or v3 (both)")
    p.add_argument("--one-per-image", action="store_true", help="one random variant per image instead of every variant")
    p.add_argument("--copies-per-image", type=int, default=0, help="N distinct random variants per image (0 = every variant; 1 = --one-per-image)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shard", default="0/1", help="i/n: process every n-th image from i (images only; run once more with the full set for the manifest)")
    p.add_argument("--workers", type=int, default=1, help="processes writing copies (0 = one per CPU)")
    p.add_argument("--out-manifest", required=True)
    p.add_argument("--zoom-boxes", default="", help="box file to extend with the copies' ids")
    a = p.parse_args()

    table, root, png_only, shared = variant_table(a.variants)
    names = list(table)
    rows = read_manifest(a.manifest)
    copies = 1 if a.one_per_image else a.copies_per_image
    plan = plan_copies(rows, names, copies, a.seed)
    i, n = (int(x) for x in a.shard.split("/"))
    out_rows, jobs = [], []
    for k, (row, v) in enumerate(plan):
        kind, level = table[v]
        out = copy_row(row, v, (kind, level), root, png_only=png_only)
        out_rows.append(out)
        if k % n == i:
            jobs.append((a.data_root, row["image"], out["image"], kind, level, f"{row['id']}|{v}|{a.seed}", shared))
    if a.workers == 1:
        written = sum(_write_copy(j) for j in jobs)
    else:
        from multiprocessing import Pool

        with Pool(a.workers or os.cpu_count()) as pool:
            written = sum(pool.imap_unordered(_write_copy, jobs, chunksize=16))
    Path(a.out_manifest).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out_manifest, "w") as fh:
        for r in out_rows:
            fh.write(json.dumps(r) + "\n")
    if a.zoom_boxes:
        boxes = {}
        for line in open(a.zoom_boxes):
            if line.strip():
                b = json.loads(line)
                boxes[b["id"]] = b
        with open(a.zoom_boxes, "a") as fh:
            for r in out_rows:
                if r["id"] not in boxes and r["pair_of"] in boxes:
                    fh.write(json.dumps({**boxes[r["pair_of"]], "id": r["id"]}) + "\n")
    by_kind = {}
    for r in out_rows:
        by_kind[r["kind"]] = by_kind.get(r["kind"], 0) + 1
    print(json.dumps({"copies": len(out_rows), "written": written, "variants": len(names), "by_kind": by_kind, "shard": a.shard}), flush=True)


if __name__ == "__main__":
    main()
