"""Build evaluation manifests for the external IQA benchmarks.

Every row carries `label`, oriented so that higher means better quality, and
`label_source` describing the native scale. Correlations are invariant to
affine rescaling, so native scales are kept; only the direction is changed,
for CSIQ and LIVE, whose values are distortion scores (higher means worse).
These manifests deliberately do not use the `score` field: the training
loader validates `score` on the 1-5 scale, which these labels do not follow.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cotiqa.data import write_manifest


def _row(dataset, image, content_id, label, label_source):
    # Full relative path keeps ids unique: LIVE reuses img1.bmp in every folder.
    stem = str(Path(image).with_suffix("").as_posix()).removeprefix("eval/")
    return {"id": f"{dataset}/{stem}", "dataset": dataset, "split": "test",
            "image": image, "content_id": content_id,
            "label": float(label), "label_source": label_source}


def _csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def prepare_csiq(root: Path):
    # Values are DMOS in [0, 1] where higher means more distorted, confirmed by
    # monotonicity with distortion level in every type. Negate for quality.
    rows = []
    for line in (root / "eval/CSIQ/csiq_label.txt").read_text().splitlines():
        if not line.strip():
            continue
        name, value = line.split()
        if not (root / "eval/CSIQ/dst_imgs" / name).is_file():
            raise FileNotFoundError(name)
        rows.append(_row("csiq", f"eval/CSIQ/dst_imgs/{name}", name.split(".")[0],
                         -float(value), "CSIQ DMOS in [0,1], negated (higher = better)"))
    return rows


def prepare_live(root: Path):
    # Verified against readme.txt: dmos is concatenated as jp2k(227), jpeg(233),
    # wn(174), gblur(174), fastfading(174); orgs==1 marks reference copies.
    base = root / "eval/LIVEIQA_release2"
    dmos = loadmat(base / "dmos.mat")
    values = dmos["dmos"].ravel()
    orgs = dmos["orgs"].ravel()
    refs = [str(x[0]) for x in loadmat(base / "refnames_all.mat")["refnames_all"].ravel()]
    blocks = [("jp2k", 227), ("jpeg", 233), ("wn", 174), ("gblur", 174), ("fastfading", 174)]
    if len(values) != sum(n for _, n in blocks):
        raise ValueError("unexpected LIVE dmos length")
    rows, index = [], 0
    for folder, count in blocks:
        for k in range(1, count + 1):
            if orgs[index] == 0:
                image = f"eval/LIVEIQA_release2/{folder}/img{k}.bmp"
                if not (root / image).is_file():
                    raise FileNotFoundError(image)
                rows.append(_row("live", image, refs[index],
                                 -float(values[index]),
                                 "LIVE DMOS, negated (higher = better)"))
            index += 1
    return rows


def prepare_clive(root: Path):
    base = root / "eval/LIVEC"
    mos = loadmat(base / "Data/AllMOS_release.mat")["AllMOS_release"].ravel()
    names = [str(x[0]) for x in loadmat(base / "Data/AllImages_release.mat")["AllImages_release"].ravel()]
    if len(mos) != len(names):
        raise ValueError("CLIVE MOS and image lists differ in length")
    rows = []
    for name, value in zip(names, mos):
        # t1-t7 are the initial training examples in trainingImages/; exclude them.
        image = base / "Images" / name
        if not image.is_file():
            if (base / "Images/trainingImages" / name).is_file():
                continue
            raise FileNotFoundError(name)
        rows.append(_row("clive", f"eval/LIVEC/Images/{name}", name, float(value),
                         "CLIVE MOS in [0,100] (higher = better)"))
    return rows


def prepare_agiqa(root: Path):
    rows = []
    for item in _csv(root / "eval/agiqa3k/agiqa3k_labels.csv"):
        image = f"eval/agiqa3k/{item['name']}"
        if not (root / image).is_file():
            raise FileNotFoundError(image)
        rows.append(_row("agiqa3k", image, item["name"], float(item["mos_quality"]),
                         "AGIQA-3K mos_quality (higher = better)"))
    return rows


def prepare_flive(root: Path):
    rows = []
    for item in _csv(root / "eval/flive/FLIVE_Database/labels_image.csv"):
        image = f"eval/flive/FLIVE_Database/database/{item['name']}"
        if not (root / image).is_file():
            raise FileNotFoundError(image)
        rows.append(_row("flive", image, item["name"], float(item["mos"]),
                         "FLIVE image-level mos in [0,100] (higher = better)"))
    return rows


def prepare_spaq(root: Path):
    from openpyxl import load_workbook

    sheet = load_workbook(root / "eval/spaq/SPAQ/Annotations/MOS and Image attribute scores.xlsx",
                          read_only=True).active
    header, *body = list(sheet.iter_rows(values_only=True))
    if header[:2] != ("Image name", "MOS"):
        raise ValueError(f"unexpected SPAQ header: {header[:2]}")
    rows = []
    for name, mos, *_ in body:
        image = f"eval/spaq/SPAQ/TestImage/{name}"
        if not (root / image).is_file():
            raise FileNotFoundError(image)
        rows.append(_row("spaq", image, name, float(mos), "SPAQ MOS in [0,100] (higher = better)"))
    return rows


def prepare_pipal(root: Path):
    # Validation split only (Train_Label is per-reference Elo). Elo rating: higher
    # means better quality. Direction was checked against PSNR to each reference
    # (Spearman 0.39 on 200 images), a proxy check and not a substitute for the
    # PIPAL protocol.
    base = root / "eval/pipal/PIPAL"
    rows = []
    for line in (base / "val_label.txt").read_text().splitlines():
        if not line.strip():
            continue
        name, value = line.split(",")
        name = name.strip()
        image = f"eval/pipal/PIPAL/Val_Dist/{name}"
        if not (root / image).is_file():
            raise FileNotFoundError(image)
        rows.append(_row("pipal", image, name.split("_")[0], float(value),
                         "PIPAL Elo rating (higher = better)"))
    return rows


BUILDERS = {"csiq": prepare_csiq, "live": prepare_live, "clive": prepare_clive,
            "agiqa3k": prepare_agiqa, "flive": prepare_flive, "spaq": prepare_spaq, "pipal": prepare_pipal}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("datasets", nargs="*", default=list(BUILDERS))
    args = parser.parse_args()
    summary = {}
    for name in args.datasets:
        rows = BUILDERS[name](args.data_root)
        ids = [r["id"] for r in rows]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate ids in {name}")
        write_manifest(args.out_dir / f"eval_{name}.jsonl", rows)
        labels = np.array([r["label"] for r in rows])
        summary[name] = {"n": len(rows), "label_min": float(labels.min()),
                         "label_max": float(labels.max()),
                         "label_source": rows[0]["label_source"]}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
