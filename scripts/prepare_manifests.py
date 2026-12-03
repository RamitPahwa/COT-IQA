#!/usr/bin/env python3
"""Prepare KonIQ, first-turn GR-IQA and KADID manifests from local metadata."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cotiqa.data import audit_manifests, read_manifest, write_manifest


def score_to_five(raw: float, low: float, high: float) -> float:
    if not high > low or not math.isfinite(raw) or not low <= raw <= high:
        raise ValueError(f"score {raw} outside declared [{low}, {high}]")
    return 1 + 4 * (raw - low) / (high - low)


def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def prepare_koniq(args):
    scores = csv_rows(args.scores)
    splits = csv_rows(args.splits)
    membership = {}
    aliases = {"train": "train", "training": "train", "val": "val",
               "validation": "val", "test": "test", "testing": "test"}
    for row in splits:
        name = Path(row[args.split_image_column]).name
        split = aliases[row[args.split_column].strip().lower()]
        if name in membership:
            raise ValueError(f"duplicate split membership: {name}")
        membership[name] = split
    outputs = {split: [] for split in ("train", "val", "test")}
    seen = set()
    for row in scores:
        name = Path(row[args.image_column]).name
        if name in seen:
            raise ValueError(f"duplicate score row: {name}")
        seen.add(name)
        if name not in membership:
            raise ValueError(f"no split membership for {name}")
        raw = float(row[args.mos_column])
        split = membership[name]
        outputs[split].append({
            "id": f"koniq10k/{name}", "dataset": "koniq10k",
            "image": str(Path(args.image_prefix) / name), "content_id": name,
            "split": split, "score": score_to_five(raw, args.score_min, args.score_max),
            "raw_score": raw, "raw_score_range": [args.score_min, args.score_max],
            "higher_is_better": True, "score_source": Path(args.scores).name,
            "score_column": args.mos_column,
            "mos_acr": float(row["MOS"]) if row.get("MOS") else None,
            "mos_zscore": float(row["MOS_zscore"]) if row.get("MOS_zscore") else None,
            "rationale": None,
        })
    if seen != set(membership):
        raise ValueError("score rows and split membership do not contain identical images")
    for split, rows in outputs.items():
        write_manifest(Path(args.out_dir) / f"koniq_{split}.jsonl", rows)
    print(json.dumps({split: len(rows) for split, rows in outputs.items()}, indent=2))


def first_thought(record):
    """Use the first global assistant turn, never later crop-conditioned turns."""
    messages = record.get("messages", [])
    if len(messages) < 2 or messages[0].get("role") != "user":
        return None
    images = record.get("images") or []
    first_image = images[0] if images else None
    if not isinstance(first_image, str) or "/crops/" in first_image.replace("\\", "/"):
        return None
    assistant = messages[1]
    if assistant.get("role") != "assistant" or not isinstance(assistant.get("content"), str):
        return None
    match = re.search(r"<think>(.*?)</think>", assistant["content"], flags=re.S)
    if not match:
        return None
    thought = match.group(1).strip()
    # Initial decision/action instructions concern a tool workflow omitted here.
    # Keep the preceding quality observations and recommendations only. Some
    # records are one long line, so cut at the phrase wherever it occurs.
    thought = re.split(r"Decision\s*(?:&|and)\s*Rationale\b", thought, maxsplit=1, flags=re.I)[0].strip()
    expected = ("Image Quality Summary", "Directions for Improvement", "Issues to Avoid")
    if any(header.lower() not in thought.lower() for header in expected):
        return None
    if re.search(r"<answer>|Decision\s*(?:&|and)\s*Rationale|\"tool\"\s*:", thought, re.I):
        return None
    return (Path(first_image).name, thought) if thought else None


def prepare_gr(args):
    # Source-train membership is the gate. Never infer membership from GR-IQA.
    train = read_manifest(args.train_manifest)
    if any(row["split"] != "train" for row in train):
        raise ValueError("GR-IQA join accepts only a source training manifest")
    by_name = {Path(row["image"]).name: row for row in train}
    if len(by_name) != len(train):
        raise ValueError("ambiguous original image basenames")
    with Path(args.gr_json).open() as handle:
        conversations = json.load(handle)
    chosen = {}
    skipped = 0
    for record in conversations:
        parsed = first_thought(record)
        if parsed is None:
            skipped += 1
            continue
        name, rationale = parsed
        if name not in by_name or name in chosen:
            skipped += 1
            continue
        row = dict(by_name[name])
        row["rationale"] = rationale
        row["rationale_source"] = "gr_iqa_first_global_turn"
        row["response"] = f"<think>{rationale}</think>\n<answer>{row['score']:.2f}</answer>"
        chosen[name] = row
    if not chosen:
        raise ValueError("No usable GR-IQA records; inspect the source schema before proceeding")
    write_manifest(args.out, list(chosen.values()))
    print(json.dumps({"unique_training_images": len(chosen), "skipped_records": skipped,
                      "source_train_without_rationale": len(train) - len(chosen)}, indent=2))


def prepare_kadid(args):
    output = []
    for row in csv_rows(args.labels):
        name = Path(row[args.image_column]).name
        match = re.fullmatch(r"(I\d+)_(\d+)_(\d+)\.png", name, flags=re.I)
        if match is None:
            raise ValueError(f"unexpected KADID distorted filename: {name}")
        raw = float(row[args.mos_column])
        # Official KADID dmos is [1, 5], HIGHER means BETTER. Do not invert.
        output.append({
            "id": f"kadid10k/{name}", "dataset": "kadid10k", "split": "test",
            "image": str(Path(args.image_prefix) / name),
            "content_id": match[1] + ".png", "score": score_to_five(raw, 1, 5),
            "raw_score": raw, "raw_score_range": [1, 5], "higher_is_better": True,
            "distortion_id": int(match[2]), "distortion_level": int(match[3]),
            "rationale": None,
        })
    write_manifest(args.out, output)
    print(json.dumps({"records": len(output), "content_groups": len({r['content_id'] for r in output})}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    koniq = commands.add_parser("koniq")
    koniq.add_argument("--scores", required=True)
    koniq.add_argument("--splits", required=True)
    koniq.add_argument("--image-prefix", default="koniq/1024x768")
    koniq.add_argument("--image-column", default="image_name")
    koniq.add_argument("--split-image-column", default="image_name")
    koniq.add_argument("--mos-column", default="MOS")
    koniq.add_argument("--split-column", default="set")
    koniq.add_argument("--score-min", type=float, required=True)
    koniq.add_argument("--score-max", type=float, required=True)
    koniq.add_argument("--out-dir", default="data/manifests")
    koniq.set_defaults(function=prepare_koniq)
    gr = commands.add_parser("gr")
    gr.add_argument("--gr-json", required=True)
    gr.add_argument("--train-manifest", required=True)
    gr.add_argument("--out", default="data/manifests/train_gr.jsonl")
    gr.set_defaults(function=prepare_gr)
    kadid = commands.add_parser("kadid")
    kadid.add_argument("--labels", required=True)
    kadid.add_argument("--image-prefix", default="kadid10k/images")
    kadid.add_argument("--image-column", default="dist_img")
    kadid.add_argument("--mos-column", default="dmos")
    kadid.add_argument("--out", default="data/manifests/kadid_test.jsonl")
    kadid.set_defaults(function=prepare_kadid)
    audit = commands.add_parser("audit")
    audit.add_argument("manifests", nargs="+")
    audit.add_argument("--data-root")
    audit.set_defaults(function=lambda args: print(json.dumps(
        audit_manifests(args.manifests, args.data_root), indent=2)))
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
