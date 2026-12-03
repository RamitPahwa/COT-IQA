"""Join the shards decode_adapter.py --shard I/N wrote into one file, in manifest order.

    python scripts/merge_shards.py runs/x/eval/koniq_test.reasoning.jsonl --world 4 --manifest data/manifests/koniq_test.jsonl

Reads <stem>.shard<r>of<N>.jsonl next to the output path and fails if a manifest id is missing or duplicated.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def join(merged: str, world: int, manifest: str, allow_missing: bool = False) -> None:
    out = Path(merged)
    if world == 1:  # decode_adapter.py --shard 0/1 already wrote the merged file
        print(f"one shard: {out} is already complete")
        return
    stem = out.name[: -len(".jsonl")]
    records = {}
    for rank in range(world):
        shard = out.parent / f"{stem}.shard{rank}of{world}.jsonl"
        for line in shard.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                if row["id"] in records:
                    raise SystemExit(f"duplicate id {row['id']} in {shard}")
                records[row["id"]] = line
    ids = [json.loads(line)["id"] for line in Path(manifest).read_text().splitlines() if line.strip()]
    lost = [i for i in ids if i not in records]
    if lost and not allow_missing:
        raise SystemExit(f"{len(lost)} manifest ids missing, e.g. {lost[:3]}")
    ids = [i for i in ids if i in records]
    out.write_text("".join(records[i] + "\n" for i in ids))
    print(f"joined {world} shards -> {out} ({len(ids)} rows, {len(lost)} absent)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("merged")
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--allow-missing", action="store_true")
    a = ap.parse_args()
    join(a.merged, a.world, a.manifest, a.allow_missing)
