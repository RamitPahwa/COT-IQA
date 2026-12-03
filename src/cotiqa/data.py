"""JSONL manifest dataset; no Transformers or CUDA dependency.

Use torch.utils.data.DataLoader with a VLM-specific collator implemented on the
GPU host. This dataset deliberately returns original RGB PIL images rather
than applying random crops, color changes, or ImageNet normalization.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps


def read_manifest(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    ids = set()
    with Path(path).open() as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            for field in ("id", "dataset", "image", "content_id", "split"):
                if not row.get(field):
                    raise ValueError(f"{path}:{line_number}: missing {field}")
            if row["id"] in ids:
                raise ValueError(f"duplicate id: {row['id']}")
            ids.add(row["id"])
            image = Path(row["image"])
            if image.is_absolute() or ".." in image.parts:
                raise ValueError("image paths must be relative to data_root")
            if row.get("score") is not None:
                score = float(row["score"])
                if not math.isfinite(score) or not 1 <= score <= 5:
                    raise ValueError(f"invalid canonical score for {row['id']}")
            rows.append(row)
    return rows


def write_manifest(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def audit_manifests(paths: list[str | Path], data_root: str | Path | None = None) -> dict:
    """Check labels, group leakage, duplicate IDs and optional image existence."""
    memberships: dict[str, str] = {}
    ids = set()
    counts: dict[str, int] = {}
    root = Path(data_root).resolve() if data_root is not None else None
    for path in paths:
        for row in read_manifest(path):
            if row["id"] in ids:
                raise ValueError(f"id occurs in multiple manifests: {row['id']}")
            ids.add(row["id"])
            # All variants of one reference/content must share a split.
            key = f"{row['dataset']}:{row['content_id']}"
            previous = memberships.setdefault(key, row["split"])
            if previous != row["split"]:
                raise ValueError(f"content leaks across splits: {key}")
            label = f"{row['dataset']}:{row['split']}"
            counts[label] = counts.get(label, 0) + 1
            if root is not None:
                full = (root / row["image"]).resolve()
                if not full.is_relative_to(root) or not full.is_file():
                    raise FileNotFoundError(full)
    return {"records": len(ids), "content_groups": len(memberships), "counts": counts}


class IQAManifestDataset:
    def __init__(self, manifest: str | Path, data_root: str | Path,
                 require_rationale: bool = False):
        self.rows = read_manifest(manifest)
        self.root = Path(data_root).resolve()
        if require_rationale:
            missing = [r["id"] for r in self.rows if not r.get("rationale")]
            if missing:
                raise ValueError(f"{len(missing)} records lack rationale; first: {missing[0]}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = dict(self.rows[index])
        path = (self.root / row["image"]).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("image resolves outside data_root")
        with Image.open(path) as original:
            image = ImageOps.exif_transpose(original).convert("RGB").copy()
        row["pil_image"] = image
        return row
