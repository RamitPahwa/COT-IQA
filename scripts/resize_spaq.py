"""Resize SPAQ test images to a 512-pixel short side (aspect kept, LANCZOS), the protocol used by Q-Align, DeQA-Score,
Q-Insight and VisualQuality-R1 for SPAQ. Writes data/eval/spaq512/... and data/manifests/eval_spaq512.jsonl (same ids/labels).
python scripts/resize_spaq.py"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
from PIL import Image
D = Path("data")

def work(row):
    src = D / row["image"]; rel = row["image"].replace("eval/spaq/", "eval/spaq512/", 1); dst = D / rel
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        im = Image.open(src).convert("RGB"); w, h = im.size; s = 512 / min(w, h)
        im.resize((round(w * s), round(h * s)), Image.LANCZOS).save(dst, quality=95)
    return {**row, "image": rel}

if __name__ == "__main__":
    rows = [json.loads(l) for l in open(D / "manifests/eval_spaq.jsonl") if l.strip()]
    with Pool(32) as p:
        out = p.map(work, rows, chunksize=64)
    with open(D / "manifests/eval_spaq512.jsonl", "w") as f:
        for r in out: f.write(json.dumps(r) + "\n")
    print(len(out))
