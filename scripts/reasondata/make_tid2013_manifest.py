"""Manifest for TID2013 (Ponomarenko et al. 2015): 25 references x 24 distortion types x 5 levels = 3,000 images, MOS 0-9.

Reads mos_with_names.txt ("<MOS> <file>" per line) from the extracted archive and writes rows in the project manifest format
(image paths relative to the data root). Distortion type and level come from the file name (i<ref>_<type>_<level>.bmp) through
scripts/reasondata/distortions.py when tasks are built.

python -I scripts/reasondata/make_tid2013_manifest.py --root data --out data/manifests/tid2013.jsonl
"""
import argparse, json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(); p.add_argument("--root", required=True); p.add_argument("--sub", default="eval/tid2013"); p.add_argument("--out", required=True)
    a = p.parse_args(); root = Path(a.root); base = root / a.sub
    mos_file = next((f for f in base.rglob("mos_with_names.txt")), None)
    if mos_file is None: raise SystemExit(f"mos_with_names.txt not found under {base}")
    dist_dir = next((d for d in base.rglob("*") if d.is_dir() and d.name.lower() == "distorted_images"), None)
    if dist_dir is None: raise SystemExit("distorted_images folder not found")
    files = {f.name.lower(): f for f in dist_dir.iterdir() if f.is_file()}
    n = missing = 0
    with open(a.out, "w") as out:
        for line in open(mos_file, encoding="utf-8", errors="replace"):
            parts = line.split()
            if len(parts) < 2: continue
            mos, name = float(parts[0]), parts[1]
            f = files.get(name.lower())
            if f is None: missing += 1; continue
            rel = f.relative_to(root).as_posix(); ref = name.split("_")[0].upper()
            row = {"id": f"tid2013/distorted_images/{f.name}", "dataset": "tid2013", "split": "test", "image": rel, "content_id": ref,
                   "label": mos, "raw_score_range": [0, 9], "higher_is_better": True, "label_source": "TID2013 MOS 0-9 (higher = better)"}
            out.write(json.dumps(row) + "\n"); n += 1
    print(json.dumps({"out": a.out, "rows": n, "missing_files": missing, "mos_file": str(mos_file), "distorted_dir": str(dist_dir)}))


if __name__ == "__main__":
    main()
