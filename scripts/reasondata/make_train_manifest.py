"""Swap the GR-IQA rationales of a training manifest for the curated ones (dataset/records), same images and MOS.
Priority per image: Fable pilot (v4) > Fable gold > Qwen3-VL-8B floor; only verified (pass) records are used, and an
image with none keeps its GR-IQA text (counted). Rendered with render.render_rationale into the same three sections.
python scripts/reasondata/make_train_manifest.py --base data/manifests/train_gr.jsonl --out data/manifests/train_curated_koniq.jsonl"""
import argparse, collections, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from render import render_rationale

p = argparse.ArgumentParser()
p.add_argument("--base", required=True); p.add_argument("--out", required=True)
p.add_argument("--records", default="dataset/records/pilot1k_v4.fable.verified.jsonl,dataset/records/gold.fable.verified.jsonl,dataset/records/koniq_train.q8b.verified.jsonl")
a = p.parse_args()
best = {}
for k, path in enumerate(a.records.split(",")):
    for l in open(path):
        r = json.loads(l)
        if r["verification"].get("pass") and r["id"] not in best:
            best[r["id"]] = (Path(path).name, r["rationale"])
src = collections.Counter()
with open(a.out, "w") as f:
    for l in open(a.base):
        row = json.loads(l)
        if row["id"] in best:
            name, rat = best[row["id"]]; row["rationale"] = render_rationale(rat); row["rationale_source"] = name
            row["response"] = f"<think>{row['rationale']}</think>\n<answer>{row['score']:.2f}</answer>"
        else:
            name = "gr_iqa"
        src[name] += 1
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
print(dict(src))
