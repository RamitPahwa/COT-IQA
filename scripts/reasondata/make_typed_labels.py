"""Per-image distortion-family labels for the typed queries (train_arm.py --typed-queries), from verified Fable rationales.

Each observation's aspect maps to one of the typed families (TYPED_FAMILIES in train_arm.py); severity is the max over the
image's observations of that family (none = absent). Families the rationale does not mention are labelled absent.
Aspects that are not distortions (composition, other, occlusion, ...) are dropped.
python scripts/reasondata/make_typed_labels.py --manifest data/manifests/train_fable_koniq.jsonl --out data/manifests/typed_labels_koniq.json
"""
import argparse, collections, json

ASPECT_FAMILY = {"sharpness": "blur", "noise": "noise", "compression": "compression", "color": "color",
                 "exposure": "tone", "contrast": "tone", "geometry": "spatial", "environment": "environment"}
SEV = {"none": 0, "slight": 1, "moderate": 2, "strong": 3, "severe": 4, "extreme": 5}

p = argparse.ArgumentParser()
p.add_argument("--manifest", required=True, help="only these ids are labelled")
p.add_argument("--out", required=True)
p.add_argument("--records", default="dataset/records/pilot1k_v4.fable.verified.jsonl,dataset/records/gold.fable.verified.jsonl,dataset/records/full_v4.fable.verified.jsonl")
a = p.parse_args()
want = {json.loads(l)["id"] for l in open(a.manifest)}
labels, stats = {}, collections.Counter()
for path in a.records.split(","):
    for l in open(path):
        r = json.loads(l)
        if r["id"] not in want or r["id"] in labels or not r["verification"].get("pass"):
            continue
        sev = {}
        for o in r["rationale"].get("observations", []):
            fam = ASPECT_FAMILY.get(o.get("aspect"))
            if fam is not None:
                sev[fam] = max(sev.get(fam, 0), SEV.get(o.get("severity"), 0))
        labels[r["id"]] = {f: s for f, s in sev.items() if s > 0}
        stats.update(labels[r["id"]].keys())
json.dump(labels, open(a.out, "w"))
print(json.dumps({"images": len(labels), "of": len(want), "present_per_family": dict(stats)}))
