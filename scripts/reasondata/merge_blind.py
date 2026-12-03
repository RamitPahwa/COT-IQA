"""Join the blind pass into the explain records: verification.blind_score_1_5 and blind_distortion per id, so
verify_rationale.py can report the generator's unaided error and the type-agreement of its blind guess.

python -I scripts/reasondata/merge_blind.py --explain dataset/records/kadid_all.explain.jsonl --blind dataset/records/kadid_all.blind.jsonl --out dataset/records/kadid_all.merged.jsonl
"""
import argparse, json
p = argparse.ArgumentParser(); p.add_argument("--explain", required=True); p.add_argument("--blind", required=True); p.add_argument("--out", required=True); a = p.parse_args()
blind = {}
for l in open(a.blind):
    if not l.strip(): continue
    r = json.loads(l)
    if r.get("failed") or not r.get("blind"): continue
    blind[r["id"]] = r["blind"]
n = m = 0
with open(a.out, "w") as f:
    for l in open(a.explain):
        if not l.strip(): continue
        r = json.loads(l); n += 1
        b = blind.get(r["id"])
        v = r.setdefault("verification", {}) or {}
        if b:
            v["blind_score_1_5"] = b.get("score"); v["blind_distortion"] = b.get("distortion_type_name"); m += 1
        r["verification"] = v; f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(json.dumps({"explain_records": n, "with_blind": m, "out": a.out}))
