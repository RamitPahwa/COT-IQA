"""Re-render the prompt of existing tasks with another prompt file, keeping facts and hints (no manifest rebuild).

python -I scripts/reasondata/rerender_prompts.py --tasks dataset/tasks/pilot150.jsonl --prompt-id explain_v2 --out dataset/tasks/pilot150_v2.jsonl
"""
import argparse, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
p = argparse.ArgumentParser(); p.add_argument("--tasks", required=True); p.add_argument("--prompt-id", required=True); p.add_argument("--out", required=True); a = p.parse_args()
tmpl = open(ROOT / f"dataset/prompts/{a.prompt_id}.txt").read(); n = 0
with open(a.out, "w") as f:
    for l in open(a.tasks):
        if not l.strip(): continue
        t = json.loads(l); pr = t["prompt"]
        i = pr.index("Known facts about this image:\n") + len("Known facts about this image:\n"); j = pr.index("\n\nWrite a JSON object", i)
        t["prompt"] = tmpl.replace("{facts}", pr[i:j]); t["prompt_id"] = a.prompt_id; f.write(json.dumps(t, ensure_ascii=False) + "\n"); n += 1
print(json.dumps({"out": a.out, "tasks": n, "prompt_id": a.prompt_id}))
