"""Run direct or reasoning IQA evaluation over manifests, then summarize.

run:       python scripts/evaluate_iqa.py run --model checkpoints/qwen2.5-vl-7b-instruct \
               --manifest data/manifests/eval_csiq.jsonl --mode direct --out-dir runs/eval
summarize: python scripts/evaluate_iqa.py summarize runs/eval/*.jsonl --out runs/eval/summary.json

Predictions are written one JSON object per example and resumed by id. Outputs
that fail strict parsing are kept as invalid (pred null) and counted in
coverage; they are never replaced with a guess. No mapping is fitted on test
data, and checkpoint choice must use KonIQ validation only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cotiqa.data import read_manifest
from cotiqa.evaluation import coverage, grouped_bootstrap, parse_output, paired_valid

PROMPTS = {
    "direct": ("Rate the overall visual quality of this image on a scale from 1 (bad) to 5 "
               "(excellent). Reply with only the number."),
    "reasoning": ("Assess the visual quality of this image. Inside <think></think>, write three "
                  "sections: 'Image Quality Summary', 'Directions for Improvement' and 'Issues to "
                  "Avoid'. After the closing </think>, give one overall score from 1 to 5 inside "
                  "<answer></answer>, for example <answer>3.5</answer>."),
}
MAX_NEW_TOKENS = {"direct": 16, "reasoning": 1536}
DEFAULT_BATCH = {"direct": 32, "reasoning": 8}


def label_of(row: dict) -> float:
    return float(row["label"] if "label" in row else row["score"])


def load_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open() as handle:
        return {json.loads(line)["id"] for line in handle if line.strip()}


def run(args):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(args.model, min_pixels=3136, max_pixels=200704)
    processor.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).eval()

    message = [{"role": "user", "content": [{"type": "image"},
                                            {"type": "text", "text": PROMPTS[args.mode]}]}]
    prompt = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
    batch_size = args.batch_size or DEFAULT_BATCH[args.mode]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shard_index, shard_count = args.shard
    for manifest in args.manifest:
        rows = read_manifest(manifest)[shard_index::shard_count]
        if args.limit:
            rows = rows[:args.limit]
        name = Path(manifest).stem
        suffix = f".shard{shard_index}of{shard_count}" if shard_count > 1 else ""
        out_path = out_dir / f"{name}.{args.mode}{suffix}.jsonl"
        done = load_done(out_path)
        todo = [r for r in rows if r["id"] not in done]
        print(f"{name} [{args.mode}]: {len(done)} done, {len(todo)} to run", flush=True)
        started = time.time()
        with out_path.open("a") as handle:
            for start in range(0, len(todo), batch_size):
                chunk = todo[start:start + batch_size]
                images = [Image.open(Path(args.data_root) / r["image"]).convert("RGB") for r in chunk]
                inputs = processor(text=[prompt] * len(chunk), images=images, padding=True,
                                   return_tensors="pt").to("cuda")
                with torch.inference_mode():
                    generated = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS[args.mode],
                                               do_sample=False, use_cache=True)
                generated = generated[:, inputs["input_ids"].shape[1]:]
                for row, ids in zip(chunk, generated):
                    count = int((ids != processor.tokenizer.pad_token_id).sum())
                    text = processor.tokenizer.decode(ids, skip_special_tokens=True)
                    pred = parse_output(text, args.mode)
                    record = {"id": row["id"], "dataset": row["dataset"],
                              "content_id": row["content_id"], "label": label_of(row),
                              "mode": args.mode, "raw_output": text, "pred": pred,
                              "generated_tokens": count,
                              "truncated": count >= MAX_NEW_TOKENS[args.mode]}
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
        print(f"{name} [{args.mode}]: finished in {time.time() - started:.0f}s", flush=True)


def summarize(args):
    by_dataset: dict[tuple[str, str], list[dict]] = {}
    for path in args.predictions:
        for line in Path(path).read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                by_dataset.setdefault((record["dataset"], record["mode"]), []).append(record)
    summary = {}
    for (dataset, mode), records in sorted(by_dataset.items()):
        ids = [r["id"] for r in records]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate ids in {dataset}/{mode}")
        preds = [r["pred"] for r in records]
        labels = [r["label"] for r in records]
        groups = [str(r["content_id"]) for r in records]
        y, p, g = paired_valid(labels, preds, groups)
        entry = {"coverage": coverage(preds),
                 "truncated": sum(r["truncated"] for r in records),
                 "metrics": None}
        if len(y) >= 2:
            entry["metrics"] = grouped_bootstrap(y, p, g, n_boot=args.n_boot, seed=args.seed)
        summary[f"{dataset}/{mode}"] = entry
    text = json.dumps(summary, indent=2)
    if args.out:
        Path(args.out).write_text(text)
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run")
    run_p.add_argument("--model", required=True)
    run_p.add_argument("--adapter", default=None)
    run_p.add_argument("--manifest", nargs="+", required=True)
    run_p.add_argument("--mode", choices=sorted(PROMPTS), required=True)
    run_p.add_argument("--data-root", default="data")
    run_p.add_argument("--out-dir", required=True)
    run_p.add_argument("--batch-size", type=int, default=None)
    run_p.add_argument("--limit", type=int, default=0,
                       help="debug only: first N rows per manifest")
    run_p.add_argument("--shard", type=lambda s: tuple(int(x) for x in s.split("/")), default=(0, 1),
                       help="INDEX/COUNT: run every COUNT-th row starting at INDEX (one GPU each)")
    run_p.set_defaults(func=run)

    sum_p = sub.add_parser("summarize")
    sum_p.add_argument("predictions", nargs="+")
    sum_p.add_argument("--out", default=None)
    sum_p.add_argument("--n-boot", type=int, default=1000)
    sum_p.add_argument("--seed", type=int, default=17)
    sum_p.set_defaults(func=summarize)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
