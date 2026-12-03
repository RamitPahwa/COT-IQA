"""GRPO on a saliency-register SFT adapter: ranking reward, mean-baseline advantages, answer-weighted credit, data parallel.

Changes from train_grpo.py, each behind a flag so the ablation ladder (G1-G5) is one config each:
  * registers stay the SFT registers (no learned delta, no learned grader)
  * sampling at --temperature with no top-p, and log-probabilities at the same temperature, so the gradient is the
    gradient of the sampling distribution; every rank samples all its prompts' groups in one batched loop
  * advantage = reward - group mean (--std-norm restores the division by the group std); a group whose answers spread
    by less than --min-spread is skipped
  * reward = --w-acc * exp(-(pred - mos)^2 / 2 sigma^2) + --w-rank * pairwise concordance of the answer with the other
    images of the global batch (their mean sampled answers, gathered across ranks); an unparsed answer scores 0
  * policy-gradient term per answer: (1 - --answer-weight) * mean log-prob of every token
    + --answer-weight * mean log-prob of the <answer> span; k3 KL to the frozen SFT adapter at --beta
  * WORLD_SIZE > 1 (scripts/launch.sh): each rank takes --prompts images per step, gradients are summed
  * every --val-every steps (and at step 0): greedy decode of the first --val-n rows of --val-manifest, SRCC/PLCC
    logged, checkpoint saved

Saves <out>/step<N>/{adapter, heads.pt}; logs <out>/log.jsonl (rank 0).

python scripts/grpo/train_grpo2.py --adapter checkpoints/sft/curated_s17/epoch1 --out runs/grpo2/g3 --w-rank 1.0 --w-acc 0.3
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def answer_span(ids, marker):
    """Index of the first token of the last occurrence of `marker` in `ids`, or None."""
    for i in range(len(ids) - len(marker), -1, -1):
        if ids[i:i + len(marker)] == marker:
            return i
    return None


def concordance(pred, mos, others, min_gap=0.1):
    """Share of the other images (mos_b, mean answer_b) this answer orders as the labels do; ties count half."""
    pairs = [(y, p) for y, p in others if abs(y - mos) >= min_gap]
    if not pairs:
        return 0.5
    agree = [0.5 if pred == p else float((pred - p) * (mos - y) > 0) for y, p in pairs]
    return float(np.mean(agree))


def pair_margin_for(level, base, per_level):
    """The pair margin for a copy at KADID `level` (1..5 from degrade_images --variants v2, None for the old copies):
    `per_level` x level when --pair-level-margin is set and the level is known, else the fixed `base`."""
    if per_level <= 0 or level is None:
        return base
    return per_level * level


def pair_order(pred, partner, lower, margin):
    """Degraded-pair ordering: 1 if this answer sits on the right side of its partner's mean answer by more than
    `margin` (below it for the degraded copy, above it for the original), 0.5 within the margin or with no partner, else 0."""
    if partner is None:
        return 0.5
    gap = partner - pred if lower else pred - partner
    return 1.0 if gap > margin else (0.5 if gap >= -margin else 0.0)


def main():
    import torch
    import torch.distributed as dist
    from peft import PeftModel
    from PIL import Image
    from transformers import AutoProcessor

    from cotiqa.attention import load_full_base, load_qwen
    from cotiqa.data import read_manifest
    from cotiqa.evaluation import parse_output, plcc, srcc
    from cotiqa.vlm import attach_reader, deepstack_of, EOS_TOKEN, _positions, _register_step, _step, build_prompt, decode_batch, prefix_state, view_features, BlockCapture
    from decode_adapter import rebuild_input_register
    from train_arm import MAX_NEW, MODE_PROMPT, init_distributed, label_of, load_token_data, load_zoom_boxes, scale_mask, sum_across_ranks, zoom_box

    p = argparse.ArgumentParser()
    p.add_argument("--model", default=None, help="base checkpoint; default: the one the SFT adapter trained on (flags), else Qwen2.5-VL-7B")
    p.add_argument("--adapter", required=True, help="SFT run's epoch dir: adapter/ + heads.pt")
    p.add_argument("--manifest", default="data/manifests/train_gr.jsonl", help="prompt images with MOS")
    p.add_argument("--val-manifest", default="data/manifests/koniq_val.jsonl")
    p.add_argument("--val-tokens", default="data/features/musiq_tokens_koniq_val_L7.npz")
    p.add_argument("--train-tokens", default=None, help="token cache for the training prompts; default: the SFT run's --saliency-input "
                   "(a --musiq-train start needs the cache rebuilt by recache_musiq.py)")
    p.add_argument("--val-n", type=int, default=512); p.add_argument("--val-every", type=int, default=25)
    p.add_argument("--data-root", default="data"); p.add_argument("--out", required=True)
    p.add_argument("--attn", default="flash_attention_3", choices=["sdpa", "flash_attention_3"])
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--prompts", type=int, default=4, help="images per rank per step")
    p.add_argument("--group", type=int, default=8); p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-new", type=int, default=0, help="0 = the SFT decode limit")
    p.add_argument("--lr", type=float, default=1e-6); p.add_argument("--beta", type=float, default=0.04)
    p.add_argument("--sigma", type=float, default=0.35)
    p.add_argument("--sigma-end", type=float, default=None,
                   help="anneal the accuracy reward's sharpness k = 1/(2 sigma^2) linearly from --sigma to this value over "
                        "the run (a broad reward early, a sharp one once the group's answers converge); default: fixed")
    p.add_argument("--w-acc", type=float, default=1.0); p.add_argument("--w-rank", type=float, default=0.0)
    p.add_argument("--std-norm", action="store_true", help="divide advantages by the group std (the old behaviour)")
    p.add_argument("--min-spread", type=float, default=0.0, help="skip a group whose parsed answers span less than this")
    p.add_argument("--pair-manifest", default="", help="degrade_images.py manifest of degraded copies of train images: a share of "
                   "each step's prompts are original + copy pairs, rewarded for ordering the copy below its original")
    p.add_argument("--pair-tokens", default="", help="MUSIQ token cache of the copies (recache_musiq.py --pairs); starts that read "
                   "their registers from the image itself (vision Q-Former) need none")
    p.add_argument("--pair-frac", type=float, default=0.25, help="share of each step's prompts taken by pairs (2 prompts per pair)")
    p.add_argument("--w-pair", type=float, default=1.0, help="weight of the pair-ordering reward")
    p.add_argument("--pair-margin", type=float, default=0.05, help="score gap below which a pair counts as tied")
    p.add_argument("--pair-level-margin", type=float, default=0.0, help="when > 0 and the copy carries a KADID level (degrade_images "
                   "--variants v2), the tie margin is this x level (a mild copy need only sit a little below its original, a "
                   "severe one well below); copies without a level keep --pair-margin")
    p.add_argument("--answer-weight", type=float, default=0.0, help="share of the policy-gradient term on the <answer> span")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prompt-weights", default="", help="JSON {image id: weight} (scripts/grpo/prompt_weights.py): KonIQ prompts "
                   "are drawn with replacement in proportion to it instead of the fixed shuffled order")
    p.add_argument("--synth-records", default="", help="G5: verified Fable records; their synthetic images become prompts with exact rewards")
    p.add_argument("--synth-tokens", default="data/features/musiq_tokens_where_train_L7.npz")
    p.add_argument("--synth-holdout", default="data/manifests/where_test_synth_v1_regional.jsonl")
    p.add_argument("--synth-frac", type=float, default=0.5, help="share of each step's prompts that are synthetic")
    p.add_argument("--w-exact", type=float, default=1.0, help="weight of the type / region / severity terms on synthetic prompts")
    p.add_argument("--w-level", type=float, default=1.0, help="weight of the level-ordering score reward on synthetic prompts")
    p.add_argument("--teacher-eval-input", action="append", default=[]); p.add_argument("--saliency-eval-input", action="append", default=[])
    a = p.parse_args()

    rank, world = init_distributed()
    random.seed(a.seed); torch.manual_seed(a.seed + rank)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sampler = torch.Generator(device="cuda").manual_seed(a.seed * 1000 + rank)

    heads = torch.load(f"{a.adapter}/heads.pt", map_location="cuda", weights_only=False)
    flags = heads["flags"]
    a.model = a.model or flags.get("model") or "checkpoints/qwen2.5-vl-7b-instruct"
    processor = AutoProcessor.from_pretrained(a.model, min_pixels=3136, max_pixels=flags.get("max_pixels") or 1003520)
    tok = processor.tokenizer; eos = tok.convert_tokens_to_ids(EOS_TOKEN)
    model = load_qwen(a.model, a.attn).cuda()
    if (Path(a.adapter) / "base.safetensors").is_file():  # a --full-ft start: policy and reference share its base weights
        flags["full_base"] = str(Path(a.adapter) / "base.safetensors")
    load_full_base(model, a.adapter, flags)
    for prm in model.parameters():
        prm.requires_grad_(False)
    model = PeftModel.from_pretrained(model, f"{a.adapter}/adapter", adapter_name="policy", is_trainable=True)
    model.load_adapter(f"{a.adapter}/adapter", adapter_name="ref", is_trainable=False)
    model.set_adapter("policy")
    base = model.get_base_model(); emb = base.model.get_input_embeddings()
    from cotiqa.reader import CrossAttentionReader

    reader = CrossAttentionReader.from_heads(base, heads)  # an --xattn-layers start: frozen here, shared by policy and reference
    if reader is not None:
        reader.cuda().eval()
        for prm in reader.parameters():
            prm.requires_grad_(False)
        print(json.dumps({"xattn": reader.config(), "xattn_trainable": False}), flush=True)
    lora = [prm for n, prm in model.named_parameters() if "lora_" in n and ".policy." in n]
    for prm in lora:
        prm.requires_grad_(True)
    if world > 1:
        for prm in lora:
            dist.broadcast(prm.data, 0)
    scales = flags.get("scales", [1])
    if flags.get("zoom_boxes"):  # an SFT start trained with --zoom-boxes: rollouts show the same crop as a 4th image
        print(json.dumps({"zoom_boxes": flags["zoom_boxes"], "n": load_zoom_boxes(flags["zoom_boxes"], flags.get("zoom_crops", 1), flags.get("zoom_subject"), flags.get("zoom_atypical", False))}), flush=True)

    # a --qformer-vision start reads the VLM's own vision tokens of each prompt's image: no token cache
    vision = bool(flags.get("qformer_vision"))
    if vision and (flags.get("replace_visual") or a.synth_records):
        raise ValueError("--qformer-vision starts: --replace-visual and --synth-records are not supported")
    capture = (BlockCapture(base, flags["qformer_vision_block"], patches=bool(flags.get("qformer_vision_patches")))
               if vision and flags.get("qformer_vision_block") is not None else None)

    def frozen_register(tokens_path):
        reg, _ = rebuild_input_register(heads, a)
        reg.data = None if vision else load_token_data(tokens_path, None, "none", 0)
        reg.eval()
        for prm in reg.parameters():
            prm.requires_grad_(False)
        return reg

    reg = frozen_register(a.train_tokens or flags.get("saliency_input"))
    val_reg = frozen_register(a.val_tokens)
    rows = [r for r in read_manifest(a.manifest) if vision or r["id"] in reg.data["index"]]
    val_rows = [r for r in read_manifest(a.val_manifest) if vision or r["id"] in val_reg.data["index"]][: a.val_n]
    synth = []
    if a.synth_records:
        from cotiqa.grpo_exact import exact_reward, level_concordance, load_synthetic

        synth_cache = load_token_data(a.synth_tokens, None, "none", 0)
        reg.extra_data.append(synth_cache)
        holdout = {json.loads(line)["id"] for line in open(a.synth_holdout) if line.strip()} if a.synth_holdout else set()
        synth = load_synthetic(a.synth_records, a.data_root, synth_cache["index"], holdout)
        if rank == 0:
            print(json.dumps({"synthetic_prompts": len(synth), "holdout": len(holdout)}), flush=True)
    pairs = []
    if a.pair_manifest:  # degraded copies of train images; the copy's crop comes from its own image (detail) or the box file
        by_id = {r["id"]: r for r in rows}
        copies = [d for d in read_manifest(a.pair_manifest) if d["pair_of"] in by_id]
        if a.pair_tokens:
            pair_cache = load_token_data(a.pair_tokens, None, "none", 0)
            reg.extra_data.append(pair_cache)
            copies = [d for d in copies if d["id"] in pair_cache["index"]]
        pairs = [(by_id[d["pair_of"]], d) for d in copies]
        if rank == 0:
            print(json.dumps({"degraded_pairs": len(pairs)}), flush=True)
    weights = None
    if a.prompt_weights:
        table = json.loads(Path(a.prompt_weights).read_text())
        weights = [table.get(r["id"], 1.0) for r in rows]
    opt = torch.optim.AdamW(lora, lr=a.lr, weight_decay=0.0)
    max_new = a.max_new or MAX_NEW["reasoning"]
    marker = tok("<answer>", add_special_tokens=False).input_ids
    log = open(out / "log.jsonl", "a") if rank == 0 else None
    t0 = time.time()

    def prompt(row, register_module):
        image = Image.open(Path(a.data_root) / row["image"]).convert("RGB")
        inputs = build_prompt(processor, image, MODE_PROMPT["reasoning"], scales, crop_box=zoom_box(row["id"], image))
        with torch.no_grad():
            embeds, positions, image_embeds = prefix_state(base, inputs, "cuda")
            if vision:  # the register reads this prompt's visual tokens (block --qformer-vision-block with a capture)
                register_module.set_tokens(*view_features(image_embeds, inputs, capture))
            if reader is not None:  # the LM's own reading of the same block tokens rides on the prompt tensors
                attach_reader(embeds, positions, reader.make_context(image_embeds, inputs))
            r = register_module(row["id"]).detach()
        # the register module's own scoping (Q-Former token per query, --qformer-plus-select), as in SFT and decode
        return inputs, embeds, positions, r, scale_mask(r, embeds, inputs, base, "cuda", getattr(register_module, "assign", None))

    def group_logp(embeds, positions, r, mask, seqs):
        """(G, T) log-probs at --temperature of each answer (padded with EOS), prompt and registers computed once."""
        # the prompt prefill carries the DeepStack features exactly as the rollouts' prefill (latent_rollout) does; without
        # them a Qwen3-VL policy's log-probs came from a different network than the one that sampled the answers
        hid, past = _step(base, embeds, positions, None, deepstack=deepstack_of(base, positions, embeds))
        last = hid[:, -1:]
        pos = int(positions.max()) + 1
        st, past = _register_step(base, r, past, pos, embeds.dtype, None, mask)
        pos += st.shape[0]
        g, t = len(seqs), max(len(s) for s in seqs)
        ids = torch.tensor([s + [eos] * (t - len(s)) for s in seqs], device="cuda")
        past.batch_repeat_interleave(g)
        # right padding needs no mask: under causal attention a real token never sees the pads after it
        h, _ = _step(base, emb(ids), _positions(pos, t, "cuda").expand(3, g, t), past)
        logits = base.lm_head(torch.cat([last.expand(g, 1, -1), h[:, :-1]], 1)).float() / a.temperature
        logp = torch.log_softmax(logits, -1)
        entropy = -(logp.exp() * logp).sum(-1)
        return logp.gather(2, ids[:, :, None])[:, :, 0], entropy

    def gather_pairs(pairs):
        if world == 1:
            return pairs
        boxes = [None] * world
        dist.all_gather_object(boxes, pairs)
        return [x for box in boxes for x in box]

    def validate(step):
        mine = val_rows[rank::world]
        preds = []
        for lo in range(0, len(mine), 32):
            chunk = mine[lo:lo + 32]
            items = [prompt(row, val_reg)[1:] for row in chunk]
            preds += [parse_output(text, "reasoning") for text, *_ in decode_batch(base, tok, items, max_new)]
        pairs = gather_pairs([(label_of(row), pr) for row, pr in zip(mine, preds)])
        # every rank holds the same policy, and every rank saves it, so the eval steps after training (one
        # decode shard per rank) find the checkpoint on every pod
        d = out / f"step{step}"
        model.save_pretrained(d / "adapter", selected_adapters=["policy"])
        h2 = copy.deepcopy(heads); h2["flags"] = {**flags, "grpo": vars(a)}; torch.save(h2, d / "heads.pt")
        if rank != 0:
            return
        valid = [(y, q) for y, q in pairs if q is not None]
        y, q = np.array([v[0] for v in valid]), np.array([v[1] for v in valid])
        rec = {"step": step, "val_n": len(pairs), "val_valid": len(valid), "val_srcc": srcc(y, q), "val_plcc": plcc(y, q),
               "val_pred_std": float(q.std()), "val_label_std": float(y.std()), "min": round((time.time() - t0) / 60, 1)}
        log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)

    model.eval()
    validate(0)
    order = random.Random(a.seed).sample(range(len(rows)), len(rows))
    cursor = 0
    k_start = 1 / (2 * a.sigma ** 2)
    k_end = k_start if a.sigma_end is None else 1 / (2 * a.sigma_end ** 2)
    for step in range(1, a.steps + 1):
        k = k_start + (k_end - k_start) * (step - 1) / max(1, a.steps - 1)
        # the same global batch on every rank, split by rank
        total = a.prompts * world
        if weights is None and not synth and not pairs:
            batch = [rows[order[(cursor + i) % len(rows)]] for i in range(total)][rank::world]
            cursor += total
        else:  # G5 / weighted / paired sampling: the same draw on every rank (seeded by step), split by rank
            draw = random.Random(a.seed * 100003 + step)
            n_syn = round(a.synth_frac * total) if synth else 0
            n_pair = round(a.pair_frac * total / 2) if pairs else 0
            n_koniq = total - n_syn - 2 * n_pair
            koniq = draw.choices(rows, weights=weights, k=n_koniq) if weights else [rows[draw.randrange(len(rows))] for _ in range(n_koniq)]
            picked = koniq + [dict(s, synthetic=True) for s in draw.sample(synth, n_syn)]
            for key, (orig, copy_row) in enumerate(draw.sample(pairs, n_pair)):
                picked += [dict(orig, pair_key=key), dict(copy_row, degraded=True, pair_key=key)]
            draw.shuffle(picked)
            batch = picked[rank::world]
        prompts = [prompt(row, reg) for row in batch]
        samples = decode_batch(base, tok, [x[1:] for x in prompts], max_new, repeat=a.group, temperature=a.temperature,
                               generator=sampler)
        groups = [samples[i * a.group:(i + 1) * a.group] for i in range(len(batch))]
        answers = [[parse_output(text, "reasoning") for text, *_ in grp] for grp in groups]
        mean_answer = [float(np.mean([x for x in ans if x is not None])) if any(x is not None for x in ans) else None for ans in answers]
        everyone = gather_pairs([(label_of(row), m) for row, m in zip(batch, mean_answer)
                                 if m is not None and not row.get("synthetic") and not row.get("degraded")])
        pair_means = dict(gather_pairs([((row["pair_key"], bool(row.get("degraded"))), m) for row, m in zip(batch, mean_answer)
                                        if m is not None and "pair_key" in row])) if pairs else {}
        # the copy's KADID level (v2 copies), so the original's side of the pair uses the same margin as its copy
        pair_levels = dict(gather_pairs([(row["pair_key"], row.get("level")) for row in batch if row.get("degraded")])) if pairs else {}
        levels = gather_pairs([(row["level"], m) for row, m in zip(batch, mean_answer) if m is not None and row.get("synthetic")]) if synth else []

        opt.zero_grad(set_to_none=True)
        stats = {k: [] for k in ("reward", "acc", "rank", "valid", "len", "kl", "kl_answer", "entropy", "spread",
                                 "type", "region", "severity", "level", "pair", "pair_lo", "pair_hi")}  # pair_lo/hi: copies at level <= 2 / >= 4
        skipped = 0
        for (inputs, embeds, positions, r, mask), row, grp, ans in zip(prompts, batch, groups, answers):
            synthetic = row.get("synthetic", False)
            degraded = row.get("degraded", False)
            mos = None if synthetic or degraded else label_of(row)
            others = everyone  # its own entry has a label gap of 0, which concordance() ignores
            rewards = []
            for (text, *_), pred in zip(grp, ans):
                if pred is None:
                    rewards.append(0.0); stats["valid"].append(0.0); continue
                stats["valid"].append(1.0)
                if synthetic:  # G5: exact distortion terms + level ordering against the step's other synthetic images
                    exact, parts = exact_reward(text, row["grader"])
                    lv = level_concordance(pred, row["level"], levels)
                    rewards.append(a.w_exact * exact + a.w_level * lv)
                    stats["type"].append(parts["type"]); stats["region"].append(parts["region"])
                    stats["severity"].append(parts["severity"]); stats["level"].append(lv)
                    continue
                if degraded:  # no label: only its order against its original's mean answer
                    margin = pair_margin_for(row.get("level"), a.pair_margin, a.pair_level_margin)
                    po = pair_order(pred, pair_means.get((row["pair_key"], False)), True, margin)
                    rewards.append(a.w_pair * po); stats["pair"].append(po)
                    if row.get("level") is not None:
                        stats["pair_lo" if row["level"] <= 2 else "pair_hi" if row["level"] >= 4 else "pair"].append(po)
                    continue
                acc = float(np.exp(-k * (pred - mos) ** 2))
                rk = concordance(pred, mos, others) if a.w_rank else 0.0
                margin = pair_margin_for(pair_levels.get(row.get("pair_key")), a.pair_margin, a.pair_level_margin)
                po = pair_order(pred, pair_means.get((row["pair_key"], True)), False, margin) if "pair_key" in row else None
                rewards.append(a.w_acc * acc + a.w_rank * rk + (a.w_pair * po if po is not None else 0.0))
                stats["acc"].append(acc); stats["rank"].append(rk)
                if po is not None:
                    stats["pair"].append(po)
            parsed = [x for x in ans if x is not None]
            spread = (max(parsed) - min(parsed)) if parsed else 0.0
            stats["spread"].append(spread); stats["reward"] += rewards; stats["len"] += [count for _, count, _, _ in grp]
            R = torch.tensor(rewards)
            if float(R.std()) < 1e-6 or (not synthetic and not degraded and len(parsed) == len(ans) and spread < a.min_spread):
                skipped += 1
                continue
            A = R - R.mean()
            if a.std_norm:
                A = A / (R.std() + 1e-4)
            seqs = [ids + [eos] for *_, ids in grp]
            model.set_adapter("ref")
            with torch.no_grad():
                lp_ref, _ = group_logp(embeds, positions, r, mask, seqs)
            model.set_adapter("policy")
            for prm in lora:
                prm.requires_grad_(True)
            lp, entropy = group_logp(embeds, positions, r, mask, seqs)
            lengths = torch.tensor([len(s) for s in seqs], device="cuda")
            valid = (torch.arange(lp.shape[1], device="cuda")[None] < lengths[:, None]).float()
            span = torch.zeros_like(valid)
            for i, s in enumerate(seqs):
                start = answer_span(s, marker)
                if start is not None:
                    span[i, start:len(s)] = 1.0
            mean_all = (lp * valid).sum(1) / valid.sum(1)
            mean_ans = (lp * span).sum(1) / span.sum(1).clamp_min(1.0)
            has_span = (span.sum(1) > 0).float()
            pg_logp = (1 - a.answer_weight * has_span) * mean_all + a.answer_weight * has_span * mean_ans
            d = lp_ref - lp
            k3_tok = torch.exp(d) - d - 1
            k3 = (k3_tok * valid).sum(1) / valid.sum(1)
            loss = (-(A.cuda() * pg_logp) + a.beta * k3).sum() / (a.group * a.prompts * world)
            loss.backward()
            stats["kl"] += k3.tolist()
            stats["kl_answer"] += ((k3_tok * span).sum(1) / span.sum(1).clamp_min(1.0)).tolist()
            stats["entropy"] += ((entropy.detach() * valid).sum(1) / valid.sum(1)).tolist()
        for prm in lora:
            if prm.grad is None:
                prm.grad = torch.zeros_like(prm)
        if world > 1:
            sum_across_ranks([prm.grad for prm in lora])
        torch.nn.utils.clip_grad_norm_(lora, 1.0)
        opt.step()
        summary = torch.tensor([float(np.sum(stats[k])) for k in stats] + [float(len(stats[k])) for k in stats] + [skipped, len(batch)],
                               device="cuda")
        if world > 1:
            sum_across_ranks([summary])
        if rank == 0:
            n = len(stats)
            rec = {"step": step, "k": round(k, 3), "min": round((time.time() - t0) / 60, 1), "skipped": int(summary[2 * n]), "groups": int(summary[2 * n + 1]),
                   **{k: round(float(summary[i] / max(summary[n + i], 1.0)), 4) for i, k in enumerate(stats)}}
            log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)
        if step % a.val_every == 0 or step == a.steps:
            validate(step)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
