"""Train one arm of the latent/register pilot on one GPU, then decode the eval sets.

arm baseline  cross entropy on the response only
arm latent    Q-Tacit style: latent steps fed back as inputs, each step trained to
              reconstruct one visual token from a random ROI (MSE, weight 0.1)
arm register  SPARE style: one trainable register after the prompt, aligned to a frozen
              teacher feature by 1 - cos (weight 2.0), dropped at inference. v2 flags:
              --target-norm whiten (PCA-whitened targets, no mean-vector floor),
              --head frozen (random projection, so only the LM can lower the loss),
              --reg-visible (response attends to the register; kept at inference)
any arm       --answer-aux mos: readout loss, MSE from the hidden state at the last <answer>
              token (the state that predicts the score's first token) to the z-scored MOS,
              weighted by --lambda-answer. Targets the readout rather than the prefix.
saliency      --lambda-where > 0: where loss on the saliency maps. For every image with a distortion
registers     visibility target (--where-maps, 6 x 8 grids), the --where-scale map (softmax over that
              scale's MUSIQ tokens) is pooled onto the grid by patch-cell membership and pulled to the
              target with lambda_where * KL(target || pooled map). Images of --where-manifest carry a
              target but no MOS/response: they form their own where-only mini-batch at every optimizer
              step (one pass over the manifest per epoch, no token dropout) and skip the response loss.
              Off by default.

python scripts/train_arm.py --arm register --features data/features/reiqa_train.npz \
    --out-dir runs/arm_register_s17 --eval data/manifests/koniq_val.jsonl:direct \
    --eval data/manifests/koniq_test.jsonl:reasoning
"""
from __future__ import annotations

import argparse
import json
import math
import os
import collections
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from cotiqa.data import read_manifest
from cotiqa.evaluation import parse_output
from cotiqa import vlm as _vlm
from cotiqa.vlm import (DIRECT_PROMPT, EOS_TOKEN, REASONING_PROMPT, BlockCapture, atypical_box, attach_reader, build_prompt, build_text_prompt, detail_box, detail_boxes,
                        generate_greedy, generate_greedy_batch, image_token_ranges, packed_response_loss, prefix_state,
                        prefix_state_text, prefix_states, register_mask, register_state, response_loss, view_features,
                        vision_tokens)

MODE_PROMPT = {"direct": DIRECT_PROMPT, "reasoning": REASONING_PROMPT}
MAX_NEW = {"direct": 16, "reasoning": 1536}
DEFAULT_LAMBDA = {"baseline": 0.0, "latent": 0.1, "register": 2.0}


def sample_roi(grid_thw, rng: random.Random):
    """Random rectangular ROI in the merged (2x2) token grid; returns shuffled token indices."""
    _, h, w = [int(v) for v in grid_thw]
    mh, mw = h // 2, w // 2
    area = rng.uniform(0.1, 0.4) * mh * mw
    ratio = rng.uniform(0.5, 2.0)
    bh = min(max(round(math.sqrt(area * ratio)), 1), mh)
    bw = min(max(round(math.sqrt(area / ratio)), 1), mw)
    r0 = rng.randint(0, mh - bh)
    c0 = rng.randint(0, mw - bw)
    idx = [(r0 + i) * mw + (c0 + j) for i in range(bh) for j in range(bw)]
    rng.shuffle(idx)
    return idx


# Qwen2.5-VL (gate/up/down, merger.mlp) and Qwen3-VL (linear_fc1/2 in the blocks, the merger and the DeepStack mergers)
VISION_LORA_TARGETS = (r".*visual\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.(gate_proj|up_proj|down_proj|linear_fc1|linear_fc2))"
                       r"|.*visual\.merger\.(mlp\.(0|2)|linear_fc1|linear_fc2)|.*visual\.deepstack_merger_list\.\d+\.(linear_fc1|linear_fc2)")


def load_model(model_path: str, lora_rank: int, lora_alpha: int, max_pixels: int = 200704, attn: str = "sdpa",
               vision_lora=False, vision_rank=16, vision_grad_ckpt=True):
    """LoRA on the LM's attention projections; with vision_lora also on every vision block's attention (qkv, proj) and
    MLP (gate/up/down) and on the patch merger's two linears (DeQA-Score's ablation: training the encoder is worth
    ~+0.05 SRCC on KonIQ). The vision blocks run with gradient checkpointing then, since
    ~4,800 patches x 32 blocks of activations do not fit beside the LM on a 40 GB card."""
    import functools, torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor

    from cotiqa.attention import load_qwen

    processor = AutoProcessor.from_pretrained(model_path, min_pixels=3136, max_pixels=max_pixels)
    model = load_qwen(model_path, attn).cuda()
    for param in model.parameters():
        param.requires_grad_(False)
    targets = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj)"
    if vision_lora:
        targets = targets + "|" + VISION_LORA_TARGETS
    config = LoraConfig(r=lora_rank, lora_alpha=lora_alpha, lora_dropout=0.0, target_modules=targets)
    if vision_lora and vision_rank != lora_rank:
        config.rank_pattern = {VISION_LORA_TARGETS: vision_rank}
    peft_model = get_peft_model(model, config)
    base = peft_model.get_base_model()
    if vision_lora and vision_grad_ckpt:
        ckpt = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)
        for blk in base.model.visual.blocks:
            blk.gradient_checkpointing = True
            blk._gradient_checkpointing_func = ckpt
    return processor, peft_model, base


def prefetched(items, prepare, threads: int, depth: int = 8):
    """Yield prepare(item) for every item, in order, computing up to `depth` items ahead on `threads` threads.

    threads == 0 runs prepare inline (the original loop). Each thread uses its own processor (see `prepare`),
    since a fast tokenizer must not be called from two threads at once.
    """
    items = list(items)
    if threads <= 0:
        yield from (prepare(item) for item in items)
        return
    with ThreadPoolExecutor(max_workers=threads) as pool:
        queue = collections.deque(pool.submit(prepare, item) for item in items[:depth])
        upcoming = len(queue)
        while queue:
            result = queue.popleft().result()
            if upcoming < len(items):
                queue.append(pool.submit(prepare, items[upcoming]))
                upcoming += 1
            yield result


def init_distributed():
    """(rank, world) from RANK / WORLD_SIZE (scripts/launch.sh sets them, one GPU per process); NCCL group when world > 1."""
    import os

    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world == 1:
        return 0, 1
    import torch.distributed as dist

    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    dist.init_process_group("nccl")
    return dist.get_rank(), world


class ShardedFullFT:
    """--full-ft: every base weight of Qwen (LM, vision tower, merger, embeddings, LM head) trains beside the LoRA and
    the heads. bf16 weights cannot take updates of lr ~1e-5, so each weight steps an fp32 master copy; the masters and
    their AdamW moments are split across ranks (ZeRO-1: each rank owns whole tensors, balanced by size), so a 4-GPU
    job holds a quarter of the 12 bytes per weight. Each rank's bf16 gradient is summed onto the owner in fp32, the
    owner steps, and the new bf16 weight is broadcast back."""

    def __init__(self, named, lr, weight_decay, rank, world):
        import torch

        self.names = [n for n, _ in named]
        self.params = [p for _, p in named]
        self.rank, self.world = rank, world
        loads = [0] * world
        order = sorted(range(len(self.params)), key=lambda i: (-self.params[i].numel(), i))
        owner = [0] * len(self.params)
        for i in order:
            r = min(range(world), key=lambda k: (loads[k], k))
            owner[i] = r
            loads[r] += self.params[i].numel()
        self.owner = owner
        self.mine = [i for i in range(len(self.params)) if owner[i] == rank]
        self.master = {i: self.params[i].detach().float().clone() for i in self.mine}
        self.opt = torch.optim.AdamW(list(self.master.values()) or [torch.zeros(1, device="cuda", requires_grad=True)],
                                     lr=lr, weight_decay=weight_decay)

    def reduce_grads(self):
        """Sum every rank's gradient onto its owner (fp32); returns the squared norm of this rank's owned share."""
        import torch
        import torch.distributed as dist

        sq = torch.zeros((), device="cuda", dtype=torch.float32)
        for i, p in enumerate(self.params):
            g = p.grad.float() if p.grad is not None else torch.zeros(p.shape, device="cuda", dtype=torch.float32)
            p.grad = None
            if self.world > 1:
                dist.reduce(g, dst=self.owner[i])
            if self.owner[i] == self.rank:
                self.master[i].grad = g
                sq += g.pow(2).sum()
            else:
                del g
        return sq

    def step(self, scale):
        import torch
        import torch.distributed as dist

        for i in self.mine:
            self.master[i].grad.mul_(scale)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for i, p in enumerate(self.params):
                if self.owner[i] == self.rank:
                    p.copy_(self.master[i])
                if self.world > 1:
                    dist.broadcast(p.data, src=self.owner[i])


def full_base_state(base):
    """The base weights (LoRA layers stripped) in the plain Qwen2_5_VL naming, for base.safetensors."""
    return {n.replace(".base_layer.", "."): p.detach().contiguous()
            for n, p in base.named_parameters() if "lora_" not in n}


def add_reader_args(parser):
    """--xattn-*: the cross-attention reader (cotiqa.reader) beside the Q-Former registers."""
    parser.add_argument("--xattn-layers", default=None, help="comma list of LM decoder layers that get a gated cross-attention block reading the merged block --xattn-block vision tokens of every view (Qwen3-VL-8B: 9,18,27; Qwen2.5-VL-7B: 7,14,21); unset = no reader")
    parser.add_argument("--xattn-block", type=int, default=None, help="vision block the reader reads (default: --qformer-vision-block)")
    parser.add_argument("--xattn-view-dropout", type=float, default=0.1, help="probability of hiding a whole view from the reader during training")
    parser.add_argument("--xattn-ffn", type=int, default=2, help="reader FFN hidden width as a multiple of the LM width")


def build_reader(args, base, n_views, device, capture=None):
    """The CrossAttentionReader --xattn-layers asks for, installed on `base` (hooks + vlm.ACTIVE_READER), float32 on
    `device`; None when the flag is unset. `capture` = the Q-Former's BlockCapture when it reads the same block."""
    if not getattr(args, "xattn_layers", None):
        return None
    from cotiqa.reader import CrossAttentionReader

    block = args.xattn_block if args.xattn_block is not None else args.qformer_vision_block
    if block is None:
        raise ValueError("--xattn-layers needs --xattn-block (or --qformer-vision-block)")
    reader = CrossAttentionReader(base.config.text_config.hidden_size, base.config.text_config.num_attention_heads,
                                  base.model.visual.config.hidden_size, [int(x) for x in str(args.xattn_layers).split(",")],
                                  n_views=n_views, ffn_mult=args.xattn_ffn, view_dropout=args.xattn_view_dropout).to(device)
    reader.install(base, block, capture if (capture is not None and block == args.qformer_vision_block) else None)
    return reader


def sum_across_ranks(tensors):
    """All-reduce (sum) a list of same-device tensors in one call per dtype, in place."""
    import torch.distributed as dist
    from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

    by_dtype = collections.defaultdict(list)
    for t in tensors:
        by_dtype[t.dtype].append(t)
    for group in by_dtype.values():
        flat = _flatten_dense_tensors(group)
        dist.all_reduce(flat)
        for t, reduced in zip(group, _unflatten_dense_tensors(flat, group)):
            t.copy_(reduced)


def write_profile(out_dir, profile, args):
    """Per-example CPU wait and GPU time, and per-step where/optimizer time, from --profile-steps."""
    n, k = max(1, profile["examples"]), max(1, profile["steps"])
    import os

    report = {"loader_threads": args.loader_threads, "attn": args.attn, "world": int(os.environ.get("WORLD_SIZE", "1")),
              "examples": profile["examples"],
              "steps": profile["steps"], "wait_ms_per_example": 1000 * profile["wait_s"] / n,
              "gpu_ms_per_example": 1000 * profile["example_s"] / n, "step_ms": 1000 * profile["step_s"] / k,
              "examples_per_s": profile["examples"] / (profile["wait_s"] + profile["example_s"] + profile["step_s"])}
    (out_dir / "profile.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


# Same-scene ranking (--rank-weight): damaged copies of a training photo made on the fly, three strengths per kind.
# Within one kind the order original > strength 1 > 2 > 3 is known; across kinds it is not, so the loss uses chains.
# --damage-set v1 (default) is the PIL set below; v2 is cotiqa.damage's 17 KADIS-faithful kinds at KADID levels.
DAMAGE_KINDS = ["blur", "noise", "jpeg", "brighten", "darken", "contrast", "desaturate", "blocks"]
DamageConfig = collections.namedtuple("DamageConfig", "kinds levels fn")


def damage_config(args):
    """The damage kinds, the strengths of each chain (best first after the original) and the copy function for
    --damage-set / --rank-levels: v1 = DAMAGE_KINDS at strengths 1..3 (damage below), v2 = cotiqa.damage at KADID levels
    1, 3, 5 unless --rank-levels says otherwise."""
    from cotiqa import damage as shared

    if args.damage_set == "v2":
        levels = tuple(int(x) for x in args.rank_levels.split(",")) if args.rank_levels else (1, 3, 5)
        bad = [lv for lv in levels if lv not in shared.LEVELS_V2]
        if bad:
            raise ValueError(f"--rank-levels {bad} outside {shared.LEVELS_V2}")
        return DamageConfig(list(shared.KINDS_V2), levels, shared.damage)
    levels = tuple(int(x) for x in args.rank_levels.split(",")) if args.rank_levels else (1, 2, 3)
    bad = [lv for lv in levels if lv not in (1, 2, 3)]
    if bad:
        raise ValueError(f"--damage-set v1 has strengths 1..3 only, not {bad}")
    return DamageConfig(list(DAMAGE_KINDS), levels, damage)


def damage(image, kind, level, rng):
    """`image` (PIL RGB) with one kind of damage at strength level 1..3; `rng` (random.Random) fixes the random parts."""
    import io
    import numpy as np
    from PIL import Image, ImageEnhance, ImageFilter
    k = level - 1
    if kind == "blur":
        return image.filter(ImageFilter.GaussianBlur([1.2, 2.5, 5.0][k]))
    if kind == "noise":
        a = np.asarray(image, dtype=np.float32)
        a = a + np.random.default_rng(rng.randrange(1 << 30)).normal(0, [8, 18, 35][k], a.shape)
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if kind == "jpeg":
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=[35, 15, 6][k])
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if kind == "brighten":
        return ImageEnhance.Brightness(image).enhance([1.4, 1.8, 2.3][k])
    if kind == "darken":
        return ImageEnhance.Brightness(image).enhance([0.65, 0.45, 0.3][k])
    if kind == "contrast":
        return ImageEnhance.Contrast(image).enhance([0.6, 0.4, 0.25][k])
    if kind == "desaturate":
        return ImageEnhance.Color(image).enhance([0.5, 0.25, 0.0][k])
    if kind == "blocks":
        out = image.copy()
        w, h = out.size
        side = max(8, w // 16)
        for _ in range([3, 7, 14][k]):
            x, y = rng.randrange(0, w - side), rng.randrange(0, h - side)
            out.paste(tuple(rng.randrange(256) for _ in range(3)), (x, y, x + side, y + side))
        return out
    raise ValueError(kind)


def sup_contrast(emb, labels, n_local, offset, tau):
    """Supervised InfoNCE (SupCon) over the step's damage copies, gathered from every rank. `emb` (N, d) unit vectors,
    `labels` (N,) long: damage class (kind x strength) >= 0, -1 = an original photo (a negative only), -2 = padding.
    Anchors are this rank's rows offset .. offset + n_local with a label >= 0 and at least one positive (the same
    class on another photo); every other real row is in the denominator, so the same photo under another damage is
    a hard negative. Returns (mean loss over anchors or None, anchor count)."""
    sim = emb[offset:offset + n_local] @ emb.T / tau
    idx = torch.arange(emb.shape[0], device=emb.device)
    self_mask = idx[None, :] == (idx[offset:offset + n_local])[:, None]
    valid = (labels >= -1)[None, :] & ~self_mask
    pos = (labels[offset:offset + n_local, None] == labels[None, :]) & valid & (labels[offset:offset + n_local, None] >= 0)
    has = pos.any(1)
    if not bool(has.any()):
        return None, 0
    log_prob = sim - torch.logsumexp(sim.masked_fill(~valid, float("-inf")), 1, keepdim=True)
    per = -(log_prob * pos).sum(1) / pos.sum(1).clamp(min=1)
    return per[has].mean(), int(has.sum())


def gather_rows(local, pad_value, world):
    """(all ranks' rows concatenated, this rank's offset): rows are padded to the largest rank's count, other ranks'
    rows carry no gradient, this rank's keep theirs."""
    import torch.distributed as dist

    if world == 1:
        return local, 0
    n = torch.tensor([local.shape[0]], device=local.device)
    sizes = [torch.zeros_like(n) for _ in range(world)]
    dist.all_gather(sizes, n)
    top = int(max(int(v) for v in sizes))
    padded = torch.full((top,) + tuple(local.shape[1:]), pad_value, dtype=local.dtype, device=local.device)
    padded[:local.shape[0]] = local.detach()
    parts = [torch.empty_like(padded) for _ in range(world)]
    dist.all_gather(parts, padded)
    rank = dist.get_rank()
    parts[rank] = torch.cat([local, padded[local.shape[0]:]]) if local.shape[0] < top else local
    return torch.cat(parts), rank * top


def list_mle(scores):
    """Plackett-Luce negative log-likelihood of `scores` (1-D, best first) being in this order."""
    rev = torch.flip(scores, [0])
    tail = torch.flip(torch.logcumsumexp(rev, 0), [0])  # logsumexp(scores[i:]) for each i
    return (tail - scores)[:-1].sum()


def soft_bins(mos, se, edges):
    """Probability of each grade bin under N(mos, se): the soft target of the grade head."""
    cdf = 0.5 * (1 + torch.erf((edges - mos) / (se * math.sqrt(2))))
    p = cdf[1:] - cdf[:-1]
    return p / p.sum().clamp_min(1e-8)


def label_of(row):
    return float(row["label"] if "label" in row else row["score"])


def features_signature(path):
    """Size and modification time of a feature cache; whitening stats are only reused for the same file."""
    st = Path(path).stat()
    return f"{st.st_size}:{int(st.st_mtime)}"


def normalize_targets(feats, mode, dim, cache_path=None, source=None):
    """Center (and PCA-whiten to `dim` unit-variance components), then L2-normalize.

    Raw teacher features are post-ReLU and share one large mean direction, so cosine to
    the training-mean vector is already high; whitening removes that floor. The stats come
    from an eigendecomposition of the feature covariance and are cached at `cache_path`,
    so repeated runs do not redo it. `source` (see features_signature) is stored with the stats;
    a cached file written for a different version of the features is recomputed, not reused.
    """
    stats = {}
    feats = feats.astype(np.float64)
    if mode in ("center", "whiten"):
        cached = None
        if cache_path and Path(cache_path).exists():
            cached = np.load(cache_path)
            if source is not None and ("source" not in cached.files or str(cached["source"]) != source):
                print(json.dumps({"stale_whitening_stats": str(cache_path), "recomputed": True}), flush=True)
                cached = None
        if cached is not None:
            stats = {k: cached[k] for k in cached.files if k != "source"}
        else:
            mu = feats.mean(0, keepdims=True)
            stats["mean"] = mu.astype(np.float32)
            if mode == "whiten":
                centered = feats - mu
                evals, evecs = np.linalg.eigh(centered.T @ centered / (len(centered) - 1))
                top = np.argsort(evals)[::-1][:min(dim, len(evals))]
                stats["proj"] = (evecs[:, top] / np.sqrt(evals[top])).astype(np.float32)
            if cache_path:
                np.savez(cache_path, **stats, **({"source": np.array(source)} if source is not None else {}))
        feats = feats - stats["mean"]
        if mode == "whiten":
            feats = feats @ stats["proj"]
    feats = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8)
    return feats.astype(np.float32), stats


def apply_target_stats(feats, stats):
    """Center/whiten `feats` with stats fitted elsewhere (shared space across scales), then L2-normalize."""
    feats = feats.astype(np.float64)
    if "mean" in stats:
        feats = feats - stats["mean"]
    if "proj" in stats:
        feats = feats @ stats["proj"]
    feats = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8)
    return feats.astype(np.float32)


def mean_vector_floor(feats):
    """Aux loss reached by predicting the training-mean target for every image."""
    mu = feats.mean(0)
    if np.linalg.norm(mu) < 1e-6:
        return 1.0
    return float(1.0 - np.mean(feats @ mu / (np.linalg.norm(feats, axis=1) * np.linalg.norm(mu))))


def answer_position(ids, marker):
    """Index of the last token of the final `marker` occurrence; its state predicts the score's first token."""
    for i in range(len(ids) - len(marker), -1, -1):
        if ids[i:i + len(marker)] == marker:
            return i + len(marker) - 1
    return None


class TeacherRegister(torch.nn.Module):
    """Oracle registers: register k = base_k + MLP_k(standardised teacher feature k of this image).

    The teacher is fed as INPUT instead of being distilled into a learned register, so the response
    gets its information at every layer. It is the upper bound of what a teacher-aligned register
    could deliver with a perfect readout, and it needs the teacher at test time. The MLP output
    starts at zero, so the run begins as plain learned registers.
    """

    def __init__(self, dims, hidden, stats, init, width=512):
        super().__init__()
        self.dims = [int(d) for d in dims]
        self.base = torch.nn.Parameter(init.clone().float())
        self.mlps = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(d, width), torch.nn.GELU(),
                                                             torch.nn.Linear(width, hidden)) for d in self.dims])
        for mlp in self.mlps:
            torch.nn.init.zeros_(mlp[2].weight)
            torch.nn.init.zeros_(mlp[2].bias)
        for k, (mu, sd) in enumerate(stats):
            self.register_buffer(f"mu{k}", torch.tensor(mu, dtype=torch.float32))
            self.register_buffer(f"sd{k}", torch.tensor(sd, dtype=torch.float32))
        self.feats = []  # one {image id: vector} per scale; the train maps, swapped for eval

    def forward(self, image_id):
        rows = []
        for k, mlp in enumerate(self.mlps):
            x = torch.tensor(self.feats[k][image_id], dtype=torch.float32, device=self.base.device)
            rows.append(mlp((x - getattr(self, f"mu{k}")) / getattr(self, f"sd{k}")))
        return self.base + torch.stack(rows)

    def load_eval(self, stem, specs, control, seed):
        """Swap in the teacher maps of eval manifest `stem` from STEM=PATH,... specs; False if none given."""
        for spec in specs:
            name, paths = spec.split("=", 1)
            if name == stem:
                self.feats = [load_feature_map(p, control, seed + 100 + k) for k, p in enumerate(paths.split(","))]
                return True
        return False


def load_feature_map(path, control, seed):
    cache = np.load(path)
    feats = cache["features"].astype(np.float32)
    if control == "shuffle":
        feats = feats[np.random.RandomState(seed).permutation(len(feats))]
    return dict(zip(map(str, cache["ids"]), feats))


def build_teacher_register(args, scales, hidden, device, init):
    files = args.teacher_input if len(args.teacher_input) > 1 else args.teacher_input * len(scales)
    if len(files) != len(scales):
        raise ValueError("give one --teacher-input per scale, or a single one shared by every scale")
    maps, stats = [], []
    for k, path in enumerate(files):
        raw = np.load(path)["features"].astype(np.float32)
        stats.append((raw.mean(0), raw.std(0) + 1e-6))
        maps.append(load_feature_map(path, args.teacher_control, args.seed + k))
    reg = TeacherRegister([mu.shape[0] for mu, _ in stats], hidden, stats, init).to(device)
    reg.feats = maps
    return reg


class SaliencyRegister(torch.nn.Module):
    """Learnable where-to-look registers over the frozen teacher's patch grid.

    A scorer gives every MUSIQ token a score; a softmax within one scale is that scale's saliency map;
    the map pools the scale's tokens into one vector; register k = base_k + MLP_k(pooled_k). With a CLS
    cache the teacher's CLS token is one more, global register. Scorer and MLPs train end to end with
    the LM loss (and the answer-state loss), so 'where to look' is learned from quality alone. Needs the
    teacher's tokens at test time. The MLP outputs start at zero, so the run begins as plain registers.
    """

    def __init__(self, hidden, init, dim, scale_map, shared=True, cls=False, width=128, mlp_width=512,
                 tau=1.0, dropout=0.0, score=False, depth=1, select=0, grid=None, fuse_rest=False):
        super().__init__()
        self.scale_map = [int(s) for s in scale_map]
        self.cls, self.tau, self.dropout = cls, tau, dropout
        # select > 0 (--saliency-select): the `select` highest-scoring tokens of each scale become registers of their
        # own instead of one pooled register per scale (rows interleaved by scale, see forward)
        self.select = select
        # fuse_rest (--saliency-fuse-rest, EViT): with select, each scale also gets one register for the tokens it did not
        # select, their softmax(score)-weighted mean, so the information of the discarded tokens is not lost
        self.fuse_rest = fuse_rest
        # grid (--saliency-grid): one (rows, cols) per scale; each cell of a scale's patch grid becomes a register, the
        # weighted mean of its tokens with self-attentive-pooling weights exp(sigmoid(score)) (Chen et al. 2022)
        self.grid = [tuple(g) for g in grid] if grid else None
        self.cells_cache = {}
        n_reg = len(self.scale_map) + (1 if cls else 0)
        self.base = torch.nn.Parameter(init.clone().float()[:1].repeat(n_reg, 1))
        def scorer():  # depth hidden layers of `width` (depth 1 = the original Linear-GELU-Linear, same state keys)
            layers = [torch.nn.Linear(dim, width), torch.nn.GELU()]
            for _ in range(depth - 1):
                layers += [torch.nn.Linear(width, width), torch.nn.GELU()]
            return torch.nn.Sequential(*layers, torch.nn.Linear(width, 1))
        self.scorers = torch.nn.ModuleList([scorer() for _ in range(1 if shared else len(self.scale_map))])
        self.mlps = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(dim, mlp_width), torch.nn.GELU(),
                                                             torch.nn.Linear(mlp_width, hidden)) for _ in range(n_reg)])
        for mlp in self.mlps:
            torch.nn.init.zeros_(mlp[2].weight)
            torch.nn.init.zeros_(mlp[2].bias)
        # --score-weight: one linear head per scale reads the MLP hidden layer of that scale's register (the
        # representation the LM also reads) and predicts the z-scored MOS directly, no LM in the path
        self.score_heads = torch.nn.ModuleList([torch.nn.Linear(mlp_width, 1) for _ in self.scale_map]) if score else None
        self.last_hidden = None
        for name in ("mu", "sd", "cmu", "csd"):
            self.register_buffer(name, torch.ones(dim) if name.endswith("sd") else torch.zeros(dim))
        self.data = None  # token cache of the current manifest (train, swapped for eval); not saved
        self.extra_data = []  # further token caches (the where-only manifest), looked up after self.data
        self.last_maps = None
        self._init_online()

    def _init_online(self):
        """The --musiq-train fields, off by default: the trainable MUSIQ (kept out of the submodules), the images computed online, their zoom boxes."""
        self._online = None
        self.online_images = {}
        self.online_boxes = {}
        self.online_max_pixels = 1003520
        self._shared_tokens = None  # (image id, standardized_tokens result) set by CompositeRegister for one forward

    def lookup(self, image_id):
        """(token cache, row index) of an image: the current cache first, then the extra caches."""
        for d in [self.data] + self.extra_data:
            if image_id in d["index"]:
                return d, d["index"][image_id]
        raise KeyError(image_id)

    def standardized_tokens(self, image_id):
        """(tokens, scale ids, mask) of an image, standardised: the cache's tokens, or under --musiq-train the trainable
        MUSIQ's for the images computed online (the cache still gives the layout)."""
        if self._shared_tokens is not None and self._shared_tokens[0] == image_id:
            return self._shared_tokens[1]
        d, i = self.lookup(image_id)
        dev = self.base.device
        if self._online is not None and self.training and image_id in self.online_images:
            from PIL import Image

            from cotiqa.musiq_online import image_tokens

            image = Image.open(self.online_images[image_id]).convert("RGB")
            tokens = image_tokens(self._online[0], image, self.online_boxes.get(image_id), self.online_max_pixels)
            if tokens.shape[0] != d["tokens"][i].shape[0]:
                raise RuntimeError(f"online MUSIQ gave {tokens.shape[0]} tokens for {image_id}, the cache {d['tokens'][i].shape[0]}")
            x = (tokens.float() - self.mu) / self.sd
        else:
            x = (d["tokens"][i].to(dev).float() - self.mu) / self.sd
        return x, d["scale"][i].to(dev).long(), d["mask"][i].to(dev)

    def forward(self, image_id):
        d, i = self.lookup(image_id)
        dev = self.base.device
        x, scale, mask = self.standardized_tokens(image_id)
        if self.training and self.dropout > 0:
            mask = mask & (torch.rand(mask.shape, device=dev) > self.dropout)
        rows, maps, hiddens = [], [], []
        for k, s in enumerate(self.scale_map):
            score = self.scorers[k if len(self.scorers) > 1 else 0](x).squeeze(-1) / self.tau
            keep = (scale == s) & mask
            w = torch.softmax(score.masked_fill(~keep, -1e4), dim=0) * keep
            mlp = self.mlps[k]
            h = mlp[1](mlp[0](w @ x))
            rows.append(mlp[2](h))
            hiddens.append(h)
            maps.append(w)
        if self.cls:
            c = (torch.tensor(d["cls"][i], dtype=torch.float32, device=dev) - self.cmu) / self.csd
            rows.append(self.mlps[len(self.scale_map)](c))
        self.last_maps = maps
        self.last_hidden = hiddens
        self.last_tokens = (image_id, x, scale, mask)
        if self.select:
            return self.selected_rows(x, scale, mask)
        if self.grid:
            return self.grid_rows(d, i, x, scale, mask)
        return self.base + torch.stack(rows)

    def grid_rows(self, d, i, x, scale, mask):
        """--saliency-grid: per scale, the tokens of each grid cell pooled with weights exp(sigmoid(score)) (bounded in
        [1, e], so a cell's mean never collapses to one token), each cell mean through its scale's MLP. Rows are
        scale-major (all cells of scale 0, then scale 1, ...); REGISTER_VIEWS gives the attention mask their views."""
        out = []
        for k, s in enumerate(self.scale_map):
            key = (self.last_tokens[0], k)  # image ids are unique across manifests
            if key not in self.cells_cache:
                cells = token_cells(np.asarray(d["scale"][i]), np.asarray(d["mask"][i]), d["hse"][i], s, grid=self.grid[k])
                self.cells_cache[key] = torch.from_numpy(cells).to(x.device)
            cells = self.cells_cache[key]
            n_cells = self.grid[k][0] * self.grid[k][1]
            keep = (cells >= 0) & mask
            score = self.scorers[k if len(self.scorers) > 1 else 0](x).squeeze(-1) / self.tau
            w = torch.exp(torch.sigmoid(score)) * keep
            idx = cells.clamp_min(0)
            num = torch.zeros(n_cells, x.shape[1], device=x.device).index_add_(0, idx, w[:, None] * x)
            den = torch.zeros(n_cells, device=x.device).index_add_(0, idx, w)
            out.append(self.base[k] + self.mlps[k](num / den.clamp_min(1e-6)[:, None]))
        return torch.cat(out, 0)

    def selected_rows(self, x, scale, mask):
        """--saliency-select: the top `select` tokens of each scale, each through its scale's MLP and weighted by its
        renormalised saliency (mean weight 1, so the scorer keeps a gradient). Row r holds token r // S of scale
        r % S, so register_mask(..., n_scoped=all) scopes every row to its scale's image. With fuse_rest one more row
        per scale follows (row count*S + k for scale k): the softmax-weighted mean of the scale's unselected tokens."""
        per_scale, fused = [], []
        for k, s in enumerate(self.scale_map):
            score = self.scorers[k if len(self.scorers) > 1 else 0](x).squeeze(-1) / self.tau
            keep = (scale == s) & mask
            score = score.masked_fill(~keep, -1e4)
            top = torch.topk(score, min(self.select, int(keep.sum()))).indices
            weight = torch.softmax(score[top], dim=0) * len(top)
            per_scale.append(self.base[k] + self.mlps[k](x[top]) * weight[:, None])
            if self.fuse_rest:
                rest = keep.clone()
                rest[top] = False
                w = torch.softmax(score.masked_fill(~rest, -1e4), dim=0) * rest
                fused.append(self.base[k] + self.mlps[k](w @ x))
        count = min(len(r) for r in per_scale)
        rows = torch.stack([r[:count] for r in per_scale], dim=1).reshape(-1, self.base.shape[1])
        return torch.cat([rows, torch.stack(fused)], 0) if self.fuse_rest else rows

    def consistency_loss(self, margin, mode="both"):
        """--lambda-consistency: per-location quality across scales, for the image of the last forward.

        A token's quality is its scale's score head on its own MLP hidden state (the pathway the registers carry).
        Tokens are matched across scales by their WHERE_GRID cell. With the native scale's cells detached: a cell bad
        at native (below the image's mean by half a std) is penalised for scoring above native + margin at a coarser
        scale, and a good cell (above the mean by half a std) for scoring below native - margin. mode "good_only"
        keeps only the second hinge (downscaling cannot create damage, but it can hide it).
        """
        image_id, x, scale, mask = self.last_tokens
        d, i = self.lookup(image_id)
        native = max(self.scale_map)
        cell_q = {}
        for k, s in enumerate(self.scale_map):
            cells = torch.as_tensor(token_cells(d["scale"][i].numpy(), d["mask"][i].numpy(), d["hse"][i], s), device=x.device)
            keep = (cells >= 0) & mask
            q = self.score_heads[k](self.mlps[k][1](self.mlps[k][0](x[keep]))).squeeze(-1)
            n_cells = WHERE_GRID[0] * WHERE_GRID[1]
            total = torch.zeros(n_cells, device=x.device).index_add(0, cells[keep], q)
            count = torch.zeros(n_cells, device=x.device).index_add(0, cells[keep], torch.ones_like(q))
            cell_q[s] = (total / count.clamp_min(1.0), count > 0)
        qn, seen_n = cell_q[native]
        qn = qn.detach()
        mean, std = qn[seen_n].mean(), qn[seen_n].std()
        losses = []
        for s, (qc, seen_c) in cell_q.items():
            if s == native:
                continue
            both = seen_n & seen_c
            bad, good = both & (qn < mean - 0.5 * std), both & (qn > mean + 0.5 * std)
            if bad.any() and mode == "both":  # "good_only" drops it: downscaling can hide real damage (noise, fine blur)
                losses.append(torch.relu(qc[bad] - qn[bad] - margin).mean())
            if good.any():
                losses.append(torch.relu(qn[good] - qc[good] - margin).mean())
        return torch.stack(losses).mean() if losses else x.new_zeros(())

    def score_pred(self):
        """(n_scales,) z-scored MOS predicted from each scale's register pathway, for the image of the last forward."""
        return torch.cat([head(self.last_hidden[k]) for k, head in enumerate(self.score_heads)])

    def load_eval(self, stem, specs, control, seed):
        """Swap in the token cache of eval manifest `stem` from STEM=TOKENS_NPZ[,CLS_NPZ] specs; False if none."""
        for spec in specs:
            name, paths = spec.split("=", 1)
            if name == stem:
                parts = paths.split(",")
                self.data = load_token_data(parts[0], parts[1] if len(parts) > 1 else None, control, seed + 100)
                return True
        return False


ATTR_FAMILIES = ["blur", "noise", "compression", "color", "tone", "spatial", "environment"]
ATTR_SYNTH_FAMILY = {"blur": "blur", "noise": "noise", "compression": "compression", "transmission": "compression",
                     "color": "color", "tone": "tone", "spatial": "spatial", "environment": "environment"}
ATTR_ASPECT_FAMILY = {"sharpness": "blur", "noise": "noise", "compression": "compression", "color": "color",
                      "exposure": "tone", "contrast": "tone", "geometry": "spatial", "environment": "environment"}
ATTR_SEVERITY = {"none": 0, "slight": 1, "mild": 1, "moderate": 2, "strong": 3, "severe": 4, "extreme": 5}
ATTR_LEVELS = 6  # severity classes: none, slight, moderate, strong, severe, extreme
ATTR_SEV_WORDS = ["none", "slight", "moderate", "strong", "severe", "extreme"]  # LM words for the severity classes
# coarse location vocabulary read off the rationale's "(location)" phrase; the LM word each class is embedded as
ATTR_LOC = ["whole", "sky", "background", "foreground", "edges", "local"]
ATTR_LOC_WORDS = {"whole": "overall", "sky": "sky", "background": "background", "foreground": "foreground",
                  "edges": "edges", "local": "region"}
_ATTR_LOC_RE = re.compile(r"(?:^|[.;\n]\s*)([a-z][a-z /_-]{2,30}):\s*(none|slight|mild|moderate|strong|severe|extreme)\s*\(([^)]*)\)",
                          re.I)
_LOC_RULES = [
    ("whole", ("entire", "overall", "whole", "throughout", "across the", "the image", "the scene", "the frame", "framing",
               "the photo", "the picture", "tone", "color", "colour", "palette", "lighting", "exposure", "composition")),
    ("sky", ("sky", "top", "upper")),
    ("background", ("background", "backdrop", "distant", "far")),
    ("foreground", ("foreground", "subject", "main", "face", "closest", "near")),
    ("edges", ("edge", "corner", "border", "left", "right", "bottom", "lower", "side", "periphery")),
]


def attr_loc_from_phrase(phrase):
    """Index into ATTR_LOC for a rationale location phrase; anything not matched is 'local' (a named object/region)."""
    p = (phrase or "").lower()
    for name, keys in _LOC_RULES:
        if any(k in p for k in keys):
            return ATTR_LOC.index(name)
    return ATTR_LOC.index("local")


def attr_loc_labels_from_text(text):
    """{family: ATTR_LOC index} for every family the rationale names as present with a location phrase."""
    out = {}
    for m in _ATTR_LOC_RE.finditer(text or ""):
        fam = ATTR_ASPECT_FAMILY.get(m.group(1).strip().lower())
        sev = ATTR_SEVERITY.get(m.group(2).lower(), 0)
        if fam is not None and sev > 0 and fam not in out:
            out[fam] = attr_loc_from_phrase(m.group(3))
    return out
_ATTR_RE = re.compile(r"(?:^|[.;\n]\s*)([a-z][a-z /_-]{2,30}):\s*(none|slight|mild|moderate|strong|severe|extreme)\s*\(",
                      re.IGNORECASE)


def attr_labels_from_text(text):
    """{family: severity 1..5} read off a rendered curated rationale ('aspect: severity (location); ...').

    The aspect vocabulary is the curated schema's (sharpness, noise, compression, color, exposure, contrast, geometry,
    environment); composition and other non-distortion aspects are ignored. A family the text never names is absent.
    """
    out = {}
    for m in _ATTR_RE.finditer(text or ""):
        fam = ATTR_ASPECT_FAMILY.get(m.group(1).strip().lower())
        sev = ATTR_SEVERITY.get(m.group(2).lower(), 0)
        if fam is not None and sev > 0:
            out[fam] = max(out.get(fam, 0), sev)
    return out


# KonIQ++ columns (share of raters who flagged the defect) -> the attribute families they speak for
ATTR_HUMAN_FAMILIES = {"blur": ("blur",), "artifacts": ("noise", "compression"), "contrast": ("tone",), "colors": ("color",)}


def load_attr_human(path):
    """{image file name: {KonIQ++ column: share of raters who flagged it}} from koniq++database.csv."""
    import csv
    with open(path, newline="") as f:
        return {r["filename"]: {c: float(r[c]) for c in ATTR_HUMAN_FAMILIES} for r in csv.DictReader(f)}


def attr_labels_with_humans(labels, flags, drop_below, add_above):
    """Rationale labels corrected by what KonIQ++ raters saw: a family fewer than drop_below of them flagged is
    removed (the rationale invented it); one at least add_above of them flagged but the rationale missed is added
    as slight. Families KonIQ++ does not cover (spatial, environment) keep the rationale's label."""
    out = dict(labels)
    for col, fams in ATTR_HUMAN_FAMILIES.items():
        share = flags[col]
        for fam in fams:
            if share < drop_below:
                out.pop(fam, None)
        if share >= add_above and not any(f in out for f in fams):
            out[fams[0]] = 1
    return out


def attr_labels_from_synth(row, leaf_family):
    """{family: level 1..5} of a synthetic row: its family (every leaf of a mixture) at its level; pristine = {}."""
    level = int(row.get("level") or 0)
    if level <= 0 or row.get("leaf") in (None, "none"):
        return {}
    fams = set()
    fam = ATTR_SYNTH_FAMILY.get(str(row.get("family")))
    if fam:
        fams.add(fam)
    for leaf in str(row.get("leaf", "")).split("+"):
        f = ATTR_SYNTH_FAMILY.get(leaf_family.get(leaf.strip(), ""))
        if f:
            fams.add(f)
    return {f: min(5, level) for f in fams}


def load_leaf_family():
    """leaf id -> family from the taxonomy module (empty if unavailable)."""
    try:
        from reasondata.taxonomy import LEAVES
        return {leaf.id: leaf.family for leaf in LEAVES}
    except Exception:
        return {}


class QFormerRegister(SaliencyRegister):
    """Q-Former pooling:
    the saliency registers with the scorer, softmax, weighted sum and per-scale MLPs replaced by Q-Former pooling.

    Still one register per scale, scoped to its view. Scale k has one general query (and, with blur=True, a blur
    query; with attrs=True, one query per distortion family in ATTR_FAMILIES; plus `free` unsupervised queries);
    `layers` blocks of (self-attention among all queries of all scales, cross-attention of scale k's queries to scale k's
    MUSIQ tokens ONLY, FFN) pool the scale, so every register is built from its own resolution while the scales
    exchange context through the self-attention. By default scale k's query outputs are concatenated and one linear
    layer (shared, zero-initialised, as in BLIP-2) maps them to the LM width: register k = base_k + W [g_k ; ...].
    token_per_query=True instead gives EVERY query its own LM token: base_j + W q_j (set 2: attribute x scale tokens).
    Heads read the query outputs directly (no LM in the path): score_heads predict the z-scored MOS from g_k
    (--score-weight), blur_heads predict blur severity from the blur query, pres_heads / sev_heads predict each
    family's presence and severity (none..extreme) from its query. Query layout per scale: [general, (blur),
    attr_0..attr_6, free...]. Lookup, eval caches and the shuffle control are SaliencyRegister's. last_maps[k] is
    scale k's general-query cross-attention map over all T tokens (zero outside scale k), with grad, so
    --lambda-where on a bare QFormerRegister supervises it.
    """

    def __init__(self, hidden, init, dim, scale_map, layers=2, heads=6, dropout=0.0, blur=False, kv_dim=None,
                 attrs=False, free=0, token_per_query=False, legible=False, loc=False, aes=False):
        torch.nn.Module.__init__(self)
        self._init_online()
        nn = torch.nn
        self.legible, self.n_loc = bool(legible), (len(ATTR_LOC) if loc else 0)
        if self.legible and not (attrs and token_per_query):
            raise ValueError("legible registers need attribute queries with one token per query")
        kv = dim if kv_dim is None else kv_dim  # width of the tokens the cross-attention reads (its K/V projections start there)
        self.scale_map = [int(s) for s in scale_map]
        self.dropout, self.cls, self.blur, self.tau = dropout, False, blur, 1.0
        self.blur_idx = 1 if blur else None
        self.attr_off = 1 + (1 if blur else 0)
        self.n_attr = len(ATTR_FAMILIES) if attrs else 0
        self.n_free = int(free)
        self.per_scale = self.attr_off + self.n_attr + self.n_free  # queries per scale
        self.token_per_query = bool(token_per_query)
        n_scales = len(self.scale_map)
        n_tok = n_scales * self.per_scale if self.token_per_query else n_scales
        # image view each LM token is scoped to (register_mask `assign`)
        self.assign = ([k for k in range(n_scales) for _ in range(self.per_scale)] if self.token_per_query
                       else list(range(n_scales)))
        self.queries = nn.Parameter(torch.randn(n_scales, self.per_scale, dim) * 0.02)
        self.blocks = nn.ModuleList([nn.ModuleDict({
            "ln_s": nn.LayerNorm(dim), "self": nn.MultiheadAttention(dim, heads, batch_first=True),
            "ln_q": nn.LayerNorm(dim), "ln_kv": nn.LayerNorm(kv),
            "cross": nn.MultiheadAttention(dim, heads, batch_first=True, kdim=kv, vdim=kv),
            "ln_f": nn.LayerNorm(dim),
            "ffn": nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim)),
        }) for _ in range(layers)])
        self.ln_out = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim if self.token_per_query else self.per_scale * dim, hidden)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.score_heads = nn.ModuleList([nn.Linear(dim, 1) for _ in self.scale_map])
        # --aes-targets: z-scored aesthetic score (e.g. TOPIQ-IAA) from each view's general query; training only
        self.aes_heads = nn.ModuleList([nn.Linear(dim, 1) for _ in self.scale_map]) if aes else None
        self.blur_heads = nn.ModuleList([nn.Linear(dim, 1) for _ in self.scale_map]) if blur else None
        self.pres_heads = nn.ModuleList([nn.Linear(dim, 1) for _ in range(self.n_attr)]) if self.n_attr else None
        self.sev_heads = nn.ModuleList([nn.Linear(dim, ATTR_LEVELS) for _ in range(self.n_attr)]) if self.n_attr else None
        self.loc_heads = (nn.ModuleList([nn.Linear(dim, self.n_loc) for _ in range(self.n_attr)])
                          if (self.n_attr and self.n_loc) else None)
        if self.legible:  # set 6b: LM word embeddings the family registers are built from (filled by set_word_embeddings)
            self.register_buffer("fam_emb", torch.zeros(self.n_attr, hidden))
            self.register_buffer("sev_emb", torch.zeros(ATTR_LEVELS, hidden))
            self.register_buffer("loc_emb", torch.zeros(max(self.n_loc, 1), hidden))
        self.base = nn.Parameter(init.clone().float()[:1].repeat(n_tok, 1))
        for name in ("mu", "sd", "cmu", "csd"):
            self.register_buffer(name, torch.ones(dim) if name.endswith("sd") else torch.zeros(dim))
        self.data = None
        self.extra_data = []
        self.last_maps = None
        self.last_hidden = None
        self.last_blur_maps = []
        self.last_attr_maps = []
        self.last_out = None

    def forward(self, image_id):
        dev = self.base.device
        x, scale, mask = self.standardized_tokens(image_id)
        if self.training and self.dropout > 0:
            mask = mask & (torch.rand(mask.shape, device=dev) > self.dropout)
        keeps = [(scale == s) & mask for s in self.scale_map]
        kvs = [x[keep].unsqueeze(0) for keep in keeps]  # scale k's tokens only, 1 x N_k x dim
        self.last_present = torch.tensor([kv.shape[1] > 0 for kv in kvs], device=dev)  # scales the image has tokens of
        out, weights = self.pool(kvs)
        self._collect_maps(weights, keeps, x.shape[0], dev)
        return self._emit(out)

    def _collect_maps(self, weights, keeps, length_k, dev):
        """Scatter every query's attention weights back onto the full token axis: general map (with grad), blur
        map (detached), attribute maps (with grad: the map loss reads the true family's map)."""
        n_scales, per = len(self.scale_map), self.per_scale
        maps, blur_maps, attr_maps = [], [], []
        for k in range(n_scales):
            length = length_k if isinstance(length_k, int) else length_k[k]
            full = torch.zeros(per, length, device=dev).index_put((torch.arange(per, device=dev)[:, None],
                                                                    keeps[k].nonzero()[:, 0][None, :]), weights[k])
            maps.append(full[0])
            if self.blur:
                blur_maps.append(full[self.blur_idx].detach())
            if self.n_attr:
                attr_maps.append(full[self.attr_off:self.attr_off + self.n_attr])
        self.last_maps = maps
        self.last_blur_maps = blur_maps
        self.last_attr_maps = attr_maps

    def set_word_embeddings(self, tokenizer, embedding):
        """Legible registers: fill fam_emb / sev_emb / loc_emb with the LM's (mean sub-token) embeddings of the family
        names, the severity words and the location words, so a family register starts as 'blur moderate background'."""
        def emb(word):
            ids = tokenizer(" " + word, add_special_tokens=False).input_ids
            return embedding.weight.detach()[ids].float().mean(0)
        dev = self.base.device
        self.fam_emb.copy_(torch.stack([emb(f) for f in ATTR_FAMILIES]).to(dev))
        self.sev_emb.copy_(torch.stack([emb(w) for w in ATTR_SEV_WORDS]).to(dev))
        if self.n_loc:
            self.loc_emb.copy_(torch.stack([emb(ATTR_LOC_WORDS[l]) for l in ATTR_LOC]).to(dev))

    def loc_pred(self):
        """(n_scales, n_attr, n_loc) location logits from the attribute queries."""
        outs = self.last_out[:, self.attr_off:self.attr_off + self.n_attr]
        return torch.stack([h(outs[:, f]) for f, h in enumerate(self.loc_heads)], dim=1)

    def _emit(self, out):
        """(n_scales, per, dim) query outputs -> LM tokens: one per scale (concat + W) or one per query.

        Legible registers (set 6b): a family register is base + W q + E(family name) + sum_s p(severity s) E(word s)
        [+ sum_l p(location l) E(word l)], with the head probabilities detached, so the LM reads each family's
        evidence as words it already knows ('blur moderate background') and W q carries the rest."""
        n_scales = len(self.scale_map)
        if not self.token_per_query:
            return self.base + self.proj(out.reshape(n_scales, -1))
        tok = self.base + self.proj(out.reshape(n_scales * self.per_scale, -1))
        if not self.legible:
            return tok
        tok = tok.view(n_scales, self.per_scale, -1)
        a0, a1 = self.attr_off, self.attr_off + self.n_attr
        attr_out = out[:, a0:a1]  # (n_scales, n_attr, dim)
        sev = torch.stack([h(attr_out[:, f]) for f, h in enumerate(self.sev_heads)], dim=1)  # (n_scales, n_attr, 6)
        add = self.fam_emb.unsqueeze(0) + torch.softmax(sev, -1).detach() @ self.sev_emb
        if self.n_loc:
            loc = torch.stack([h(attr_out[:, f]) for f, h in enumerate(self.loc_heads)], dim=1)
            add = add + torch.softmax(loc, -1).detach() @ self.loc_emb
        tok = torch.cat([tok[:, :a0], tok[:, a0:a1] + add.to(tok.dtype), tok[:, a1:]], dim=1)
        return tok.reshape(n_scales * self.per_scale, -1)

    def pool(self, kvs):
        """Run the blocks over scale k's tokens kvs[k] (1 x N_k x dim). Returns (out (n_scales, per, dim), [weights (per, N_k)])."""
        n_scales, per = len(self.scale_map), self.per_scale
        q = self.queries.reshape(1, n_scales * per, -1)  # all queries, scale-major
        weights = [None] * n_scales
        for block in self.blocks:
            h = block["ln_s"](q)
            q = q + block["self"](h, h, h, need_weights=False)[0]
            hq = block["ln_q"](q)
            outs = []
            for k in range(n_scales):
                if kvs[k].shape[1] == 0:  # a scale with no tokens (--zoom-registers: where / blur images have no crop)
                    outs.append(torch.zeros_like(hq[:, k * per:(k + 1) * per])); weights[k] = hq.new_zeros(1, per, 0)
                    continue
                kvn = block["ln_kv"](kvs[k])
                out, weights[k] = block["cross"](hq[:, k * per:(k + 1) * per], kvn, kvn)  # 1 x per x N_k
                outs.append(out)
            q = q + torch.cat(outs, dim=1)
            q = q + block["ffn"](block["ln_f"](q))
        out = self.ln_out(q[0]).reshape(n_scales, per, -1)  # scale k: [general, (blur), attrs..., free...]
        self.last_out = out
        return out, [w[0] for w in weights]

    def score_pred(self):
        """(n_scales,) z-scored MOS predicted from each scale's general query, for the image of the last forward."""
        return torch.cat([head(self.last_out[k, 0]) for k, head in enumerate(self.score_heads)])

    def aes_pred(self):
        """(n_scales,) z-scored aesthetic score predicted from each scale's general query, last forward."""
        return torch.cat([head(self.last_out[k, 0]) for k, head in enumerate(self.aes_heads)])

    def blur_pred(self):
        """(n_scales,) blur severity (0 none .. 1 extreme) predicted from each scale's blur query, last forward."""
        return torch.cat([head(self.last_out[k, self.blur_idx]) for k, head in enumerate(self.blur_heads)])

    def attr_pred(self):
        """(presence logits (n_scales, n_attr), severity logits (n_scales, n_attr, 6)) from the attribute queries."""
        outs = self.last_out[:, self.attr_off:self.attr_off + self.n_attr]  # (n_scales, n_attr, dim)
        pres = torch.stack([h(outs[:, f]).squeeze(-1) for f, h in enumerate(self.pres_heads)], dim=1)
        sev = torch.stack([h(outs[:, f]) for f, h in enumerate(self.sev_heads)], dim=1)
        return pres, sev


class CompositeRegister(torch.nn.Module):
    """Q-Former registers (one per view) plus saliency register(s) pooled from the same token cache (--plus-saliency-scale).

    The LM sees [Q-Former registers ; saliency registers]; registers beyond the view count are global in scale_mask.
    `scale_map` and `last_maps` are the saliency part's, so --lambda-where supervises only the saliency map and never
    touches the Q-Former's pooling (earlier runs put the where loss on the Q-Former's own map and lost 1-4
    SRCC points). score_pred concatenates the Q-Former heads and, when it has them, the saliency head(s).

    With --qformer-plus-select K the saliency part pools every scale and its K top tokens per scale become registers
    (SaliencyRegister select): the LM sees [Q-Former registers ; selected registers], `assign` scopes each Q-Former
    register as alone and each selected register to its own scale view, and one token lookup (or one online MUSIQ
    pass under --musiq-train) feeds both parts. The attribute / blur heads and maps are the Q-Former's.
    """

    def __init__(self, qf, sal):
        super().__init__()
        self.qf, self.sal = qf, sal
        shared = []
        self.qf.extra_data = self.sal.extra_data = shared

    @property
    def scale_map(self):
        return self.sal.scale_map

    @property
    def base(self):
        return torch.cat([self.qf.base, self.sal.base])

    @property
    def data(self):
        return self.sal.data

    @data.setter
    def data(self, value):
        self.qf.data = self.sal.data = value

    @property
    def extra_data(self):
        return self.sal.extra_data

    @property
    def dropout(self):
        return self.sal.dropout

    @dropout.setter
    def dropout(self, value):
        self.qf.dropout = self.sal.dropout = value

    @property
    def last_maps(self):
        return self.sal.last_maps

    def lookup(self, image_id):
        return self.sal.lookup(image_id)

    def load_eval(self, stem, specs, control, seed):
        ok = self.sal.load_eval(stem, specs, control, seed)
        self.qf.data = self.sal.data
        return ok

    def forward(self, image_id):
        if not self.sal.select:
            return torch.cat([self.qf(image_id), self.sal(image_id)], 0)
        shared = (image_id, self.qf.standardized_tokens(image_id))
        self.qf._shared_tokens = self.sal._shared_tokens = shared
        try:
            return torch.cat([self.qf(image_id), self.sal(image_id)], 0)
        finally:
            self.qf._shared_tokens = self.sal._shared_tokens = None

    @property
    def assign(self):
        """--qformer-plus-select: a callable n_rows -> image view of every register (scale_mask calls it, as the
        selected count can drop below K when dropout leaves a scale fewer tokens). Older composites have none: their
        saliency register stays global, as they were trained."""
        if not self.sal.select:
            raise AttributeError("assign")
        return self.assign_rows

    def assign_rows(self, n_rows):
        """Q-Former views, then selected row r -> scale r % S (the row order of SaliencyRegister.selected_rows)."""
        qa = list(self.qf.assign)
        return qa + [r % len(self.sal.scale_map) for r in range(n_rows - len(qa))]

    # the musiq-train fields go to both parts (the Q-Former computes the shared tokens)
    def _both(name):
        return property(lambda self: getattr(self.qf, name),
                        lambda self, value: (setattr(self.qf, name, value), setattr(self.sal, name, value)))

    _online = _both("_online")
    online_images = _both("online_images")
    online_boxes = _both("online_boxes")
    online_max_pixels = _both("online_max_pixels")
    del _both

    @property
    def legible(self):
        return self.qf.legible

    @property
    def last_attr_maps(self):
        return self.qf.last_attr_maps

    @property
    def last_blur_maps(self):
        return self.qf.last_blur_maps

    @property
    def last_present(self):
        return self.qf.last_present

    def set_word_embeddings(self, tokenizer, embedding):
        self.qf.set_word_embeddings(tokenizer, embedding)

    def blur_pred(self):
        return self.qf.blur_pred()

    def attr_pred(self):
        return self.qf.attr_pred()

    def loc_pred(self):
        return self.qf.loc_pred()

    def score_pred(self):
        parts = [self.qf.score_pred()]
        if self.sal.score_heads is not None:
            parts.append(self.sal.score_pred())
        return torch.cat(parts)


class VisionQFormerRegister(QFormerRegister):
    """The Q-Former registers reading the VLM's own frozen vision-tower tokens instead of MUSIQ's: no IQA specialist
    at train or test time.

    View k's merged visual tokens (the ones scattered into the prompt, out_hidden_size-d) are what scale k's queries
    cross-attend to, and to view k ONLY. input="direct": the cross-attention's key/value projections read the tokens
    at their own width (BLIP-2 style; with width == vis_dim the whole Q-Former runs at the VLM width). input="proj":
    a LayerNorm and one linear layer first bring the tokens to the Q-Former width. Blocks, projection, score, blur and
    attribute heads are QFormerRegister's. The current image's tokens are set before every forward
    (`set_tokens`: from prefix_state's image features in the LM pass, from vision_tokens for images that get no
    prompt). The general query's map lies on view k's (rows, cols) token grid, so the where loss pools it by grid
    cell (grid_cells). Nothing is looked up by image id; eval needs no cache. With token_per_query=True and the
    visual tokens dropped from the prompt (--replace-visual), its tokens are the LM's whole view of the image.
    """

    def __init__(self, hidden, init, vis_dim, n_scales, width=384, layers=2, heads=6, dropout=0.0, blur=False,
                 input="proj", attrs=False, free=0, token_per_query=False, legible=False, loc=False, select=0, mlp_width=512,
                 aes=False, grade_bins=0, grade_dropout=0.0, patches=False):
        if input not in ("proj", "direct"):
            raise ValueError(input)
        super().__init__(hidden, init, width, list(range(n_scales)), layers=layers, heads=heads, dropout=dropout,
                         blur=blur, kv_dim=None if input == "proj" else vis_dim, attrs=attrs, free=free,
                         token_per_query=token_per_query, legible=legible, loc=loc, aes=aes)
        self.input, self.vis_dim = input, vis_dim
        # --qformer-vision-patches: the tokens are 4 patches per merge unit (unit-major); the Q-Former reads every patch,
        # the --qformer-vision-select picker still ranks the unit averages (the tokens it picks from without the flag)
        self.patches = bool(patches)
        self.in_proj = (torch.nn.Sequential(torch.nn.LayerNorm(vis_dim), torch.nn.Linear(vis_dim, width))
                        if input == "proj" else None)
        self.tokens, self.grids = None, None
        # --grade-register: one more LM token, global (assign -1), right after the Q-Former tokens:
        # grade_base + sum_b p(bin b) E(centre_b), p from grade_head over the mean general query (the vector train_arm's
        # grade_now reads; under --grade-weight head["grade"] IS this module, so the CE trains it), E = the LM's embedding
        # of each bin's MOS centre written as the answer writes a score (set_grade_words; a buffer, so decode and GRPO
        # rebuild it from heads.pt). The probabilities are detached, as the set-6b severity words are.
        self.grade_head = torch.nn.Linear(width, grade_bins) if grade_bins else None
        self.grade_dropout = float(grade_dropout)
        self.last_grade_logits = None
        self.grade_gate = 0.0  # decode-time confidence gate, set by decode_adapter --grade-gate (0 = always show)
        if self.grade_head is not None:
            self.grade_base = torch.nn.Parameter(init.clone().float()[:1])
            self.register_buffer("grade_emb", torch.zeros(grade_bins, hidden))
            self.assign = list(self.assign) + [-1]
        # --qformer-vision-select K: the K highest-scoring vision tokens of every view also become registers, each
        # through its view's MLP (zero-initialised output), weighted by its renormalised score, scoped to its view:
        # the MUSIQ-free counterpart of --qformer-plus-select
        self.select = int(select)
        if self.select:
            nn = torch.nn
            self.sel_ln = nn.ModuleList([nn.LayerNorm(vis_dim) for _ in range(n_scales)])
            self.sel_scorers = nn.ModuleList([nn.Sequential(nn.Linear(vis_dim, 128), nn.GELU(), nn.Linear(128, 1))
                                              for _ in range(n_scales)])
            self.sel_mlps = nn.ModuleList([nn.Sequential(nn.Linear(vis_dim, mlp_width), nn.GELU(), nn.Linear(mlp_width, hidden))
                                           for _ in range(n_scales)])
            for mlp in self.sel_mlps:
                nn.init.zeros_(mlp[2].weight)
                nn.init.zeros_(mlp[2].bias)
            self.sel_base = nn.Parameter(init.clone().float()[:1].repeat(n_scales, 1))
            self.qf_assign = list(self.assign)
            self.assign = self.assign_rows  # scale_mask calls it with the row count

    def assign_rows(self, n_rows):
        """Q-Former registers' views, then selected row r -> view r % V (the row order of selected_rows)."""
        return self.qf_assign + [r % len(self.scale_map) for r in range(n_rows - len(self.qf_assign))]

    def selected_rows(self, raw, keeps):
        """Top `select` tokens of every view (rows interleaved by view: row r is token r // V of view r % V)."""
        per_view = []
        for k in range(len(self.scale_map)):
            x = raw[k][keeps[k]] if k < len(raw) else None
            if x is None or x.shape[0] == 0:
                return self.sel_base.new_zeros(0, self.sel_base.shape[1])  # a view without tokens: no selected rows
            x = self.sel_ln[k](x)
            score = self.sel_scorers[k](x).squeeze(-1)
            top = torch.topk(score, min(self.select, x.shape[0])).indices
            weight = torch.softmax(score[top], dim=0) * len(top)
            per_view.append(self.sel_base[k] + self.sel_mlps[k](x[top]) * weight[:, None])
        count = min(len(r) for r in per_view)
        return torch.stack([r[:count] for r in per_view], dim=1).reshape(-1, self.sel_base.shape[1])

    def set_tokens(self, views, grids):
        """Visual tokens of the image of the next forward: [(N_k, D)] per view and their (rows, cols) grids."""
        self.tokens = [v.detach() for v in views]
        self.grids = [tuple(g) for g in grids]

    def forward(self, image_id=None):
        if self.tokens is None:
            raise RuntimeError("VisionQFormerRegister: call set_tokens before forward")
        dev = self.base.device
        kvs, keeps, raws = [], [], []
        views = list(self.tokens[:len(self.scale_map)])
        while len(views) < len(self.scale_map):  # no crop for this image (a side-batch row): an empty view
            views.append(views[0].new_zeros(0, views[0].shape[-1]))
        def drop(n):
            keep = torch.ones(n, dtype=torch.bool, device=dev)
            if self.training and self.dropout > 0:
                keep = torch.rand(n, device=dev) > self.dropout
                if n and not bool(keep.any()):
                    keep[0] = True
            return keep
        sel_keeps = []
        for v in views:
            x = v.to(dev).float()
            if self.patches:  # the picker ranks unit averages under its own unit-level dropout, as without the flag
                raws.append(x.reshape(-1, 4, x.shape[-1]).mean(1))
                sel_keeps.append(drop(raws[-1].shape[0]))
            else:
                raws.append(x)
            if self.in_proj is not None:
                x = self.in_proj(x)
            keep = drop(x.shape[0])
            kvs.append(x[keep].unsqueeze(0))
            keeps.append(keep)
        self.last_present = torch.tensor([kv.shape[1] > 0 for kv in kvs], device=dev)
        out, weights = self.pool(kvs)
        self._collect_maps(weights, keeps, [int(k.shape[0]) for k in keeps], dev)
        reg = self._emit(out)
        if self.grade_head is not None:
            reg = torch.cat([reg, self.grade_token(out).to(reg.dtype)], 0)
        if self.select:
            reg = torch.cat([reg, self.selected_rows(raws, sel_keeps if self.patches else keeps).to(reg.dtype)], 0)
        return reg

    def grade_token(self, out):
        """(1, hidden) legible grade token of the image of this forward: grade_base + sum_b p_b E_b, p from the grade head over
        the mean general query, detached. In training the mixture is hidden (grade_base alone) on a grade_dropout share
        of the rows, so the LM keeps its own pathway to the score; the row count never changes."""
        logits = self.grade_head(out[:, 0].mean(0).float())
        self.last_grade_logits = logits
        if self.training and self.grade_dropout > 0 and float(torch.rand(())) < self.grade_dropout:
            return self.grade_base
        probs = torch.softmax(logits, -1).detach()
        if not self.training and self.grade_gate > 0 and float(probs.max()) < self.grade_gate:
            return self.grade_base  # confidence gate: an unsure head shows nothing, as the dropout rows did in training
        return self.grade_base + (probs @ self.grade_emb).unsqueeze(0)

    def set_grade_words(self, tokenizer, embedding, centres):
        """Fill grade_emb: bin b -> the LM's mean sub-token embedding of its MOS centre written as the answer writes a score
        (' 3.72'). Returns the words."""
        words = [f"{float(c):.2f}" for c in centres]
        rows = [embedding.weight.detach()[tokenizer(" " + w, add_special_tokens=False).input_ids].float().mean(0) for w in words]
        self.grade_emb.copy_(torch.stack(rows).to(self.grade_emb.device))
        return words

    def load_eval(self, stem, specs, control, seed):
        return True  # the tokens come from the eval image itself


def build_vision_qformer_register(args, scales, base, hidden, device, init):
    vis_dim = int(getattr(base.config.vision_config, "out_hidden_size", hidden))
    if args.qformer_vision_block is not None:
        vis_dim = int(base.config.vision_config.hidden_size) * len(args.qformer_vision_block)  # block output(s), before the merger
    n_views = len(scales) + (args.zoom_crops if args.zoom_registers else 0)  # --zoom-registers: each crop is one more view with its own queries
    reg = VisionQFormerRegister(hidden, init, vis_dim, n_views, width=args.qformer_width,
                                layers=args.qformer_layers, heads=args.qformer_heads,
                                dropout=args.saliency_dropout, blur=args.qformer_blur, input=args.qformer_vision_input,
                                attrs=args.attr_queries, free=args.free_queries, token_per_query=args.token_per_query,
                                legible=args.legible_registers, loc=args.attr_loc, select=args.qformer_vision_select,
                                aes=bool(args.aes_targets), grade_bins=grade_register_bins(args), grade_dropout=args.grade_register_dropout,
                                patches=args.qformer_vision_patches)
    return reg.to(device)


def grade_register_bins(args):
    """Bins of the --grade-register token (0 = none); the grade head it reads must train (--grade-weight > 0)."""
    if not getattr(args, "grade_register", False):
        return 0
    if args.grade_weight <= 0:
        raise ValueError("--grade-register needs --grade-weight > 0: the grade head the token reads must train")
    return int(args.grade_bins)


def add_grade_register_args(parser):
    parser.add_argument("--grade-register", action="store_true",
                        help="--qformer-vision + --grade-weight: one more LM register, global, after the Q-Former tokens: a learned base plus "
                             "the grade head's bin probabilities times the LM's embeddings of the bins' MOS centres written as scores ('3.72'), "
                             "probabilities detached (the legible-register idea of set 6b applied to the score); decode and GRPO rebuild it from heads.pt")
    parser.add_argument("--grade-register-dropout", type=float, default=0.3,
                        help="--grade-register: share of training rows whose token carries the base alone (no evidence), so the LM keeps its own pathway")
TYPED_FAMILIES = ["blur", "noise", "compression", "color", "tone", "spatial", "environment"]
EVIDENCE_SEVERITY = ["none", "slight", "moderate", "strong", "severe", "extreme"]


def evidence_line(labels):
    """'Evidence: blur slight, noise none, ...' over TYPED_FAMILIES in order, from {family: severity 1-5} (absent = none)."""
    return "Evidence: " + ", ".join(f"{f} {EVIDENCE_SEVERITY[min(5, max(0, int(labels.get(f, 0))))]}" for f in TYPED_FAMILIES) + ".\n"


TYPED_SYNTH_FAMILY = {"blur": "blur", "noise": "noise", "compression": "compression", "transmission": "compression",
                      "color": "color", "tone": "tone", "spatial": "spatial", "environment": "environment"}


class TypedQueries(torch.nn.Module):
    """One learned query per distortion family (TransWeather-style typed queries, TYPED_FAMILIES), --typed-queries.

    `layers` blocks of (self-attention among the typed queries, cross-attention to the native-scale MUSIQ tokens,
    FFN), as in the Q-Former but with no general queries. Each typed query has a presence logit, severity logits
    (none..extreme) and its own cross-attention map (typed_maps[k], over all T tokens, zero outside typed_scale), and
    becomes its own register base_k + proj(q_k) with proj zero-initialised. The registers are global (GLOBAL_TAIL).
    """

    def __init__(self, hidden, init, dim, n_typed=7, typed_scale=2, layers=2, heads=6, score=False):
        super().__init__()
        nn = torch.nn
        self.n_typed, self.typed_scale = n_typed, int(typed_scale)
        self.queries = nn.Parameter(torch.randn(n_typed, dim) * 0.02)
        self.blocks = nn.ModuleList([nn.ModuleDict({
            "ln_s": nn.LayerNorm(dim), "self": nn.MultiheadAttention(dim, heads, batch_first=True),
            "ln_q": nn.LayerNorm(dim), "ln_kv": nn.LayerNorm(dim),
            "cross": nn.MultiheadAttention(dim, heads, batch_first=True),
            "ln_f": nn.LayerNorm(dim),
            "ffn": nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim)),
        }) for _ in range(layers)])
        self.ln_out = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, hidden)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.presence_w = nn.Parameter(torch.zeros(n_typed, dim))
        self.presence_b = nn.Parameter(torch.zeros(n_typed))
        self.severity_head = nn.Linear(dim, 6)
        # score (--typed-score): MOS as a linear read of the families' expected severities, so each typed query has to
        # carry how much its family costs quality (the typed queries sit in the score path, as TransWeather's do)
        self.sev_to_mos = nn.Linear(n_typed, 1) if score else None
        self.base = nn.Parameter(init.clone().float()[:1].repeat(n_typed, 1))
        self.typed_maps = None
        self.last_typed = None

    def forward(self, x, scale, mask):
        """x: (T, dim) standardised tokens, scale: (T,) scale ids, mask: (T,) kept tokens (after token dropout)."""
        dev = x.device
        keep = (scale == self.typed_scale) & mask
        kv = x[keep].unsqueeze(0)
        q = self.queries.unsqueeze(0)
        weights = None
        for block in self.blocks:
            h = block["ln_s"](q)
            q = q + block["self"](h, h, h, need_weights=False)[0]
            kvn = block["ln_kv"](kv)
            out, weights = block["cross"](block["ln_q"](q), kvn, kvn)
            q = q + out
            q = q + block["ffn"](block["ln_f"](q))
        typed = self.ln_out(q[0])
        self.last_typed = typed
        cols = keep.nonzero()[:, 0]
        self.typed_maps = torch.zeros(self.n_typed, x.shape[0], device=dev).index_put(
            (torch.arange(self.n_typed, device=dev)[:, None], cols[None, :]), weights[0])
        return self.base + self.proj(typed)

    def typed_pred(self):
        """(presence logits (K,), severity logits (K, 6)) for the image of the last forward."""
        t = self.last_typed
        return (t * self.presence_w).sum(-1) + self.presence_b, self.severity_head(t)

    def score_pred(self):
        """(1,) z-scored MOS from the expected severity of every family (--typed-score)."""
        sev = torch.softmax(self.severity_head(self.last_typed), -1) @ torch.arange(6.0, device=self.last_typed.device)
        return self.sev_to_mos(sev)


class TypedFuse(torch.nn.Module):
    """--typed-fuse: the saliency registers cross-attend to the typed query outputs and add the result through a tanh gate
    that starts at zero (Flamingo-style), so the run starts exactly at sel32 + typed queries. TransWeather fuses its decoded
    queries back into the features the output is made from; here they enter the registers the answer reads."""

    def __init__(self, hidden, dim, width=256, stable=False):
        super().__init__()
        nn = torch.nn
        self.q, self.k, self.v = nn.Linear(hidden, width), nn.Linear(dim, width), nn.Linear(dim, width)
        self.out = nn.Linear(width, hidden)
        self.gate = nn.Parameter(torch.zeros(()))
        # stable (--typed-fuse-stable): the fused term rescaled to each register's RMS, the gate capped at 0.3 (so a register
        # moves by at most 30 % of its own size) and the fusion skipped for 20 % of training examples, so unfamiliar
        # images cannot push the registers far from what the LM was trained on
        self.stable = stable
        self.cap, self.drop = (0.3, 0.2) if stable else (1.0, 0.0)

    def forward(self, rows, typed):
        if self.training and self.drop > 0 and torch.rand(()) < self.drop:
            return rows + 0.0 * self.gate  # keep the gate in the graph for data-parallel gradient sums
        att = torch.softmax(self.q(rows) @ self.k(typed).T / self.q.out_features ** 0.5, dim=-1)
        fused = self.out(att @ self.v(typed))
        if self.stable:
            rms = lambda t: t.pow(2).mean(-1, keepdim=True).sqrt()
            fused = fused * rms(rows) / rms(fused).clamp_min(1e-6)
        return rows + self.cap * torch.tanh(self.gate) * fused


class TypedSaliencyRegister(torch.nn.Module):
    """Saliency registers (e.g. sel32's selected registers) followed by the typed-query registers (TypedQueries).

    The typed queries read the same standardised, token-dropped MUSIQ tokens the saliency part just used
    (SaliencyRegister.last_tokens). `scale_map`, `last_maps`, `score_pred` and the eval caches are the saliency part's,
    so --lambda-where and --score-weight behave exactly as without typed queries; the typed losses are added on top.
    """

    def __init__(self, sal, typed, fuse=None):
        super().__init__()
        self.sal, self.typed, self.fuse = sal, typed, fuse

    @property
    def scale_map(self):
        return self.sal.scale_map

    @property
    def base(self):
        return self.sal.base

    @property
    def data(self):
        return self.sal.data

    @data.setter
    def data(self, value):
        self.sal.data = value

    @property
    def extra_data(self):
        return self.sal.extra_data

    @property
    def dropout(self):
        return self.sal.dropout

    @dropout.setter
    def dropout(self, value):
        self.sal.dropout = value

    @property
    def last_maps(self):
        return self.sal.last_maps

    @property
    def typed_maps(self):
        return self.typed.typed_maps

    def lookup(self, image_id):
        return self.sal.lookup(image_id)

    def load_eval(self, stem, specs, control, seed):
        return self.sal.load_eval(stem, specs, control, seed)

    def forward(self, image_id):
        rows = self.sal(image_id)
        _, x, scale, mask = self.sal.last_tokens
        typed_rows = self.typed(x, scale, mask)
        if self.fuse is not None:
            rows = self.fuse(rows, self.typed.last_typed)
        return torch.cat([rows, typed_rows], 0)

    def score_pred(self):
        parts = [self.sal.score_pred()] if self.sal.score_heads is not None else []
        if self.typed.sev_to_mos is not None:
            parts.append(self.typed.score_pred())
        return torch.cat(parts)

    def consistency_loss(self, margin, mode="both"):
        return self.sal.consistency_loss(margin, mode)

    def typed_pred(self):
        return self.typed.typed_pred()


def load_token_data(tokens_path, cls_path, control, seed):
    """Per-token MUSIQ cache (cache_musiq_tokens.py) as CPU tensors plus an id -> row index; shuffle = control."""
    cache = np.load(tokens_path, allow_pickle=True)
    ids = [str(i) for i in cache["ids"]]
    ragged = "ragged" in cache.files and bool(cache["ragged"])
    if ragged:  # images of different sizes: one tensor per image
        data = {"tokens": [torch.from_numpy(np.asarray(t)) for t in cache["tokens"]],
                "scale": [torch.from_numpy(np.asarray(s).astype(np.int8)) for s in cache["scale_ids"]],
                "mask": [torch.from_numpy(np.asarray(m).astype(bool)) for m in cache["mask"]], "cls": None}
    else:
        data = {"tokens": torch.from_numpy(cache["tokens"]), "scale": torch.from_numpy(cache["scale_ids"].astype(np.int8)),
                "mask": torch.from_numpy(cache["mask"]), "cls": None}
    if "hse" in cache.files:  # hashed 10x10 positions per token; the where loss derives the patch-grid layout from them
        data["hse"] = [np.asarray(h) for h in cache["hse"]] if ragged else np.asarray(cache["hse"])
    if cls_path:
        cls = np.load(cls_path)
        lookup = dict(zip(map(str, cls["ids"]), cls["features"].astype(np.float32)))
        data["cls"] = np.stack([lookup[i] for i in ids])
    order = np.arange(len(ids))
    if control == "shuffle":
        order = np.random.RandomState(seed).permutation(len(ids))
    data["index"] = {ids[i]: int(order[i]) for i in range(len(ids))}
    return data


WHERE_GRID = (6, 8)  # rows, columns of the distortion visibility maps
ZOOM_BOXES = {}  # --zoom-boxes: {image id: [x1, y1, x2, y2]} crop shown as one more image (filled in place)
ZOOM_DETAIL = False  # --zoom-boxes detail: the crop box is computed from each image (detail_box), no box file
ZOOM_CROPS = 1  # --zoom-crops: crops per image under --zoom-boxes detail (detail_boxes), each its own view
ZOOM_ATYPICAL = False  # --zoom-atypical: the second crop under --zoom-crops 2 is atypical_box (contrast to the detail crop)
SUBJECT_BOXES = {}  # --zoom-subject: {image id: [x1, y1, x2, y2]} main-subject box, the second crop under --zoom-crops 2
UPSCALE_TO = 0  # decode_adapter --upscale-to: eval images below this many pixels are enlarged (LANCZOS, aspect kept) to it


def upscaled(image):
    """`image` enlarged to UPSCALE_TO pixels when it has fewer (decode only; 0 = off)."""
    from PIL import Image

    if not UPSCALE_TO or image.width * image.height >= UPSCALE_TO:
        return image
    s = (UPSCALE_TO / (image.width * image.height)) ** 0.5
    return image.resize((round(image.width * s), round(image.height * s)), Image.LANCZOS)


def scorer_depth(state):
    """Hidden-layer count of a saved SaliencyRegister scorer (1 for checkpoints from before --saliency-scorer-depth)."""
    return sum(1 for k in state if k.startswith("scorers.0.") and k.endswith(".weight")) - 1


def read_boxes(path):
    """{image id: [x1, y1, x2, y2] fractions} from a jsonl of {"id", "box"} rows."""
    boxes = {}
    with open(path) as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                boxes[str(row["id"])] = [float(v) for v in row["box"]]
    return boxes


def load_zoom_boxes(path, crops=1, subject=None, atypical=False):
    """Fill ZOOM_BOXES from a jsonl of {"id", "box"} rows; returns the count. "detail" instead computes every box
    from the image itself (detail_box; `crops` > 1: that many boxes, detail_boxes) and returns 0, or with `subject`
    (a box file, --zoom-crops 2) the count of main-subject boxes, the second crop."""
    global ZOOM_DETAIL, ZOOM_CROPS, ZOOM_ATYPICAL
    ZOOM_BOXES.clear()
    SUBJECT_BOXES.clear()
    ZOOM_ATYPICAL = bool(atypical)
    ZOOM_DETAIL = path == "detail"
    ZOOM_CROPS = int(crops or 1)
    if ZOOM_CROPS > 1 and not ZOOM_DETAIL:
        raise ValueError("--zoom-crops > 1 needs --zoom-boxes detail")
    if (subject or ZOOM_ATYPICAL) and (not ZOOM_DETAIL or ZOOM_CROPS != 2 or (subject and ZOOM_ATYPICAL)):
        raise ValueError("--zoom-subject / --zoom-atypical (one of them) need --zoom-boxes detail --zoom-crops 2")
    if subject:
        if not ZOOM_DETAIL or ZOOM_CROPS != 2:
            raise ValueError("--zoom-subject needs --zoom-boxes detail --zoom-crops 2")
        SUBJECT_BOXES.update(read_boxes(subject))
        return len(SUBJECT_BOXES)
    if ZOOM_DETAIL:
        return 0
    ZOOM_BOXES.update(read_boxes(path))
    return len(ZOOM_BOXES)


def detail_crops(image_id, image):
    """The --zoom-boxes detail crop(s) of an image: under --zoom-subject the detail box and the main-subject box (the
    second detail window when the file lacks the image), else detail_boxes / detail_box."""
    if ZOOM_ATYPICAL:
        first = detail_box(image)
        return [first, atypical_box(image, first)]
    if SUBJECT_BOXES:
        subject = SUBJECT_BOXES.get(image_id)
        return [detail_box(image), subject] if subject else detail_boxes(image, 2)
    return detail_boxes(image, ZOOM_CROPS) if ZOOM_CROPS > 1 else detail_box(image)


def zoom_box(image_id, image=None):
    """Crop box of an image when --zoom-boxes is on (KeyError if the file misses it; computed from `image` under
    --zoom-boxes detail), else None."""
    if ZOOM_DETAIL:
        if image is None:
            raise ValueError("--zoom-boxes detail needs the image to place the crop")
        return detail_crops(image_id, image)
    return ZOOM_BOXES[image_id] if ZOOM_BOXES else None


def side_crop(image_id, image):
    """Crop box of an image that gets no prompt (where / blur / rank side batches) when the crop is a register view
    (--zoom-registers): computed under detail, looked up otherwise (None if the box file lacks the image)."""
    if not ZOOM_REGISTERS:
        return None
    if ZOOM_DETAIL:
        return detail_crops(image_id, image)
    return ZOOM_BOXES.get(image_id)


def load_where_maps(paths):
    """{image id: (48,) float32 target} from visibility jsonl files: `weights`, row-major over a 6 x 8 grid, renormalised."""
    maps = {}
    for path in paths:
        with open(path) as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    w = np.asarray(row["weights"], dtype=np.float32)
                    maps[str(row["id"])] = w / max(float(w.sum()), 1e-8)
    return maps


def token_cells(scale_ids, mask, hse, scale, grid=WHERE_GRID):
    """Grid cell of every token of `scale` (-1 for the other tokens), from the token cache's layout.

    pyiqa's get_multiscale_patches extracts a scale's patches in row-major order over a count_h x count_w patch
    grid (SAME padding, stride = patch size) and pads to the scale's max length (mask False). The cache keeps
    the hashed position index hse = row_h * 10 + col_h with col_h = floor(col * 10 / count_w): nondecreasing
    along a row and dropping at the row end, which gives count_w and hence the layout. A token goes to the
    cell that holds its patch centre.
    """
    scale_ids, mask, hse = np.asarray(scale_ids), np.asarray(mask, dtype=bool), np.asarray(hse)
    cells = np.full(len(scale_ids), -1, dtype=np.int64)
    valid = np.flatnonzero((scale_ids == scale) & mask)
    n = len(valid)
    if n == 0:
        return cells
    col_h = hse[valid] % 10
    drops = np.flatnonzero(col_h[1:] < col_h[:-1]) + 1
    count_w = int(drops[0]) if len(drops) else n
    if n % count_w:
        raise ValueError(f"{n} tokens of scale {scale} do not fill rows of {count_w}")
    count_h = n // count_w
    r, c = np.arange(n) // count_w, np.arange(n) % count_w
    gr = np.minimum(grid[0] - 1, ((r + 0.5) * grid[0] / count_h).astype(np.int64))
    gc = np.minimum(grid[1] - 1, ((c + 0.5) * grid[1] / count_w).astype(np.int64))
    cells[valid] = gr * grid[1] + gc
    return cells


def grid_cells(rows, cols, grid=WHERE_GRID):
    """Grid cell of every token of a rows x cols token grid in row-major order (the VLM's merged visual tokens)."""
    r, c = np.arange(rows * cols) // cols, np.arange(rows * cols) % cols
    gr = np.minimum(grid[0] - 1, ((r + 0.5) * grid[0] / rows).astype(np.int64))
    gc = np.minimum(grid[1] - 1, ((c + 0.5) * grid[1] / cols).astype(np.int64))
    return gr * grid[1] + gc




def pooled_map(w, cells, n_cells=WHERE_GRID[0] * WHERE_GRID[1]):
    """Sum the per-token map `w` (T,) over cell membership: the (n_cells,) grid map."""
    keep = cells >= 0
    return torch.zeros(n_cells, dtype=w.dtype, device=w.device).index_add_(0, cells[keep], w[keep])


def where_kl(target, pooled):
    """KL(target || pooled) over the grid cells, 1e-6 inside both logs."""
    return (target * (torch.log(target + 1e-6) - torch.log(pooled + 1e-6))).sum()


def parse_grid(spec, n_scales):
    """'2x3,2x2,1x1' -> [(2, 3), (2, 2), (1, 1)], one per scale; None for no spec."""
    if not spec:
        return None
    grid = [tuple(int(v) for v in part.split("x")) for part in spec.split(",")]
    if len(grid) != n_scales or any(len(g) != 2 or min(g) < 1 for g in grid):
        raise ValueError(f"--saliency-grid needs one ROWSxCOLS per scale, got {spec!r}")
    return grid


def grid_views(grid):
    """View index of every grid register, scale-major."""
    return [k for k, (r, c) in enumerate(grid) for _ in range(r * c)]


def build_saliency_register(args, scales, hidden, device, init):
    scale_map = [int(s) for s in args.saliency_scale_map.split(",")]
    if len(scale_map) != len(scales) + (1 if args.zoom_registers else 0):
        raise ValueError("--saliency-scale-map needs one MUSIQ scale id per --scales entry (plus the zoom scale with --zoom-registers)")
    first, *more = args.saliency_input.split(",")  # several caches: the first gives the normalisation statistics
    data = load_token_data(first, args.saliency_cls, args.teacher_control, args.seed)
    if isinstance(data["tokens"], list):  # ragged cache (qwenvit tokens, mixed image sizes)
        flat = torch.cat([t.float()[m] for t, m in zip(data["tokens"][:1000], data["mask"][:1000])])
    else:
        flat = data["tokens"][:1000].float()[data["mask"][:1000]]
    sample = flat
    reg = SaliencyRegister(hidden, init, sample.shape[-1], scale_map, shared=not args.saliency_per_scale,
                           cls=bool(args.saliency_cls), tau=args.saliency_tau, dropout=args.saliency_dropout,
                           score=args.score_weight > 0, width=args.saliency_scorer_width,
                           depth=args.saliency_scorer_depth, select=args.saliency_select,
                           grid=parse_grid(args.saliency_grid, len(scale_map)), fuse_rest=args.saliency_fuse_rest)
    reg.mu.copy_(flat.mean(0))
    reg.sd.copy_(flat.std(0) + 1e-6)
    if args.saliency_cls:
        cls = torch.tensor(data["cls"])
        reg.cmu.copy_(cls.mean(0))
        reg.csd.copy_(cls.std(0) + 1e-6)
    if args.typed_queries:
        reg = TypedSaliencyRegister(reg, TypedQueries(hidden, init, sample.shape[-1], n_typed=len(TYPED_FAMILIES),
                                                      typed_scale=args.typed_scale, layers=args.typed_layers,
                                                      heads=args.typed_heads, score=args.typed_score),
                                    TypedFuse(hidden, sample.shape[-1], stable=args.typed_fuse_stable) if args.typed_fuse else None)
    reg = reg.to(device)
    reg.data = data
    for path in more:  # further train caches (multi-dataset training), looked up after the first
        reg.extra_data.append(load_token_data(path, None, args.teacher_control, args.seed))
    if more:
        print(json.dumps({"saliency_inputs": [first, *more], "train_cache_images": [len(data["index"])] + [len(d["index"]) for d in reg.extra_data]}), flush=True)
    return reg


def build_qformer_register(args, scales, hidden, device, init):
    """--qformer: Q-Former registers over the MUSIQ tokens; with --plus-saliency-scale also our saliency register on that scale."""
    scale_map = [int(s) for s in args.saliency_scale_map.split(",")]
    if len(scale_map) != len(scales) + (1 if args.zoom_registers else 0):
        raise ValueError("--saliency-scale-map needs one MUSIQ scale id per --scales entry (plus the zoom scale with --zoom-registers)")
    if args.zoom_registers and not args.qformer_plus_select:
        raise ValueError("--qformer with --zoom-registers is only wired for --qformer-plus-select")
    if args.saliency_cls:
        raise ValueError("--qformer does not take --saliency-cls")
    data = load_token_data(args.saliency_input, None, args.teacher_control, args.seed)
    if isinstance(data["tokens"], list):
        flat = torch.cat([t.float()[m] for t, m in zip(data["tokens"][:1000], data["mask"][:1000])])
    else:
        flat = data["tokens"][:1000].float()[data["mask"][:1000]]
    qf = QFormerRegister(hidden, init, flat.shape[-1], scale_map, layers=args.qformer_layers, heads=args.qformer_heads,
                         dropout=args.saliency_dropout, blur=args.qformer_blur, attrs=args.attr_queries,
                         free=args.free_queries, token_per_query=args.token_per_query,
                         legible=args.legible_registers, loc=args.attr_loc)
    qf.mu.copy_(flat.mean(0))
    qf.sd.copy_(flat.std(0) + 1e-6)
    reg = qf
    if args.qformer_plus_select:  # the top K tokens of every scale as registers too, beside the Q-Former's
        sal = SaliencyRegister(hidden, init, flat.shape[-1], scale_map, shared=not args.saliency_per_scale, cls=False,
                               tau=args.saliency_tau, dropout=args.saliency_dropout, score=args.score_weight > 0,
                               width=args.saliency_scorer_width, depth=args.saliency_scorer_depth,
                               select=args.qformer_plus_select)
        sal.mu.copy_(flat.mean(0))
        sal.sd.copy_(flat.std(0) + 1e-6)
        reg = CompositeRegister(qf, sal)
    elif args.plus_saliency_scale is not None:
        sal = SaliencyRegister(hidden, init, flat.shape[-1], [args.plus_saliency_scale], shared=True, cls=False,
                               tau=args.saliency_tau, dropout=args.saliency_dropout,
                               score=args.plus_saliency_score and args.score_weight > 0,
                               width=args.saliency_scorer_width, depth=args.saliency_scorer_depth)
        sal.mu.copy_(flat.mean(0))
        sal.sd.copy_(flat.std(0) + 1e-6)
        reg = CompositeRegister(qf, sal)
    reg = reg.to(device)
    reg.data = data
    return reg


def build_head(kind, hidden, out_dim, rank, device):
    """Projection from the register state to the target space."""
    import torch

    if kind == "linear":
        return torch.nn.Linear(hidden, out_dim, device=device)
    if kind == "frozen":
        proj = torch.nn.Linear(hidden, out_dim, bias=False, device=device)
        torch.nn.init.normal_(proj.weight, std=1.0 / math.sqrt(hidden))
        proj.weight.requires_grad_(False)
        return proj
    if kind == "lowrank":
        return torch.nn.Sequential(torch.nn.Linear(hidden, rank, bias=False, device=device),
                                   torch.nn.Linear(rank, out_dim, device=device))
    raise ValueError(kind)


SCOPE_EVERY_REGISTER = False  # --saliency-select: every register belongs to one scale (set by training and decoding)
ZOOM_REGISTERS = False  # --zoom-registers: the --zoom-boxes crop is a 4th scale view with its own registers
REGISTER_VIEWS = None  # --saliency-grid: view index of every grid register (scale-major), set by training and decoding
GLOBAL_TAIL = 0  # --typed-queries: the last GLOBAL_TAIL registers (the typed queries) see every view (set by training and decoding)


def scale_mask(register, embeds, inputs, base, device, assign=None):
    """Scale-specific attention mask for K > 1 registers; None for the ordinary single register.

    `assign` (image index per register, -1 = global) comes from registers that pool several tokens per scale.
    """
    if register is None or (register.shape[0] == 1 and assign is None):
        return None
    ranges = image_token_ranges(inputs, base.config.image_token_id)
    if callable(assign):  # CompositeRegister.assign_rows: depends on the row count
        assign = assign(register.shape[0])
    if assign is not None:
        return register_mask(embeds.shape[1], ranges, register.shape[0], device, assign=assign)
    # the --zoom-boxes crop comes last; it belongs to no register unless --zoom-registers makes it a scale view
    n_views = len(ranges) - (ZOOM_CROPS if (ZOOM_BOXES or ZOOM_DETAIL) and not ZOOM_REGISTERS else 0)
    if REGISTER_VIEWS is not None:
        views = list(REGISTER_VIEWS) + [-1] * GLOBAL_TAIL
        return register_mask(embeds.shape[1], ranges, register.shape[0], device, n_views=n_views, views=views)
    if SCOPE_EVERY_REGISTER:
        n_scoped = register.shape[0] - GLOBAL_TAIL
    else:
        n_scoped = n_views if register.shape[0] > n_views else register.shape[0]  # extra registers are global
    return register_mask(embeds.shape[1], ranges, register.shape[0], device, n_scoped=n_scoped, n_views=n_views)


def decode_manifest(base, processor, manifest, mode, steps, out_path, data_root, limit, register=None,
                    scales=(1,), shard=(0, 1), batch=1, reg_assign=None, text_only=False):
    """Greedy decode every row of a manifest (or shard (i, n): rows i, i+n, ...) in the evaluate_iqa format.

    batch > 1 decodes that many rows together (generate_greedy_batch; no latent steps). A callable `register` gets
    (image id, the prompt's visual tokens, the processed inputs, image=PIL image): cache registers use the id, the
    vision Q-Former the tokens or the image. text_only (--replace-visual): no image in the prompt, the register's
    tokens are the LM's whole view of the image; `reg_assign` scopes several register tokens per view.
    """
    from PIL import Image

    rows = read_manifest(manifest)
    if limit:
        rows = rows[:limit]
    rows = rows[shard[0]::shard[1]]
    done = set()
    if out_path.exists():
        done = {json.loads(line)["id"] for line in out_path.read_text().splitlines() if line.strip()}
    rows = [row for row in rows if row["id"] not in done]
    tokenizer = processor.tokenizer
    if batch > 1 and steps:
        raise ValueError("batched decoding has no latent steps")

    def prompt_of(row):
        image = upscaled(Image.open(Path(data_root) / row["image"]).convert("RGB"))
        if text_only:  # no visual tokens in the prompt; the register callable builds the image tokens
            inputs = build_text_prompt(processor, MODE_PROMPT[mode])
            embeds, positions = prefix_state_text(base, inputs, "cuda")
            image_embeds = None
        else:
            inputs = build_prompt(processor, image, MODE_PROMPT[mode], scales, crop_box=zoom_box(row["id"], image))
            embeds, positions, image_embeds = prefix_state(base, inputs, "cuda")
        # per-image registers: the callable gets the id (cache lookup), the prompt's visual tokens (vision
        # Q-Former) and the PIL image (vision tokens without a prompt)
        reg = register(row["id"], image_embeds, inputs, image=image) if callable(register) else register
        if _vlm.ACTIVE_READER is not None and not text_only:  # the installed cross-attention reader gets this image's context
            attach_reader(embeds, positions, _vlm.ACTIVE_READER.make_context(image_embeds, inputs))
        mask = None if text_only else scale_mask(reg, embeds, inputs, base, "cuda", reg_assign)
        return embeds, positions, reg, mask

    with out_path.open("a") as handle:
        for lo in range(0, len(rows), batch):
            chunk = rows[lo:lo + batch]
            if batch > 1:
                outputs = generate_greedy_batch(base, tokenizer, [prompt_of(row) for row in chunk], MAX_NEW[mode])
            else:
                embeds, positions, reg, mask = prompt_of(chunk[0])
                outputs = [generate_greedy(base, tokenizer, embeds, positions, steps, MAX_NEW[mode], register=reg,
                                           reg_mask=mask)]
            for row, (text, count, truncated) in zip(chunk, outputs):
                record = {"id": row["id"], "dataset": row["dataset"], "content_id": row["content_id"],
                          "label": label_of(row), "mode": mode, "raw_output": text,
                          "pred": parse_output(text, mode), "generated_tokens": count,
                          "truncated": truncated}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()


def main():
    import torch
    import torch.nn.functional as F
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="checkpoints/qwen2.5-vl-7b-instruct")
    parser.add_argument("--attn", default="sdpa", choices=["sdpa", "flash_attention_3"],
                        help="attention backend (cotiqa.attention); flash_attention_3 needs a Hopper GPU")
    parser.add_argument("--arm", choices=sorted(DEFAULT_LAMBDA), required=True)
    parser.add_argument("--train-manifest", default="data/manifests/train_gr.jsonl")
    parser.add_argument("--features", action="append", default=None,
                        help="register target cache (Re-IQA, ARNIQA, ...); repeat once per scale")
    parser.add_argument("--scales", default="1",
                        help="comma-separated scales: integer downsampling factors ('1,2,4') or longer-side "
                             "pixel specs ('1,L384,L224', MUSIQ's scales); each adds its own image tokens "
                             "and, for the register arm, its own scale-masked register")
    parser.add_argument("--target-mode", choices=["cosine", "infonce"], default="cosine",
                        help="cosine: 1 - cos to the image's target; infonce: identify the image's target "
                             "among a queue of other images' targets")
    parser.add_argument("--queue-size", type=int, default=256)
    parser.add_argument("--tau", type=float, default=0.07, help="InfoNCE temperature")
    parser.add_argument("--scale-contrast", action="store_true",
                        help="whiten every scale with the first scale's stats and make coarse-scale targets "
                             "the difference to the first scale: what that scale adds")
    parser.add_argument("--target-control", choices=["none", "shuffle"], default="none",
                        help="shuffle reassigns register targets across images (control arm)")
    parser.add_argument("--teacher-input", action="append", default=None,
                        help="oracle: feed the teacher feature itself as the register input (one cache per "
                             "scale, same files as --features); no alignment target, teacher needed at test time")
    parser.add_argument("--teacher-eval-input", action="append", default=[],
                        help="STEM=PATH[,PATH...]: teacher caches (one per scale) for the eval manifest STEM")
    parser.add_argument("--teacher-control", choices=["none", "shuffle"], default="none",
                        help="shuffle: permute the teacher inputs across images, train and eval (oracle control)")
    parser.add_argument("--saliency-input", default=None, help="learnable where-to-look registers: per-token MUSIQ cache of the train manifest (cache_musiq_tokens.py), or several comma-separated caches for multi-dataset training (the first gives the normalisation statistics); a scorer pools each scale's tokens into that scale's register input")
    parser.add_argument("--saliency-eval-input", action="append", default=[], help="STEM=TOKENS_NPZ[,CLS_NPZ] token cache (and CLS cache) for the eval manifest STEM")
    parser.add_argument("--saliency-cls", default=None, help="CLS cache of the train manifest: adds one global CLS register")
    parser.add_argument("--saliency-scale-map", default="2,1,0", help="MUSIQ scale id pooled by each register, in --scales order (2 = native, 1 = 384 side, 0 = 224 side)")
    parser.add_argument("--saliency-per-scale", action="store_true", help="one scorer per scale instead of one shared scorer")
    parser.add_argument("--saliency-scorer-width", type=int, default=128, help="hidden width of each saliency scorer MLP")
    parser.add_argument("--saliency-scorer-depth", type=int, default=1, help="hidden layers of each saliency scorer MLP")
    parser.add_argument("--musiq-train", action="store_true",
                        help="--saliency-input: fine-tune MUSIQ (blocks up to --musiq-layer) by computing the training images' "
                             "tokens online (cotiqa.musiq_online; needs pyiqa installed with --no-deps); saves epoch*/musiq.pt")
    parser.add_argument("--musiq-lr", type=float, default=2e-5, help="--musiq-train: MUSIQ learning rate (own parameter group)")
    parser.add_argument("--musiq-weights", default="imagenet_pretrain", help="--musiq-train: MUSIQ starting weights (pyiqa name)")
    parser.add_argument("--musiq-layer", type=int, default=7, help="--musiq-train: block whose output the cache holds")
    parser.add_argument("--zoom-registers", action="store_true",
                        help="--zoom-boxes crop as a 4th scale view with its own saliency registers: --saliency-scale-map gets one more "
                             "id (3, the zoom tokens of cache_musiq_zoom.py) and those registers are scoped to the crop")
    parser.add_argument("--zoom-crops", type=int, default=1, help="--zoom-boxes detail: this many detail crops per image (greedy, each overlapping the earlier ones by <= 25%%), each its own enlarged view (and, with --zoom-registers, its own register view); the vision Q-Former only")
    parser.add_argument("--zoom-atypical", action="store_true", help="with --zoom-boxes detail --zoom-crops 2 the second crop is the window least like the rest of the image (vlm.atypical_box), a contrast to the sharpest one")
    parser.add_argument("--zoom-subject", default=None, help="jsonl {id, box} main-subject boxes (scripts/subject_boxes.py): with --zoom-boxes detail --zoom-crops 2 the second crop is the image's subject box (the second detail window if missing)")
    parser.add_argument("--zoom-boxes", default=None, help="jsonl {id, box:[x1,y1,x2,y2] fractions}: add the enlarged crop "
                        "as one more image after the scale views, for train and eval rows (single-call zoom)")
    parser.add_argument("--saliency-tau", type=float, default=1.0, help="softmax temperature of the saliency map")
    parser.add_argument("--saliency-grid", default=None,
                        help="ROWSxCOLS per --scales entry, e.g. 2x3,2x2,1x1: each cell of a scale's patch grid becomes a register pooled with self-attentive weights exp(sigmoid(score)); the where loss and score head keep the softmax map")
    parser.add_argument("--saliency-fuse-rest", action="store_true",
                        help="--saliency-select: one more register per scale, the softmax(score)-weighted mean of the unselected tokens (EViT's fused token)")
    parser.add_argument("--saliency-select", type=int, default=0,
                        help="the top N tokens of each scale become registers (pooled register per scale when 0)")
    parser.add_argument("--lambda-consistency", type=float, default=0.0,
                        help="weight of the cross-scale per-location quality hinge (needs --score-weight > 0)")
    parser.add_argument("--consistency-margin", type=float, default=0.1)
    parser.add_argument("--consistency-mode", default="both", choices=["both", "good_only"],
                        help="both: bad cells may not improve and good cells may not degrade at coarse scales; good_only: only the latter")
    parser.add_argument("--saliency-dropout", type=float, default=0.0, help="train-time probability of hiding a token")
    parser.add_argument("--qformer-vision", action="store_true", help="the Q-Former reads the VLM's own frozen vision-tower tokens of each scale view instead of MUSIQ's (no --saliency-input, no token caches, no IQA specialist at train or test time); registers, masks and losses as with --qformer")
    parser.add_argument("--qformer-width", type=int, default=384, help="--qformer-vision: Q-Former width (queries, self-attention, FFN); 384 = MUSIQ's token width, so the blocks match the MUSIQ runs; 3584 = Qwen2.5-VL's token width")
    parser.add_argument("--vision-lora", action="store_true", help="set 7: LoRA on the vision tower too (every block's attention qkv/proj and MLP gate/up/down, and the patch merger), trained end to end through the LM loss; the image features are no longer detached")
    parser.add_argument("--vision-lora-rank", type=int, default=16)
    parser.add_argument("--full-ft", action="store_true", help="also train every base weight of Qwen (LM, vision tower, merger, embeddings, LM head) at --full-lr, fp32 masters and AdamW moments sharded across ranks (ShardedFullFT); saves epoch*/base.safetensors, which decode, readout and GRPO load under the adapter; needs --vision-lora (the image path keeps its gradient and checkpointing)")
    parser.add_argument("--full-lr", type=float, default=1e-5, help="--full-ft: peak learning rate of the base weights (same warmup and decay as --lr)")
    parser.add_argument("--vision-lr", type=float, default=1e-4, help="learning rate of the vision LoRA parameter group")
    add_reader_args(parser)
    add_grade_register_args(parser)
    parser.add_argument("--no-vision-grad-ckpt", action="store_true", help="disable gradient checkpointing of the vision blocks under --vision-lora")
    parser.add_argument("--legible-registers", action="store_true", help="set 6b: build each family register from the LM's word embeddings of the family name, the severity words (weighted by the severity head) and the location words (weighted by the location head), plus the projected query; needs --attr-queries --token-per-query")
    parser.add_argument("--attr-loc", action="store_true", help="set 6b: a 6-way location head per family query (whole, sky, background, foreground, edges, local), labels parsed from the rationale's '(location)' phrase; CE added to the attribute term")
    parser.add_argument("--qformer-vision-block", type=lambda v: [int(b) for b in v.split(",")], default=None, help="--qformer-vision: read the vision tower's block N output (0-indexed, 1,280-d, one token per merged LM token: 2x2 patches averaged, window order undone) instead of the merged 3,584-d output. The block-7 registers use N=7; a comma list (7,15) concatenates those blocks' outputs (1,280 x blocks wide)")
    parser.add_argument("--qformer-vision-input", choices=["proj", "direct"], default="proj", help="--qformer-vision: proj = LayerNorm + one linear layer bring the visual tokens to --qformer-width before the blocks; direct = the cross-attention's key/value projections read the tokens at their own width (BLIP-2 style), nothing added in front")
    parser.add_argument("--qformer-score-weight", type=float, default=0.0, help="step 2: weight of MSE(score head on each scale's general query, z-scored MOS); the same loss as --score-weight, kept for the stage 1-3 launchers; 0 = off")
    parser.add_argument("--qformer-blur", action="store_true", help="step 3: a second, blur query per scale, merged into the same register token")
    parser.add_argument("--attr-queries", action="store_true", help="--qformer: one query per distortion family (ATTR_FAMILIES) per scale, each with a presence (BCE) and severity (6-way CE) head; labels parsed from the curated rationale on training rows and taken from the generator on synthetic rows (--where-manifest / --blur-manifest); the true family's map of a regional synthetic image is pulled to its visibility grid")
    parser.add_argument("--ce-weight", type=float, default=1.0, help="set 9a: weight of the response CE; 0 = no text loss (the LM still runs in the forward pass but gets no gradient)")
    parser.add_argument("--train-prompt", choices=["reasoning", "direct"], default="reasoning", help="set 9b: prompt on training rows; direct pairs with a bare-number response manifest")
    parser.add_argument("--attr-weight", type=float, default=0.1, help="--attr-queries: weight of presence BCE + 0.5 severity CE")
    parser.add_argument("--attr-map-weight", type=float, default=0.3, help="--attr-queries: weight of KL(visibility grid || the true family's attention map) on regional synthetic rows")
    parser.add_argument("--qformer-vision-patches", action="store_true", help="--qformer-vision-block: the Q-Former reads all 4 patches of every 2x2 merge unit (one token per 14-px patch) instead of their average; the --qformer-vision-select picker still ranks the unit averages")
    parser.add_argument("--qformer-vision-select", type=int, default=0, help="--qformer-vision: also the top K vision tokens of every view as registers (each through its view's MLP, scoped to its view): --qformer-plus-select without MUSIQ")
    parser.add_argument("--rank-weight", type=float, default=0.0, help="--qformer-vision: ListMLE over same-scene damage chains (original > strength 1 > 2 > 3 of one kind) on the grade head's expected MOS")
    parser.add_argument("--listnet-weight", type=float, default=0.0, help="--qformer-vision: ListNet over each step's real photos (MOS softmax target) on the grade head")
    parser.add_argument("--grade-weight", type=float, default=0.0, help="--qformer-vision: grade head CE against soft equal-count MOS bins")
    parser.add_argument("--grade-bins", type=int, default=10, help="equal-count MOS bins of the grade head")
    parser.add_argument("--rank-scenes", type=int, default=32, help="photos per optimizer step in the ranking side batch (split across ranks)")
    parser.add_argument("--rank-kinds", type=int, default=2, help="damage kinds (chains) per photo")
    parser.add_argument("--damage-set", choices=["v1", "v2"], default="v1", help="the damage vocabulary of the chains: v1 = the 8 PIL kinds "
                        "at strengths 1..3; v2 = cotiqa.damage, 17 KADIS-faithful kinds (adds contrast increase, over-saturation, colour "
                        "shift, mean shift, colour quantisation, posterisation, pixelation, local patches) at KADID levels")
    parser.add_argument("--rank-levels", default=None, help="comma list of the chain's strengths after the original, best first; default "
                        "1,2,3 for v1 and 1,3,5 (KADID levels) for v2")
    parser.add_argument("--contrast-weight", type=float, default=0.0, help="--qformer-vision: Re-IQA-style supervised InfoNCE on a projection of the grade head's Q-Former vector over the same-scene damage copies: positives = the same damage kind and strength on another photo (content-invariant), hard negatives = the same photo under another damage; gathered across ranks")
    parser.add_argument("--contrast-tau", type=float, default=0.1, help="--contrast-weight temperature")
    parser.add_argument("--contrast-dim", type=int, default=128, help="--contrast-weight projection width")
    parser.add_argument("--rank-tau", type=float, default=0.1, help="score temperature (MOS units) of ListMLE and ListNet")
    parser.add_argument("--listnet-tau", type=float, default=0.15, help="target temperature (MOS units) of ListNet")
    parser.add_argument("--rank-label-sd", default=None, help="koniq10k_scores_and_distributions.csv: per-photo MOS standard error for the soft grade bins")
    parser.add_argument("--rank-min-se", type=float, default=0.05, help="floor on the MOS standard error of the soft grade bins")
    parser.add_argument("--attr-human", default=None, help="--attr-queries: koniq++database.csv; correct the training rows' rationale attribute labels with the share of raters who flagged each defect (blur, artifacts -> noise and compression, contrast -> tone, colors)")
    parser.add_argument("--attr-human-drop", type=float, default=0.05, help="--attr-human: drop a family fewer than this share of raters flagged")
    parser.add_argument("--attr-human-add", type=float, default=0.25, help="--attr-human: add a family (as slight) this share of raters flagged but the rationale missed")
    parser.add_argument("--attr-map-all", action="store_true", help="--attr-queries: map loss on every single-family synthetic row, not only the regional ones")
    parser.add_argument("--free-queries", type=int, default=0, help="--qformer: extra unsupervised queries per scale (learn through the LM only)")
    parser.add_argument("--token-per-query", action="store_true", help="--qformer: every query becomes its own LM token (base_j + W q_j) instead of one concatenated register per scale")
    parser.add_argument("--replace-visual", action="store_true", help="--qformer: drop the visual tokens from the prompt; the Q-Former tokens are the LM's only view of the image (set 2: --qformer-vision runs the vision tower outside the LM; set 3: --saliency-input reads the MUSIQ token cache)")
    parser.add_argument("--blur-manifest", default=None, help="step 3: manifest of labelled synthetic images (field 'blur' = severity 0-5); blur loss only, own mini-batches, no LM pass")
    parser.add_argument("--blur-tokens", default=None, help="step 3: per-token MUSIQ cache(s) of --blur-manifest, comma-separated (cache_musiq_tokens.py)")
    parser.add_argument("--blur-weight", type=float, default=0.1, help="step 3: weight of MSE(blur head, severity / 5)")
    parser.add_argument("--blur-batch", type=int, default=0, help="step 3: blur-only images per optimizer step; 0 = one pass over --blur-manifest per epoch")
    parser.add_argument("--where-maps", default=None, help="comma-separated visibility jsonl files (6 x 8 'weights' per image id): where-loss targets")
    parser.add_argument("--where-manifest", default=None, help="manifest of images with a where target but no MOS/response: where loss only, own mini-batches")
    parser.add_argument("--where-tokens", default=None, help="per-token MUSIQ cache of --where-manifest (cache_musiq_tokens.py)")
    parser.add_argument("--lambda-where", type=float, default=0.0, help="weight of KL(target || pooled saliency map); 0 = off (default behaviour unchanged)")
    parser.add_argument("--where-scale", type=int, default=2, help="MUSIQ scale id whose map is supervised (2 = native)")
    parser.add_argument("--where-batch", type=int, default=0, help="where-only images per optimizer step; 0 = one pass over --where-manifest per epoch")
    parser.add_argument("--score-digit-weight", type=float, default=0.0, help="the ones, tenths and hundredths digits of the answer (D.DD after <answer>) leave the response cross-entropy average and get their own soft-target loss (Gaussian over 0-9, spread 0.5 digit, equal weight per digit) at this weight; 0 = off")
    parser.add_argument("--score-weight", type=float, default=0.0, help="saliency registers: weight of MSE(linear head on each scale's register MLP hidden layer, z-scored MOS), a direct score loss with no LM in the path; 0 = off (default behaviour unchanged)")
    parser.add_argument("--typed-queries", action="store_true", help="saliency registers: add one learned query per distortion family (TYPED_FAMILIES), each its own global register with presence / severity heads and its own map")
    parser.add_argument("--typed-scale", type=int, default=2, help="--typed-queries: MUSIQ scale id the typed queries attend (2 = native, the where grid)")
    parser.add_argument("--typed-layers", type=int, default=2, help="--typed-queries: (self-attention, cross-attention, FFN) blocks")
    parser.add_argument("--typed-heads", type=int, default=6, help="--typed-queries: attention heads")
    parser.add_argument("--typed-score", action="store_true", help="--typed-queries: the score loss also reads MOS from the families' expected severities (typed queries in the score path)")
    parser.add_argument("--typed-fuse-stable", action="store_true", help="--typed-fuse: fused term rescaled to each register's RMS, gate capped at 0.3, fusion dropped for 20%% of training examples")
    parser.add_argument("--typed-fuse", action="store_true", help="--typed-queries: the saliency registers cross-attend to the typed query outputs through a zero-initialised tanh gate")
    parser.add_argument("--typed-name-init", action="store_true", help="--typed-queries: each typed register starts from the LM embedding of its family name")
    parser.add_argument("--typed-evidence", action="store_true", help="--typed-queries: every labelled training response opens with an evidence line over the 7 families (evidence_line), so the reasoning reads the typed registers out")
    parser.add_argument("--typed-weight", type=float, default=0.1, help="--typed-queries: weight of presence BCE + 0.5 * severity CE")
    parser.add_argument("--typed-where", type=float, default=1.0, help="--typed-queries: weight of the where KL on the true family's typed map (single-family where rows)")
    parser.add_argument("--typed-labels", default=None, help="--typed-queries: JSON id -> {family: severity 1-5} for train-manifest images (scripts/reasondata/make_typed_labels.py); without it only the synthetic where rows are labelled")
    parser.add_argument("--qformer", action="store_true", help="pool each scale with a Q-Former (QFormerRegister) instead of the saliency scorer; --score-weight then reads its general queries")
    parser.add_argument("--qformer-layers", type=int, default=2, help="--qformer: number of (self-attention, cross-attention, FFN) blocks")
    parser.add_argument("--qformer-heads", type=int, default=6, help="--qformer: attention heads")
    parser.add_argument("--plus-saliency-scale", type=int, default=None, help="--qformer: add one saliency register pooled from this MUSIQ scale id (2 = native); --lambda-where and --where-scale then supervise its map only")
    parser.add_argument("--qformer-plus-select", type=int, default=0, help="--qformer: also the top K MUSIQ tokens of every scale as "
                        "registers (SaliencyRegister --saliency-select K over --saliency-scale-map), each scoped to its scale's view")
    parser.add_argument("--plus-saliency-score", action="store_true", help="--plus-saliency-scale: give the saliency register a --score-weight head too")
    parser.add_argument("--target-norm", choices=["none", "center", "whiten"], default="none",
                        help="center or PCA-whiten the teacher targets before the cosine loss")
    parser.add_argument("--target-dim", type=int, default=256, help="whitened components kept")
    parser.add_argument("--head", choices=["linear", "frozen", "lowrank"], default="linear",
                        help="register projection: trainable linear, frozen random, or low rank")
    parser.add_argument("--head-rank", type=int, default=64)
    parser.add_argument("--reg-visible", action="store_true",
                        help="response attends to the register; register kept at inference")
    parser.add_argument("--reg-init", choices=["normal", "mean-embed"], default="normal",
                        help="register init: N(0, 0.02) or the mean input embedding (a plausible token)")
    parser.add_argument("--aux-layer", type=int, default=None,
                        help="hidden_states index for the register state (default: post-norm last layer)")
    parser.add_argument("--answer-aux", choices=["none", "mos"], default="none",
                        help="readout loss on the <answer> state: MSE to z-scored MOS")
    parser.add_argument("--lambda-answer", type=float, default=0.1)
    parser.add_argument("--soft-answer", type=float, default=0.0,
                        help="weight of KL(target || model) over the digit tokens 1-5 at the first answer digit (D1, DeQA-style soft label), added to the CE; 0 = off")
    parser.add_argument("--soft-answer-targets", default=None,
                        help="--soft-answer: JSON id -> 5 probabilities of the first answer digit (N(MOS, rating SD) mass in [1,2) ... [5,inf))")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--accum", type=int, default=16)
    parser.add_argument("--lambda-aux", type=float, default=None)
    parser.add_argument("--latent-steps", type=int, default=8)
    parser.add_argument("--max-pixels", type=int, default=200704,
                        help="processor pixel cap; 200704 (~448^2) was the pilot setting and downsamples "
                             "KonIQ ~4x in area, 1003520 keeps 1024x768 at native resolution")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--fidelity-weight", type=float, default=0.0,
                        help="DeQA-style Thurstone fidelity loss on the first-digit expected score against a bank of this rank's recent detached predictions; 0 = off")
    parser.add_argument("--fidelity-targets", default=None, help="--fidelity-weight: JSON id -> [MOS, rating SD]")
    parser.add_argument("--aes-targets", default=None,
                        help="--qformer-vision: JSON id -> aesthetic score (e.g. TOPIQ-IAA, score_aesthetic.py); an aesthetic head on each "
                             "view's general query regresses its z-score (MSE, --aes-weight) so the registers carry aesthetics")
    parser.add_argument("--aes-weight", type=float, default=0.1, help="--aes-targets: weight of the aesthetic MSE")
    parser.add_argument("--fidelity-bank", type=int, default=256, help="--fidelity-weight: bank size of detached (score, variance, MOS, SD)")
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--limit", type=int, default=0, help="debug: first N training rows")
    parser.add_argument("--eval", action="append", default=[],
                        help="MANIFEST:MODE, decoded after training; repeatable")
    parser.add_argument("--eval-limit", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--loader-threads", type=int, default=4,
                        help="threads that prepare the next examples (image decode, scale views, processor) while the GPU "
                             "trains; 0 = inline, the original loop. Order and inputs are identical either way")
    parser.add_argument("--pack", type=int, default=1,
                        help="examples per packed FlashAttention-3 forward (needs --attn flash_attention_3); 1 = one at a time")
    parser.add_argument("--profile-steps", type=int, default=0,
                        help="time N optimizer steps (CPU wait vs GPU work per example), write profile.json and stop")
    args = parser.parse_args()
    if args.qformer_score_weight > 0:  # the stage 1-3 launchers' name for the same direct score loss
        args.score_weight = args.qformer_score_weight

    lam = DEFAULT_LAMBDA[args.arm] if args.lambda_aux is None else args.lambda_aux
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    # Data parallel: every optimizer step's `accum` examples are split across ranks (rank r takes positions
    # r, r + world, ...), and gradients are summed, so a step sees the same examples and the same summed
    # gradient as on one GPU.
    rank, world = init_distributed()
    if world > args.accum:
        raise ValueError(f"{world} ranks but --accum {args.accum}: every rank needs at least one example per step")
    global SCOPE_EVERY_REGISTER, ZOOM_REGISTERS, GLOBAL_TAIL, REGISTER_VIEWS
    SCOPE_EVERY_REGISTER = args.saliency_select > 0
    ZOOM_REGISTERS = bool(args.zoom_registers)
    if ZOOM_REGISTERS and not args.zoom_boxes:
        raise ValueError("--zoom-registers needs --zoom-boxes")
    if args.zoom_crops > 1 and not args.qformer_vision:
        raise ValueError("--zoom-crops > 1 is only wired for --qformer-vision")
    if args.saliency_grid and (args.saliency_select or args.qformer or not args.saliency_input or args.saliency_cls):
        raise ValueError("--saliency-grid goes with the saliency registers alone (no --saliency-select, --qformer, --saliency-cls)")
    if args.fidelity_weight > 0 and (args.pack > 1 or not args.fidelity_targets):
        raise ValueError("--fidelity-weight needs --fidelity-targets and the per-row path (no --pack)")
    if args.soft_answer > 0 and (args.pack > 1 or not args.soft_answer_targets):
        raise ValueError("--soft-answer needs --soft-answer-targets and the per-row path (no --pack)")
    if args.saliency_fuse_rest and not args.saliency_select:
        raise ValueError("--saliency-fuse-rest needs --saliency-select")
    if args.saliency_grid and args.pack > 1:
        raise ValueError("--saliency-grid is not wired into the --pack path")
    REGISTER_VIEWS = grid_views(parse_grid(args.saliency_grid, len(args.saliency_scale_map.split(",")))) if args.saliency_grid else None
    GLOBAL_TAIL = len(TYPED_FAMILIES) if args.typed_queries else 0
    if args.typed_queries and (args.qformer or not args.saliency_input):
        raise ValueError("--typed-queries goes with the saliency registers (--saliency-input, no --qformer)")
    if (args.typed_score or args.typed_fuse or args.typed_name_init or args.typed_evidence) and not args.typed_queries:
        raise ValueError("--typed-score, --typed-fuse, --typed-name-init and --typed-evidence need --typed-queries")
    if args.typed_evidence and not args.typed_labels:
        raise ValueError("--typed-evidence writes the train images' labels: give --typed-labels")
    if args.typed_score and args.score_weight <= 0:
        raise ValueError("--typed-score is trained by the score loss: give --score-weight > 0")
    if args.typed_queries and args.pack > 1:
        raise ValueError("--typed-queries is not wired into the --pack path")
    if args.typed_queries and args.typed_scale != args.where_scale:
        raise ValueError("--typed-scale must equal --where-scale (the typed where KL uses the where grid)")
    if (args.saliency_select or args.lambda_consistency) and not args.saliency_input:
        raise ValueError("--saliency-select and --lambda-consistency need --saliency-input")
    if args.lambda_consistency and args.score_weight <= 0:
        raise ValueError("--lambda-consistency reads the score heads: give --score-weight > 0")
    if args.pack > 1 and (args.attn != "flash_attention_3" or args.arm == "latent" or args.answer_aux != "none"):
        raise ValueError("--pack needs --attn flash_attention_3 and supports the baseline and register arms without --answer-aux")
    if args.pack > 1 and (args.qformer_vision or args.attr_queries or args.qformer_blur or args.replace_visual or args.vision_lora):
        raise ValueError("--pack does not support --qformer-vision, --attr-queries, --qformer-blur, --replace-visual or --vision-lora (one example at a time)")
    if args.xattn_layers and (args.pack > 1 or args.replace_visual or not args.qformer_vision):
        raise ValueError("--xattn-layers runs one example at a time beside --qformer-vision with the image in the prompt (no --pack, no --replace-visual)")

    processor, peft_model, base = load_model(args.model, args.lora_rank, args.lora_alpha, args.max_pixels, args.attn,
                                             vision_lora=args.vision_lora, vision_rank=args.vision_lora_rank,
                                             vision_grad_ckpt=not args.no_vision_grad_ckpt)
    if args.full_ft and not args.vision_lora:
        raise ValueError("--full-ft needs --vision-lora (the image features keep their gradient and the vision blocks their checkpointing)")
    full_named = []
    if args.full_ft:
        for n, p in base.named_parameters():
            if "lora_" not in n:
                p.requires_grad_(True)
                full_named.append((n, p))
        print(json.dumps({"full_ft": True, "full_lr": args.full_lr, "full_params": sum(p.numel() for _, p in full_named),
                          "full_tensors": len(full_named)}), flush=True)
    full_ids = {id(p) for _, p in full_named}
    if args.vision_lora:
        n_vis = sum(p.numel() for n, p in peft_model.named_parameters() if p.requires_grad and ".visual." in n)
        n_lm = sum(p.numel() for n, p in peft_model.named_parameters() if p.requires_grad and ".visual." not in n)
        print(json.dumps({"vision_lora": True, "vision_lora_rank": args.vision_lora_rank, "vision_lr": args.vision_lr,
                          "vision_lora_params": n_vis, "lm_lora_params": n_lm,
                          "vision_grad_ckpt": not args.no_vision_grad_ckpt}), flush=True)
    tokenizer = processor.tokenizer
    hidden = base.config.text_config.hidden_size
    device = "cuda"

    scales = [s.strip() for s in args.scales.split(",")]
    if args.zoom_boxes:
        print(json.dumps({"zoom_boxes": args.zoom_boxes, "zoom_crops": args.zoom_crops, "zoom_subject": args.zoom_subject, "zoom_atypical": args.zoom_atypical, "n": load_zoom_boxes(args.zoom_boxes, args.zoom_crops, args.zoom_subject, args.zoom_atypical)}), flush=True)
    extra = torch.nn.ParameterDict()
    targets = []  # one {image id: target} map per register (scale)
    queues = []  # per-scale FIFO of other images' targets (InfoNCE negatives)
    norm_stats, aux_floor = {}, None
    teacher_reg = None
    vision = bool(args.qformer_vision)
    if (args.qformer_score_weight > 0 or args.qformer_blur or vision) and not args.qformer:
        raise ValueError("--qformer-score-weight, --qformer-blur and --qformer-vision need --qformer")
    if vision and (args.saliency_input or args.saliency_cls):
        raise ValueError("--qformer-vision takes no --saliency-input / --saliency-cls (the tokens come from the VLM)")
    if vision and args.plus_saliency_scale is not None:
        raise ValueError("--qformer-vision takes no --plus-saliency-scale (there is no MUSIQ token cache to pool)")
    if args.qformer_blur and not args.blur_manifest:
        raise ValueError("--qformer-blur needs --blur-manifest")
    if args.qformer_blur and not vision and not args.blur_tokens:
        raise ValueError("--qformer-blur needs --blur-tokens (or --qformer-vision)")
    if args.qformer_plus_select and (not args.qformer or vision or args.replace_visual or args.plus_saliency_scale is not None
                                     or args.saliency_select):
        raise ValueError("--qformer-plus-select needs --qformer over MUSIQ tokens, without --qformer-vision, --replace-visual, "
                         "--plus-saliency-scale or --saliency-select")
    if (args.attr_queries or args.free_queries or args.token_per_query) and not args.qformer:
        raise ValueError("--attr-queries, --free-queries and --token-per-query need --qformer")
    if args.qformer_vision_patches and (not vision or args.qformer_vision_block is None or args.replace_visual or args.xattn_layers):
        raise ValueError("--qformer-vision-patches needs --qformer-vision --qformer-vision-block (patches exist only before "
                         "the merger), without --replace-visual or --xattn-layers")
    if args.score_digit_weight > 0 and (args.pack > 1 or args.arm == "latent"):
        raise ValueError("--score-digit-weight does not support --pack or the latent arm")
    if args.replace_visual and not args.qformer:
        raise ValueError("--replace-visual needs --qformer (the Q-Former tokens replace the prompt's visual tokens; "
                         "set 2: --qformer-vision reads Qwen's vision tower, set 3: --saliency-input reads MUSIQ tokens)")
    capture = None
    reader = None
    if args.arm == "register" and vision:
        init = base.model.get_input_embeddings().weight.detach().float().mean(0, keepdim=True)
        teacher_reg = build_vision_qformer_register(args, scales, base, hidden, device, init)
        capture = (BlockCapture(base, args.qformer_vision_block, patches=args.qformer_vision_patches)
                   if args.qformer_vision_block is not None else None)
        reader = build_reader(args, base, len(teacher_reg.scale_map), device, capture)
        if reader is not None:
            print(json.dumps({"xattn": reader.config(), "xattn_params": sum(p.numel() for p in reader.parameters())}), flush=True)
        args.reg_visible = True
        head = {"teacher": teacher_reg}
        print(json.dumps({"scales": scales, "qformer": True, "qformer_vision": True, "qformer_width": args.qformer_width,
                          "qformer_vision_input": args.qformer_vision_input, "vision_dim": teacher_reg.vis_dim, "qformer_vision_block": args.qformer_vision_block,
                          "qformer_layers": args.qformer_layers, "qformer_heads": args.qformer_heads,
                          "registers": int(teacher_reg.base.shape[0]) + (len(teacher_reg.scale_map) * args.qformer_vision_select) + int(teacher_reg.grade_head is not None),
                          "grade_register": teacher_reg.grade_head is not None,
                          "views": len(teacher_reg.scale_map), "assign": getattr(teacher_reg, "qf_assign", teacher_reg.assign),
                          "qformer_vision_select": args.qformer_vision_select, "qformer_vision_patches": args.qformer_vision_patches,
                          "score_digit_weight": args.score_digit_weight, "zoom_boxes": args.zoom_boxes, "zoom_crops": args.zoom_crops, "zoom_subject": args.zoom_subject, "zoom_atypical": args.zoom_atypical,
                          "saliency_dropout": args.saliency_dropout,
                          "score_weight": args.score_weight, "qformer_blur": args.qformer_blur,
                          "reg_visible": True,
                          "qformer_params": sum(p.numel() for p in teacher_reg.parameters())}), flush=True)
    elif args.arm == "register" and args.saliency_input:
        init = base.model.get_input_embeddings().weight.detach().float().mean(0, keepdim=True)
        build = build_qformer_register if args.qformer else build_saliency_register
        teacher_reg = build(args, scales, hidden, device, init)
        args.reg_visible = True
        head = {"teacher": teacher_reg}
        print(json.dumps({"scales": scales, "saliency_input": args.saliency_input, "saliency_cls": args.saliency_cls,
                          "registers": int(teacher_reg.base.shape[0]), "shared_scorer": not args.saliency_per_scale,
                          "scale_map": teacher_reg.scale_map, "saliency_dropout": args.saliency_dropout,
                          "teacher_control": args.teacher_control, "reg_visible": True, "qformer": args.qformer,
                          "qformer_layers": args.qformer_layers, "qformer_heads": args.qformer_heads,
                          "plus_saliency_scale": args.plus_saliency_scale, "plus_saliency_score": args.plus_saliency_score,
                          "qformer_plus_select": args.qformer_plus_select,
                          "register_params": sum(p.numel() for p in teacher_reg.parameters())}), flush=True)
    elif args.arm == "register" and args.teacher_input:
        init = base.model.get_input_embeddings().weight.detach().float().mean(0, keepdim=True).repeat(len(scales), 1)
        teacher_reg = build_teacher_register(args, scales, hidden, device, init)
        args.reg_visible = True  # an input-side register only makes sense when the response sees it
        head = {"teacher": teacher_reg}
        print(json.dumps({"scales": scales, "teacher_input": args.teacher_input, "teacher_dims": teacher_reg.dims,
                          "teacher_control": args.teacher_control, "reg_visible": True}), flush=True)
    elif args.arm == "register":
        if not args.features:
            raise ValueError("register arm needs --features")
        files = args.features if len(args.features) > 1 else args.features * len(scales)
        if len(files) != len(scales):
            raise ValueError("give one --features per scale, or a single one shared by every scale")
        loaded = []
        shared_stats = None
        for k, path in enumerate(files):
            cache = np.load(path)
            if args.scale_contrast and k > 0:
                # same space as the first scale, so a difference of targets is meaningful
                feats, stats = apply_target_stats(cache["features"], shared_stats), shared_stats
            else:
                stats_path = f"{path}.{args.target_norm}{args.target_dim}.npz" if args.target_norm != "none" else None
                feats, stats = normalize_targets(cache["features"], args.target_norm, args.target_dim,
                                                 cache_path=stats_path, source=features_signature(path))
                shared_stats = stats
            loaded.append((list(map(str, cache["ids"])), feats, stats))
        if args.scale_contrast:
            native_target = dict(zip(loaded[0][0], loaded[0][1]))
            for k in range(1, len(loaded)):
                ids_k, feats_k, stats_k = loaded[k]
                diff = np.stack([feats_k[j] - native_target[i] for j, i in enumerate(ids_k)])
                diff = diff - diff.mean(0, keepdims=True)  # no mean-vector shortcut for the cosine mode
                diff = diff / (np.linalg.norm(diff, axis=1, keepdims=True) + 1e-8)
                loaded[k] = (ids_k, diff.astype(np.float32), stats_k)
        floors, dims = [], []
        for k, (ids_k, feats, stats) in enumerate(loaded):
            if args.target_control == "shuffle":
                # Same target vectors, reassigned across images: tests whether per-image targets matter.
                feats = feats[np.random.RandomState(args.seed + k).permutation(len(feats))]
            floors.append(mean_vector_floor(feats))
            dims.append(int(feats.shape[1]))
            norm_stats[f"scale{scales[k]}"] = stats
            targets.append({i: torch.tensor(v, device=device) for i, v in zip(ids_k, feats)})
            queues.append([])
        n_reg = len(scales)
        if n_reg == 1:
            norm_stats, aux_floor = norm_stats[f"scale{scales[0]}"], floors[0]
        else:
            aux_floor = floors
        if args.reg_init == "mean-embed":
            init = base.model.get_input_embeddings().weight.detach().float().mean(0, keepdim=True).repeat(n_reg, 1)
        else:
            init = torch.randn(n_reg, hidden, device=device) * 0.02
        extra["register"] = torch.nn.Parameter(init.to(device))
        heads = [build_head(args.head, hidden, d, args.head_rank, device) for d in dims]
        head = {"proj": heads[0] if n_reg == 1 else torch.nn.ModuleList(heads)}
        print(json.dumps({"scales": scales, "target_dim": dims, "target_norm": args.target_norm,
                          "target_mode": args.target_mode, "scale_contrast": args.scale_contrast,
                          "head": args.head, "reg_visible": args.reg_visible,
                          "aux_floor_predict_mean": aux_floor}), flush=True)
    elif args.arm == "latent":
        head = {"g": torch.nn.Linear(hidden, hidden, device=device)}
    else:
        head = {}
    if args.answer_aux == "mos":
        head["ans"] = torch.nn.Linear(hidden, 1, device=device)
    rank_on = args.rank_weight > 0 or args.listnet_weight > 0 or args.grade_weight > 0 or args.contrast_weight > 0
    dcfg = damage_config(args)  # the chains' damage kinds, strengths and copy function (--damage-set, --rank-levels)
    if rank_on:  # grade head on the Q-Former's general queries; decode ignores it (not under teacher.)
        if not vision:
            raise ValueError("--rank-weight / --listnet-weight / --grade-weight need --qformer-vision")
        head["grade"] = (teacher_reg.grade_head if getattr(teacher_reg, "grade_head", None) is not None  # --grade-register: the register's own
                         else torch.nn.Linear(int(teacher_reg.queries.shape[-1]), args.grade_bins, device=device))
        if args.contrast_weight > 0:  # projection for the damage-contrast loss; decode ignores it
            width = int(teacher_reg.queries.shape[-1])
            head["contrast"] = torch.nn.Sequential(torch.nn.Linear(width, width, device=device), torch.nn.GELU(),
                                                   torch.nn.Linear(width, args.contrast_dim, device=device))
    aux_modules = torch.nn.ModuleDict({k: v for k, v in head.items()}).float()

    def reg_for(image_id):
        return teacher_reg(image_id) if teacher_reg is not None else extra["register"]

    if args.score_weight > 0 and (teacher_reg is None or not (args.saliency_input or vision)):
        raise ValueError("--score-weight needs the saliency-register arm (--arm register --saliency-input or --qformer-vision)")

    rows = read_manifest(args.train_manifest)
    if args.limit:
        rows = rows[:args.limit]
    where_targets, where_rows, where_batch, where_k, cells_cache = {}, [], 0, None, {}
    need_where = args.lambda_where > 0 or (args.attr_queries and bool(args.where_manifest))
    if need_where:
        if teacher_reg is None or not (args.saliency_input or vision):
            raise ValueError("--lambda-where needs the saliency-register arm (--arm register --saliency-input or --qformer-vision)")
        if not args.where_maps:
            raise ValueError("--lambda-where needs --where-maps")
        if args.where_scale not in teacher_reg.scale_map:
            raise ValueError(f"--where-scale {args.where_scale} is pooled by no register (scale map {teacher_reg.scale_map})")
        where_k = teacher_reg.scale_map.index(args.where_scale)
        where_targets = load_where_maps(args.where_maps.split(","))
        if args.where_manifest:
            all_where = read_manifest(args.where_manifest)
            if vision:  # the where rows go through the vision tower as images; no MUSIQ cache
                where_rows = [r for r in all_where if r["id"] in where_targets]
            else:
                if not args.where_tokens:
                    raise ValueError("--where-manifest needs --where-tokens (its MUSIQ token cache)")
                teacher_reg.extra_data.append(load_token_data(args.where_tokens, None, "none", args.seed))
                where_rows = [r for r in all_where if r["id"] in where_targets and r["id"] in teacher_reg.extra_data[-1]["index"]]
            where_batch = args.where_batch or math.ceil(len(where_rows) / math.ceil(len(rows) / args.accum))
            if len(where_rows) < len(all_where):
                print(json.dumps({"where_rows_without_target_or_tokens": len(all_where) - len(where_rows)}), flush=True)
        print(json.dumps({"lambda_where": args.lambda_where, "where_scale": args.where_scale, "where_register": where_k,
                          "where_targets": len(where_targets), "where_only_rows": len(where_rows), "where_batch": where_batch,
                          "train_rows_with_where_target": int(sum(r["id"] in where_targets for r in rows))}), flush=True)

    def cells_for(image_id):
        """Grid cell of every where-scale token of the image whose register forward just ran (cached per layout)."""
        if vision:  # the map lies on the native view's token grid; one cell layout per grid shape
            key = teacher_reg.grids[where_k]
            if key not in cells_cache:
                cells = grid_cells(*key)
                if capture is not None and capture.patches:  # the 4 patches of a merge unit share its cell
                    cells = np.repeat(cells, 4)
                cells_cache[key] = torch.from_numpy(cells).to(device)
        else:
            key = image_id
            if key not in cells_cache:
                d, i = teacher_reg.lookup(image_id)
                cells = token_cells(d["scale"][i].numpy(), d["mask"][i].numpy(), d["hse"][i], args.where_scale)
                cells_cache[key] = torch.from_numpy(cells).to(device)
        return cells_cache[key]

    def where_term(image_id):
        """KL(visibility target || where-scale map pooled onto the grid) for the image whose register forward just ran."""
        w = teacher_reg.last_maps[where_k]
        target = torch.from_numpy(where_targets[image_id]).to(device)
        return where_kl(target, pooled_map(w, cells_for(image_id)))

    def feed(row):
        """Vision Q-Former: set the register input to the frozen vision-tower tokens of a row with no LM pass."""
        image = Image.open(Path(args.data_root) / row["image"]).convert("RGB")
        teacher_reg.set_tokens(*vision_tokens(base, processor, image, scales, device, capture=capture,
                                              crop_box=side_crop(row["id"], image)))

    blur_rows, blur_batch = [], 0
    if args.qformer_blur:
        if vision:
            blur_rows = [r for r in read_manifest(args.blur_manifest) if r["split"] == "train"]
        else:
            blur_caches = [load_token_data(path, None, "none", args.seed) for path in args.blur_tokens.split(",")]
            teacher_reg.extra_data.extend(blur_caches)
            blur_rows = [r for r in read_manifest(args.blur_manifest)
                         if r["split"] == "train" and any(r["id"] in c["index"] for c in blur_caches)]
        blur_batch = args.blur_batch or math.ceil(len(blur_rows) / math.ceil(len(rows) / args.accum))
        print(json.dumps({"blur_weight": args.blur_weight, "blur_rows": len(blur_rows), "blur_batch": blur_batch,
                          "blur_positive": int(sum(r["blur"] > 0 for r in blur_rows))}), flush=True)

    if getattr(teacher_reg, "legible", False):
        teacher_reg.set_word_embeddings(tokenizer, base.model.get_input_embeddings())
    attr_on = bool(args.attr_queries)
    attr_labels, attr_map_ok, attr_loc_labels = {}, set(), {}
    where_ids = {r["id"] for r in where_rows}
    blur_attr_rows = []
    if attr_on:
        leaf_family = load_leaf_family()
        n_text = 0
        human = load_attr_human(args.attr_human) if args.attr_human else None
        n_human = 0
        for r in rows:  # training rows: the curated rationale names each attribute with a severity
            attr_labels[r["id"]] = attr_labels_from_text(r.get("rationale") or r.get("response") or "")
            flags = human.get(os.path.basename(r["id"])) if human is not None else None
            if flags is not None:
                attr_labels[r["id"]] = attr_labels_with_humans(attr_labels[r["id"]], flags, args.attr_human_drop, args.attr_human_add)
                n_human += 1
            n_text += bool(attr_labels[r["id"]])
        if human is not None:
            print(json.dumps({"attr_human": args.attr_human, "rows_corrected": n_human, "drop_below": args.attr_human_drop,
                              "add_above": args.attr_human_add}), flush=True)
            if args.attr_loc:
                attr_loc_labels[r["id"]] = attr_loc_labels_from_text(r.get("rationale") or r.get("response") or "")
        for r in where_rows:  # synthetic where rows: generator truth; regional ones also supervise the map
            attr_labels[r["id"]] = attr_labels_from_synth(r, leaf_family)
            if r["id"] in where_targets and (args.attr_map_all or r.get("kind") == "regional"):
                attr_map_ok.add(r["id"])
        blur_attr_rows = [r for r in blur_rows if r["id"] not in where_ids]
        for r in blur_attr_rows:
            attr_labels[r["id"]] = attr_labels_from_synth(r, leaf_family)
        fam_counts = {f: int(sum(f in attr_labels[r["id"]] for r in rows)) for f in ATTR_FAMILIES}
        print(json.dumps({"attr_queries": ATTR_FAMILIES, "attr_weight": args.attr_weight, "attr_map_weight": args.attr_map_weight,
                          "free_queries": args.free_queries, "token_per_query": args.token_per_query,
                          "replace_visual": args.replace_visual, "lm_tokens_from_register": int(teacher_reg.base.shape[0]),
                          "train_rows_with_any_attr": n_text, "train_present_per_family": fam_counts,
                          "synthetic_labelled": len(where_rows) + len(blur_attr_rows), "attr_map_rows": len(attr_map_ok),
                          "legible_registers": args.legible_registers, "attr_loc": args.attr_loc,
                          "loc_labelled_rows": int(sum(bool(v) for v in attr_loc_labels.values())),
                          "loc_class_counts": {l: int(sum(list(v.values()).count(i) for v in attr_loc_labels.values())) for i, l in enumerate(ATTR_LOC)} if args.attr_loc else None,
                          "register_params": sum(p.numel() for p in teacher_reg.parameters())}), flush=True)

    def attr_terms(image_id, want_map):
        """(presence BCE, severity CE, map KL or None) of the attribute queries for the image whose forward just ran."""
        lab = attr_labels[image_id]
        pres, sev = teacher_reg.attr_pred()  # (n_scales, n_attr), (n_scales, n_attr, 6)
        present = getattr(teacher_reg, "last_present", None)  # --zoom-registers: no crop, no zoom-scale terms
        if present is not None and not bool(present.all()):
            pres, sev = pres[present], sev[present]
        tgt = torch.tensor([1.0 if f in lab else 0.0 for f in ATTR_FAMILIES], device=device).expand_as(pres)
        a_bce = F.binary_cross_entropy_with_logits(pres, tgt)
        sev_t = torch.tensor([min(5, int(lab.get(f, 0))) for f in ATTR_FAMILIES], device=device).repeat(pres.shape[0])
        a_ce = F.cross_entropy(sev.reshape(-1, ATTR_LEVELS), sev_t)
        loc_lab = attr_loc_labels.get(image_id) if args.attr_loc else None
        if loc_lab:  # location CE on the families the rationale locates (KonIQ rows only), folded into the class term
            loc = teacher_reg.loc_pred()  # (n_scales, n_attr, n_loc)
            if present is not None and not bool(present.all()):
                loc = loc[present]
            idx = [k for k, f in enumerate(ATTR_FAMILIES) if f in loc_lab]
            loc_t = torch.tensor([loc_lab[ATTR_FAMILIES[k]] for k in idx], device=device).repeat(loc.shape[0])
            a_ce = a_ce + F.cross_entropy(loc[:, idx].reshape(-1, loc.shape[-1]), loc_t)
        a_map = None
        if want_map and image_id in where_targets:
            present = [k for k, f in enumerate(ATTR_FAMILIES) if f in lab]
            if len(present) == 1:
                w = teacher_reg.last_attr_maps[where_k][present[0]]
                a_map = where_kl(torch.from_numpy(where_targets[image_id]).to(device), pooled_map(w, cells_for(image_id)))
        return a_bce, a_ce, a_map

    typed_mod, typed_labels = None, {}
    if args.typed_queries:
        typed_mod = teacher_reg
        if args.typed_labels:
            typed_labels = json.load(open(args.typed_labels))
        for r in where_rows:  # synthetic where rows: their one family at its level, every other family absent
            fam = TYPED_SYNTH_FAMILY.get(r.get("family"))
            if fam is not None:
                typed_labels[r["id"]] = {fam: int(r["level"])}
        if args.typed_name_init:
            emb = base.model.get_input_embeddings().weight.detach().float()
            with torch.no_grad():
                for k, fam in enumerate(TYPED_FAMILIES):
                    teacher_reg.typed.base[k] = emb[tokenizer(" " + fam, add_special_tokens=False).input_ids].mean(0)
        if args.typed_evidence:
            n_ev = 0
            for r in rows:
                if r["id"] in typed_labels and r["response"].startswith("<think>"):
                    r["response"] = "<think>" + evidence_line(typed_labels[r["id"]]) + r["response"][len("<think>"):]
                    n_ev += 1
            print(json.dumps({"typed_evidence_rows": n_ev, "example": rows[0]["response"][:160]}), flush=True)
        print(json.dumps({"typed_queries": TYPED_FAMILIES, "typed_scale": args.typed_scale, "typed_labelled": len(typed_labels),
                          "typed_train_rows_labelled": int(sum(r["id"] in typed_labels for r in rows)),
                          "typed_params": sum(p.numel() for p in teacher_reg.typed.parameters())}), flush=True)

    def typed_terms(image_id):
        """(presence BCE + 0.5 severity CE, where KL on the true family's typed map or None) for the last forward's image."""
        lab = typed_labels[image_id]
        pres_logit, sev_logit = typed_mod.typed_pred()
        target = torch.tensor([1.0 if f in lab else 0.0 for f in TYPED_FAMILIES], device=device)
        loss = F.binary_cross_entropy_with_logits(pres_logit, target)
        sev_t = torch.tensor([min(5, max(0, int(lab.get(f, 0)))) for f in TYPED_FAMILIES], device=device)
        loss = loss + 0.5 * F.cross_entropy(sev_logit, sev_t)
        present = [k for k, f in enumerate(TYPED_FAMILIES) if f in lab]
        twhere = None
        if image_id in where_targets and len(present) == 1:
            if image_id not in cells_cache:
                d, i = teacher_reg.lookup(image_id)
                cells = token_cells(d["scale"][i].numpy(), d["mask"][i].numpy(), d["hse"][i], args.where_scale)
                cells_cache[image_id] = torch.from_numpy(cells).to(device)
            tgt = torch.from_numpy(where_targets[image_id]).to(device)
            twhere = where_kl(tgt, pooled_map(typed_mod.typed_maps[present[0]], cells_cache[image_id]))
        return loss, twhere

    answer_ids = tokenizer("<answer>", add_special_tokens=False).input_ids
    digit_centers = torch.arange(1, 6, device=device, dtype=torch.float32) + 0.5
    score_digit_ids = None
    if args.score_digit_weight > 0:
        score_digit_ids = [tokenizer(str(d), add_special_tokens=False).input_ids for d in range(10)]
        if any(len(ids) != 1 for ids in score_digit_ids):
            raise ValueError(f"--score-digit-weight: the digits 0-9 must be single tokens, got {score_digit_ids}")
        score_digit_ids = [ids[0] for ids in score_digit_ids]
        print(json.dumps({"score_digit_weight": args.score_digit_weight, "score_digit_tokens": score_digit_ids}), flush=True)
    digit_values = torch.arange(10, device=device, dtype=torch.float32)

    def score_digit_term(response_ids, hidden, pos):
        """Soft-target CE of the answer's ones, tenths and hundredths digits (response tokens pos+1, pos+3, pos+4 of
        'D.DD' after <answer>; hidden[i] predicts token i+1), Gaussian targets over 0-9 with spread 0.5 digit, equal weight."""
        true_ids = response_ids[[pos + 1, pos + 3, pos + 4]].tolist()
        if any(t not in score_digit_ids for t in true_ids):
            raise ValueError(f"answer is not D.DD after <answer>: tokens {true_ids}")
        true = torch.tensor([score_digit_ids.index(t) for t in true_ids], device=device, dtype=torch.float32)
        target = torch.softmax(-(digit_values[None] - true[:, None]) ** 2 / (2 * 0.5 ** 2), dim=-1)
        logp = torch.log_softmax(base.lm_head(hidden[[pos, pos + 2, pos + 3]]).float(), dim=-1)[:, score_digit_ids]
        return -(target * logp).sum(-1).mean()

    def fidelity_term(logq, mos, sd):
        """DeQA's Thurstone fidelity between this image and the bank: 1 - sqrt(p q) - sqrt((1-p)(1-q)), where p is the
        MOS-based probability that this image beats a bank image and q the predicted one, from the first-digit
        expected score (digit d at d + 0.5) and its variance; the bank holds detached recent predictions."""
        prob = logq.exp()
        score = (prob * digit_centers).sum()
        var = (prob * (digit_centers - score) ** 2).sum()
        loss = torch.zeros((), device=device)
        if len(fid_bank) >= 16:
            bank = torch.tensor(fid_bank, device=device)
            phi = lambda z: 0.5 * (1 + torch.erf(z / math.sqrt(2)))
            p_true = phi((mos - bank[:, 2]) / torch.sqrt(sd ** 2 + bank[:, 3] ** 2 + 1e-6))
            p_pred = phi((score - bank[:, 0]) / torch.sqrt(var + bank[:, 1] + 1e-6))
            loss = (1 - torch.sqrt(p_true * p_pred + 1e-8) - torch.sqrt((1 - p_true) * (1 - p_pred) + 1e-8)).mean()
        fid_bank.append([float(score), float(var), float(mos), float(sd)])
        del fid_bank[:-args.fidelity_bank]
        return loss
    soft_targets, digit_ids = {}, None
    fid_targets, fid_bank = {}, []
    if args.fidelity_weight > 0:
        fid_targets = json.load(open(args.fidelity_targets))
        print(json.dumps({"fidelity_weight": args.fidelity_weight, "fidelity_targets": len(fid_targets)}), flush=True)
    if args.soft_answer > 0 or args.fidelity_weight > 0:
        soft_targets = json.load(open(args.soft_answer_targets)) if args.soft_answer > 0 else {}
        digit_ids = [tokenizer(str(d), add_special_tokens=False).input_ids for d in range(1, 6)]
        if any(len(t) != 1 for t in digit_ids):
            raise ValueError(f"digits 1-5 are not single tokens: {digit_ids}")
        digit_ids = torch.tensor([t[0] for t in digit_ids], device=device)
        print(json.dumps({"digit_tokens": digit_ids.tolist()}), flush=True)
        print(json.dumps({"soft_answer": args.soft_answer, "soft_targets": len(soft_targets),
                          "train_rows_with_target": int(sum(r["id"] in soft_targets for r in rows))}), flush=True)
    scores = np.array([label_of(r) for r in rows])
    mos_mu, mos_sd = float(scores.mean()), float(scores.std() + 1e-6)
    aes_targets, aes_mu, aes_sd = {}, 0.0, 1.0
    if args.aes_targets:
        if args.pack > 1 or not args.qformer_vision:
            raise ValueError("--aes-targets here needs the vision Q-Former (--qformer-vision) and the per-row path (no --pack)")
        aes_targets = {k: float(v) for k, v in json.load(open(args.aes_targets)).items()}
        known = np.array([aes_targets[r["id"]] for r in rows if r["id"] in aes_targets])
        aes_mu, aes_sd = float(known.mean()), float(known.std() + 1e-6)
        print(json.dumps({"aes_weight": args.aes_weight, "aes_rows": len(known), "of": len(rows),
                          "aes_mu": round(aes_mu, 4), "aes_sd": round(aes_sd, 4)}), flush=True)
    musiq = None
    if args.musiq_train:  # MUSIQ itself trains: the register computes the training images' tokens online
        if not isinstance(teacher_reg, (SaliencyRegister, CompositeRegister)) or args.qformer_vision:
            raise ValueError("--musiq-train needs MUSIQ registers (--saliency-input, with or without --qformer)")
        from cotiqa.musiq_online import MusiqTokens

        musiq = MusiqTokens(args.musiq_weights, args.musiq_layer).to(device).train()
        teacher_reg._online = [musiq]
        teacher_reg.online_images = {str(r["id"]): str(Path(args.data_root) / r["image"]) for r in rows + where_rows + blur_rows}
        if ZOOM_REGISTERS:  # the zoom scale's tokens come from the crop, so they are computed online too
            teacher_reg.online_boxes = {i: b for i, b in ZOOM_BOXES.items() if i in teacher_reg.online_images}
        teacher_reg.online_max_pixels = args.max_pixels
        print(json.dumps({"musiq_train": args.musiq_weights, "layer": args.musiq_layer, "lr": args.musiq_lr,
                          "params": sum(p.numel() for p in musiq.parameters()), "online_images": len(teacher_reg.online_images)}), flush=True)
    vis_params = [p for n, p in peft_model.named_parameters() if p.requires_grad and ".visual." in n and id(p) not in full_ids]
    lm_params = [p for n, p in peft_model.named_parameters() if p.requires_grad and ".visual." not in n and id(p) not in full_ids]
    lm_params += [p for p in aux_modules.parameters() if p.requires_grad] + list(extra.parameters())
    musiq_params = list(musiq.parameters()) if musiq is not None else []
    reader_params = list(reader.parameters()) if reader is not None else []
    trainable = lm_params + vis_params + musiq_params + reader_params  # the DDP broadcast, gradient sum and clipping cover all four
    groups = [{"params": lm_params, "lr": args.lr}]
    if musiq_params:
        groups.append({"params": musiq_params, "lr": args.musiq_lr})
    if reader_params:
        groups.append({"params": reader_params, "lr": args.lr, "weight_decay": 0.0})
    if vis_params:
        groups.append({"params": vis_params, "lr": args.vision_lr})
    optimizer = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
    full = ShardedFullFT(full_named, args.full_lr, 0.0, rank, world) if full_named else None
    if world > 1:
        import torch.distributed as dist

        for param in trainable:  # identical starting point on every rank
            dist.broadcast(param.data, 0)
    steps_total = math.ceil(len(rows) / args.accum) * args.epochs
    warmup = max(1, int(args.warmup_ratio * steps_total))

    def lr_scale(step):
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (steps_total - step) / max(1, steps_total - warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    full_scheduler = torch.optim.lr_scheduler.LambdaLR(full.opt, lr_scale) if full is not None else None
    log = (out_dir / "train_log.jsonl").open("a")
    from transformers import AutoProcessor

    local = threading.local()

    def prepare(index):
        """CPU side of one training example: decode the image, build every scale view and the processed prompt."""
        if not hasattr(local, "processor"):
            local.processor = processor if args.loader_threads <= 0 else AutoProcessor.from_pretrained(
                args.model, min_pixels=3136, max_pixels=args.max_pixels)
        row = rows[index]
        image = Image.open(Path(args.data_root) / row["image"]).convert("RGB")
        if args.replace_visual:  # text-only prompt; the image goes to the register (vision tower or token cache)
            return index, build_text_prompt(local.processor, REASONING_PROMPT), image
        return index, build_prompt(local.processor, image, REASONING_PROMPT, scales, crop_box=zoom_box(row["id"], image)), image

    def run_pack(buffer):
        """Forward/backward of several of this rank's examples in one packed FA3 pass; returns per-example terms."""
        items = [(rows[index], inputs) for index, inputs, _ in buffer]
        states = prefix_states(base, [inputs for _, inputs in items], device)
        packed_examples, extras = [], []
        for (row, inputs), (embeds, positions) in zip(items, states):
            response = tokenizer(row["response"] + EOS_TOKEN, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
            reg_now = reg_for(row["id"]) if args.arm == "register" else None
            reg_mask = scale_mask(reg_now, embeds, inputs, base, device, getattr(teacher_reg, "assign", None)) if args.arm == "register" else None
            zero = torch.zeros((), device=device)
            # the register module keeps the maps / hidden states of its last call: read them before the next example
            where = where_term(row["id"]) if where_targets and row["id"] in where_targets else zero
            score = zero
            if args.score_weight > 0:
                pred_mos = teacher_reg.score_pred()
                score = F.mse_loss(pred_mos, torch.full_like(pred_mos, (label_of(row) - mos_mu) / mos_sd))
            cons = teacher_reg.consistency_loss(args.consistency_margin, args.consistency_mode) if args.lambda_consistency > 0 else zero
            packed_examples.append((embeds, positions, response, reg_now if args.reg_visible else None, reg_mask))
            extras.append((where, score, cons))
        ces = packed_response_loss(base, packed_examples)
        total = sum(ce + args.lambda_where * where + args.score_weight * score + args.lambda_consistency * cons
                    for ce, (where, score, cons) in zip(ces, extras))
        (total / args.accum).backward()
        return ces, extras

    if args.pack > 1 and args.arm == "register" and targets:
        raise ValueError("--pack does not support feature-alignment targets (--features)")
    if rank_on:
        mos_all = torch.tensor([label_of(r) for r in rows], dtype=torch.float32)
        grade_edges = torch.quantile(mos_all, torch.linspace(0, 1, args.grade_bins + 1))
        grade_edges[0], grade_edges[-1] = -1e3, 1e3  # open-ended outer bins
        grade_centres = torch.stack([mos_all[(mos_all >= lo) & (mos_all <= hi)].median()
                                     for lo, hi in zip(grade_edges[:-1], grade_edges[1:])]).to(device)
        grade_edges = grade_edges.to(device)
        if getattr(teacher_reg, "grade_head", None) is not None:  # --grade-register: its words are the bin centres as scores
            grade_words = teacher_reg.set_grade_words(tokenizer, base.model.get_input_embeddings(), grade_centres)
            print(json.dumps({"grade_register": True, "grade_register_dropout": args.grade_register_dropout,
                              "grade_words": grade_words}), flush=True)
        mos_se = {}
        if args.rank_label_sd:  # each photo's MOS standard error from its rating histogram
            import csv
            with open(args.rank_label_sd, newline="") as f:
                for r in csv.DictReader(f):
                    c = [float(r[f"c{k}"]) for k in range(1, 6)]
                    n = sum(c)
                    m = sum((k + 1) * v for k, v in enumerate(c)) / n
                    sd = math.sqrt(sum(v * (k + 1 - m) ** 2 for k, v in enumerate(c)) / n)
                    mos_se[r["image_name"]] = sd / math.sqrt(n)
        print(json.dumps({"rank_weight": args.rank_weight, "listnet_weight": args.listnet_weight, "grade_weight": args.grade_weight,
                          "grade_bins": args.grade_bins, "grade_centres": [round(float(c), 3) for c in grade_centres],
                          "rank_scenes": args.rank_scenes, "rank_kinds": args.rank_kinds, "damage_set": args.damage_set,
                          "damage_kinds": dcfg.kinds, "rank_levels": list(dcfg.levels),
                          "rows_with_se": int(sum(os.path.basename(r["id"]) in mos_se for r in rows))}), flush=True)

        def grade_now():
            """Grade logits and expected MOS of the image last fed to the register."""
            g = teacher_reg.last_out[:, 0].mean(0)
            grade_now.g = g  # the vector the grade head read, for --contrast-weight
            logits = aux_modules["grade"](g.float())
            return logits, (torch.softmax(logits, -1) * grade_centres).sum()

        def feed_image(image, crop_box=None):
            with torch.no_grad():
                teacher_reg.set_tokens(*vision_tokens(base, processor, image, scales, device, capture=capture, crop_box=crop_box))

    profile = {"examples": 0, "wait_s": 0.0, "example_s": 0.0, "step_s": 0.0, "steps": 0}
    rng = random.Random(args.seed)
    step = 0
    start = time.time()
    for epoch in range(args.epochs):
        order = list(range(len(rows)))
        random.Random(args.seed + epoch).shuffle(order)
        peft_model.train()
        if reader is not None:
            reader.train()
        running = {"ce": 0.0, "aux": 0.0, "cos": 0.0, "ans": 0.0, "score": 0.0, "cons": 0.0, "digit": 0.0, "n": 0}
        running_where = {"kl": 0.0, "ent": 0.0, "n": 0}
        running_blur = {"mse": 0.0, "n": 0}
        running_attr = {"bce": 0.0, "ce": 0.0, "n": 0, "map": 0.0, "map_n": 0}
        running_typed = {"train": 0.0, "where_rows": 0.0, "where_kl": 0.0}  # this rank only (not summed across ranks)
        running_soft = 0.0  # this rank only
        running_fid = 0.0  # this rank only
        running_aes = 0.0  # this rank only
        where_order = list(range(len(where_rows)))
        random.Random(args.seed + 1000 + epoch).shuffle(where_order)
        where_cursor = 0
        blur_order = list(range(len(blur_rows)))
        random.Random(args.seed + 2000 + epoch).shuffle(blur_order)
        blur_cursor = 0
        rank_order = list(range(len(rows)))
        random.Random(args.seed + 3000 + epoch).shuffle(rank_order)
        rank_cursor = 0
        running_rank = {"mle": 0.0, "net": 0.0, "grade": 0.0, "n": 0, "agree": 0.0, "pairs": 0, "con": 0.0, "con_n": 0, "by_kind": {}}
        mine = [p for p in range(len(order)) if (p % args.accum) % world == rank]
        examples = prefetched([order[p] for p in mine], prepare, args.loader_threads)
        pack_buffer = []
        for position in range(len(order)):
            mine_now = (position % args.accum) % world == rank
            if mine_now and args.pack > 1:
                t_wait = time.perf_counter()
                pack_buffer.append(next(examples))
                if args.profile_steps:
                    profile["wait_s"] += time.perf_counter() - t_wait
                step_start = position - position % args.accum
                last_mine = max(q for q in range(step_start, min(step_start + args.accum, len(order)))
                                if (q % args.accum) % world == rank)
                if len(pack_buffer) == args.pack or position == last_mine:
                    t_example = time.perf_counter()
                    ces, extras = run_pack(pack_buffer)
                    for ce, (where, score, cons) in zip(ces, extras):
                        running["ce"] += ce.detach()
                        running["score"] += score.detach()
                        running["cons"] += cons.detach()
                        running["n"] += 1
                    if args.profile_steps:
                        torch.cuda.synchronize()
                        profile["examples"] += len(pack_buffer)
                        profile["example_s"] += time.perf_counter() - t_example
                    pack_buffer = []
            elif mine_now:
                t_wait = time.perf_counter()
                index, inputs, image = next(examples)
                row = rows[index]
                t_example = time.perf_counter()
                if args.replace_visual:  # set 2/3: no visual tokens in the prompt; the Q-Former tokens are the image input
                    with torch.no_grad():
                        embeds, positions = prefix_state_text(base, inputs, device)
                        if vision:  # set 2: Qwen's vision tower; set 3 (MUSIQ) looks its cached tokens up by image id
                            teacher_reg.set_tokens(*vision_tokens(base, processor, image, scales, device, capture=capture))
                    image_embeds = None
                else:
                    with torch.set_grad_enabled(bool(args.vision_lora)):  # set 7: the vision LoRA trains through the LM loss
                        embeds, positions, image_embeds = prefix_state(base, inputs, device, train_vision=args.vision_lora)
                    if vision:  # the register reads the prompt's own visual tokens
                        teacher_reg.set_tokens(*view_features(image_embeds, inputs, capture))
                    if reader is not None:  # the LM reads the same block tokens itself, from inside its layers
                        attach_reader(embeds, positions, reader.make_context(image_embeds, inputs))
                response = tokenizer(row["response"] + EOS_TOKEN, add_special_tokens=False,
                                     return_tensors="pt").input_ids.to(device)
                steps = args.latent_steps if args.arm == "latent" else 0
                reg_now = reg_for(row["id"]) if args.arm == "register" else None
                visible = reg_now if (args.arm == "register" and args.reg_visible) else None
                reg_mask = (scale_mask(reg_now, embeds, inputs, base, device, getattr(teacher_reg, "assign", None))
                            if args.arm == "register" and not args.replace_visual else None)
                answer_pos, digit_skip = None, None
                if args.score_digit_weight > 0:
                    answer_pos = answer_position(response[0].tolist(), answer_ids)
                    if answer_pos is None:
                        raise ValueError(f"{row['id']}: no <answer> in the response")
                    digit_skip = [answer_pos + 1, answer_pos + 3, answer_pos + 4]
                ce, latents, state, resp_hidden = response_loss(base, embeds, positions, response, steps,
                                                                register=visible, aux_layer=args.aux_layer,
                                                                reg_mask=reg_mask, skip=digit_skip)
                digit = (score_digit_term(response[0], resp_hidden[0], answer_pos) if answer_pos is not None
                         else torch.zeros((), device=device))
                aux = torch.zeros((), device=device)
                aux_cos = aux
                ans = torch.zeros((), device=device)
                where = torch.zeros((), device=device)
                if where_targets and row["id"] in where_targets:  # a MOS image that also carries a where target
                    where = where_term(row["id"])
                typed = torch.zeros((), device=device)
                if typed_mod is not None and row["id"] in typed_labels:
                    typed, _ = typed_terms(row["id"])
                score = torch.zeros((), device=device)
                if args.score_weight > 0:  # direct score loss: each scale's register pathway predicts the MOS, no LM in the path
                    pred_mos = teacher_reg.score_pred()
                    score = F.mse_loss(pred_mos, torch.full_like(pred_mos, (label_of(row) - mos_mu) / mos_sd))
                aes = torch.zeros((), device=device)
                if aes_targets and row["id"] in aes_targets:  # aesthetic head on the general queries (--aes-targets)
                    pred_aes = teacher_reg.aes_pred()
                    aes = F.mse_loss(pred_aes, torch.full_like(pred_aes, (aes_targets[row["id"]] - aes_mu) / aes_sd))
                attr = torch.zeros((), device=device)
                if attr_on and row["id"] in attr_labels:  # attribute heads on the training image, labels from its rationale
                    a_bce, a_ce, _ = attr_terms(row["id"], False)
                    attr = a_bce + 0.5 * a_ce
                    running_attr["bce"] += float(a_bce)
                    running_attr["ce"] += float(a_ce)
                    running_attr["n"] += 1
                cons = torch.zeros((), device=device)
                if args.lambda_consistency > 0:
                    cons = teacher_reg.consistency_loss(args.consistency_margin, args.consistency_mode)
                soft = torch.zeros((), device=device)
                fid = torch.zeros((), device=device)
                if digit_ids is not None and (row["id"] in soft_targets or row["id"] in fid_targets):
                    pos = answer_position(response[0].tolist(), answer_ids)
                    if pos is not None:  # resp_hidden[:, pos] predicts the first answer digit
                        logq = F.log_softmax(base.lm_head(resp_hidden[:, pos]).float()[0, digit_ids], dim=-1)
                        if args.soft_answer > 0 and row["id"] in soft_targets:
                            target = torch.tensor(soft_targets[row["id"]], device=device)
                            soft = (target * (torch.log(target + 1e-8) - logq)).sum()
                        if args.fidelity_weight > 0 and row["id"] in fid_targets:
                            fid = fidelity_term(logq, *fid_targets[row["id"]])
                if args.answer_aux == "mos":
                    pos = answer_position(response[0].tolist(), answer_ids)
                    if pos is not None:
                        pred_mos = head["ans"](resp_hidden[:, pos].float()).squeeze(-1)
                        target_mos = torch.tensor([(label_of(row) - mos_mu) / mos_sd], device=device)
                        ans = F.mse_loss(pred_mos, target_mos)
                if args.arm == "register" and targets:
                    if state is None:  # SPARE masking: separate prefix-only pass, response never sees it
                        state = register_state(base, embeds, positions, reg_now, layer=args.aux_layer,
                                               mask=reg_mask)
                    per_scale, per_scale_cos = [], []
                    for k, target_map in enumerate(targets):
                        proj = head["proj"][k] if isinstance(head["proj"], torch.nn.ModuleList) else head["proj"]
                        pred = F.normalize(proj(state[k:k + 1]), dim=-1)
                        target = F.normalize(target_map[row["id"]].float().view(1, -1), dim=-1)
                        cos_term = 1.0 - (pred * target).sum(-1).mean()
                        per_scale_cos.append(cos_term.detach())
                        if args.target_mode == "infonce" and len(queues[k]) >= 16:
                            negatives = torch.stack(queues[k])  # (Q, D) targets of other images
                            logits = torch.cat([(pred * target).sum(-1, keepdim=True), pred @ negatives.T], dim=1)
                            per_scale.append(F.cross_entropy(logits / args.tau,
                                                             torch.zeros(1, dtype=torch.long, device=device)))
                        else:
                            per_scale.append(cos_term)
                        queues[k].append(target.detach()[0])
                        if len(queues[k]) > args.queue_size:
                            queues[k].pop(0)
                    aux = torch.stack(per_scale).mean()
                    aux_cos = torch.stack(per_scale_cos).mean()
                elif args.arm == "latent":
                    roi = sample_roi(inputs["image_grid_thw"][0].tolist(), rng)
                    pred = head["g"](latents[0].float())
                    want = torch.stack([image_embeds[roi[t % len(roi)]] for t in range(steps)]).float()
                    aux = F.mse_loss(pred, want)
                total = (ce + lam * aux + args.lambda_answer * ans + args.lambda_consistency * cons + args.soft_answer * soft
                         + args.fidelity_weight * fid)
                if args.lambda_where > 0:
                    total = total + args.lambda_where * where
                if args.score_weight > 0:
                    total = total + args.score_weight * score
                if aes_targets:
                    total = total + args.aes_weight * aes
                if attr_on:
                    total = total + args.attr_weight * attr
                if typed_mod is not None:
                    total = total + args.typed_weight * typed
                if args.score_digit_weight > 0:
                    total = total + args.score_digit_weight * digit
                loss = total / args.accum
                loss.backward()
                # running sums stay on the GPU: a float() per term would stall the CPU on every example
                running["ce"] += ce.detach()
                running["aux"] += aux.detach()
                running["cos"] += aux_cos.detach()
                running["ans"] += ans.detach()
                running["score"] += score.detach()
                running["cons"] += cons.detach()
                running["digit"] += digit.detach()
                running_soft += soft.detach()
                running_fid += fid.detach()
                running_aes += aes.detach()
                if typed_mod is not None:
                    running_typed["train"] += typed.detach()
                running["n"] += 1
                if args.profile_steps:
                    torch.cuda.synchronize()
                    profile["examples"] += 1
                    profile["wait_s"] += t_example - t_wait
                    profile["example_s"] += time.perf_counter() - t_example
            if (position + 1) % args.accum == 0 or position == len(order) - 1:
                t_step = time.perf_counter()
                full_chunk = where_order[where_cursor:where_cursor + where_batch]
                where_cursor += where_batch
                chunk = full_chunk[rank::world]
                if chunk:  # synthetic-only mini-batch: no prompt, no response loss; where KL and/or attribute heads
                    terms = []
                    saved_dropout, teacher_reg.dropout = teacher_reg.dropout, 0.0  # supervise the full map, as used at test time
                    for j in chunk:
                        r = where_rows[j]
                        if vision:
                            feed(r)
                        teacher_reg(r["id"])
                        t = torch.zeros((), device=device)
                        if args.lambda_where > 0:
                            kl = where_term(r["id"])
                            t = t + args.lambda_where * kl
                            w = teacher_reg.last_maps[where_k].detach()
                            keep = w > 0
                            running_where["ent"] += (-(w[keep] * torch.log(w[keep])).sum()).detach()
                            running_where["kl"] += kl.detach()
                            running_where["n"] += 1
                        if attr_on:
                            a_bce, a_ce, a_map = attr_terms(r["id"], r["id"] in attr_map_ok)
                            t = t + args.attr_weight * (a_bce + 0.5 * a_ce)
                            running_attr["bce"] += float(a_bce)
                            running_attr["ce"] += float(a_ce)
                            running_attr["n"] += 1
                            if a_map is not None:
                                t = t + args.attr_map_weight * a_map
                                running_attr["map"] += float(a_map)
                                running_attr["map_n"] += 1
                        if typed_mod is not None and r["id"] in typed_labels:
                            tl, twl = typed_terms(r["id"])
                            t = t + args.typed_weight * tl
                            running_typed["where_rows"] += tl.detach()
                            if twl is not None:
                                t = t + args.typed_where * twl
                                running_typed["where_kl"] += twl.detach()
                        terms.append(t)
                    teacher_reg.dropout = saved_dropout
                    (torch.stack(terms).sum() / len(full_chunk)).backward()  # this rank's share of the chunk mean
                full_blur = blur_order[blur_cursor:blur_cursor + blur_batch]
                blur_cursor += blur_batch
                blur_chunk = full_blur[rank::world]
                if blur_chunk:  # step 3, blur-only mini-batch: no prompt, no LM; the loss reaches the blur queries only
                    errs, extra_terms = [], []
                    for j in blur_chunk:
                        if vision:
                            feed(blur_rows[j])
                        teacher_reg(blur_rows[j]["id"])
                        pred = teacher_reg.blur_pred()
                        present = getattr(teacher_reg, "last_present", None)  # --zoom-registers: blur images have no crop
                        if present is not None and not bool(present.all()):
                            pred = pred[present]
                        errs.append(F.mse_loss(pred, torch.full_like(pred, blur_rows[j]["blur"] / 5.0)))
                        if attr_on and blur_rows[j]["id"] in attr_labels and blur_rows[j]["id"] not in where_ids:
                            a_bce, a_ce, _ = attr_terms(blur_rows[j]["id"], False)  # generator labels, no map
                            extra_terms.append(args.attr_weight * (a_bce + 0.5 * a_ce))
                            running_attr["bce"] += float(a_bce)
                            running_attr["ce"] += float(a_ce)
                            running_attr["n"] += 1
                    blur_mse = torch.stack(errs).mean()
                    side = args.blur_weight * blur_mse * (len(blur_chunk) / len(full_blur))  # this rank's share of the chunk mean
                    if extra_terms:  # mean over the whole chunk's labelled blur-only rows (every rank knows the membership)
                        n_extra = sum(1 for j in full_blur
                                      if blur_rows[j]["id"] in attr_labels and blur_rows[j]["id"] not in where_ids)
                        side = side + torch.stack(extra_terms).sum() / max(1, n_extra)
                    side.backward()
                    running_blur["mse"] += float(blur_mse) * len(blur_chunk)
                    running_blur["n"] += len(blur_chunk)
                # wraps around: a step uses rank_scenes photos, more than its share of the epoch
                full_rank = ([rank_order[(rank_cursor + i) % len(rank_order)] for i in range(args.rank_scenes)]
                             if rank_on else [])
                rank_cursor += len(full_rank)
                rank_chunk = full_rank[rank::world]
                if rank_chunk:  # same-scene chains (ListMLE), real photos in a list (ListNet), grade bins; no LM
                    saved_dropout, teacher_reg.dropout = teacher_reg.dropout, 0.0
                    mle_terms, grade_terms, orig_scores, orig_mos = [], [], [], []
                    con_vecs, con_labels = [], []  # --contrast-weight: Q-Former vectors and damage classes
                    for j in rank_chunk:
                        r = rows[j]
                        srng = random.Random(args.seed * 1000003 + step * 7919 + j)
                        image = Image.open(Path(args.data_root) / r["image"]).convert("RGB")
                        crop = side_crop(r["id"], image)  # the copies keep the original's crop window
                        feed_image(image, crop)
                        teacher_reg(r["id"])
                        logits, s_orig = grade_now()
                        mos = label_of(r)
                        se = max(args.rank_min_se, mos_se.get(os.path.basename(r["id"]), args.rank_min_se))
                        target = soft_bins(torch.tensor(mos, device=device), torch.tensor(se, device=device), grade_edges)
                        grade_terms.append(-(target * torch.log_softmax(logits, -1)).sum())
                        orig_scores.append(s_orig)
                        orig_mos.append(mos)
                        if args.contrast_weight > 0:
                            con_vecs.append(grade_now.g)
                            con_labels.append(-1)
                        for kind in srng.sample(dcfg.kinds, args.rank_kinds):
                            chain = [s_orig]
                            for level in dcfg.levels:
                                feed_image(dcfg.fn(image, kind, level, srng), crop)
                                teacher_reg(r["id"])
                                chain.append(grade_now()[1])
                                if args.contrast_weight > 0:
                                    con_vecs.append(grade_now.g)
                                    con_labels.append(dcfg.kinds.index(kind) * len(dcfg.levels) + dcfg.levels.index(level))
                            chain = torch.stack(chain)
                            mle_terms.append(list_mle(chain / args.rank_tau))
                            agree = float((chain[:-1] > chain[1:]).float().sum())
                            running_rank["agree"] += agree
                            running_rank["pairs"] += len(chain) - 1
                            by_kind = running_rank["by_kind"].setdefault(kind, [0.0, 0])  # chain order per kind, for the log
                            by_kind[0] += agree
                            by_kind[1] += len(chain) - 1
                    teacher_reg.dropout = saved_dropout
                    share = len(rank_chunk) / len(full_rank)  # this rank's share of the step's mean
                    mle = torch.stack(mle_terms).mean()
                    gce = torch.stack(grade_terms).mean()
                    side = (args.rank_weight * mle + args.grade_weight * gce) * share
                    if args.listnet_weight > 0 and len(orig_scores) > 1:  # this rank's real photos as one list
                        target = torch.softmax(torch.tensor(orig_mos, device=device) / args.listnet_tau, 0)
                        net = -(target * torch.log_softmax(torch.stack(orig_scores) / args.rank_tau, 0)).sum()
                        side = side + args.listnet_weight * net / world
                        running_rank["net"] += float(net)
                    if args.contrast_weight > 0:
                        z = torch.nn.functional.normalize(aux_modules["contrast"](torch.stack(con_vecs).float()), dim=-1)
                        labels = torch.tensor(con_labels, device=device)
                        z_all, offset = gather_rows(z, 0.0, world)
                        labels_all, _ = gather_rows(labels, -2, world)
                        con, n_anchor = sup_contrast(z_all, labels_all, z.shape[0], offset, args.contrast_tau)
                        if con is not None:
                            side = side + args.contrast_weight * con * share
                            running_rank["con"] += float(con) * n_anchor
                            running_rank["con_n"] += n_anchor
                        else:  # keep the projection in the graph so every rank reduces the same parameters
                            side = side + 0.0 * z.sum()
                    side.backward()
                    running_rank["mle"] += float(mle) * len(rank_chunk)
                    running_rank["grade"] += float(gce) * len(rank_chunk)
                    running_rank["n"] += len(rank_chunk)
                if world > 1:
                    for param in trainable:  # a rank whose examples never reached a parameter still joins the sum
                        if param.grad is None:
                            param.grad = torch.zeros_like(param)
                    sum_across_ranks([param.grad for param in trainable])
                if full is None:
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                else:  # one clip over the heads, the LoRA and the sharded base weights together
                    sq = full.reduce_grads()
                    if world > 1:
                        torch.distributed.all_reduce(sq)
                    sq = sq + sum(param.grad.float().pow(2).sum() for param in trainable if param.grad is not None)
                    clip = min(1.0, 1.0 / (float(sq.sqrt()) + 1e-6))
                    for param in trainable:
                        if param.grad is not None:
                            param.grad.mul_(clip)
                    full.step(clip)
                    full_scheduler.step()
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if args.profile_steps:
                    torch.cuda.synchronize()
                    profile["step_s"] += time.perf_counter() - t_step
                    profile["steps"] += 1
                    if profile["steps"] == args.profile_steps:
                        if rank == 0:
                            write_profile(out_dir, profile, args)
                            torch.save([param.detach().float().cpu() for param in trainable], out_dir / "params_after.pt")
                        return
                if step % args.log_every == 0:
                    if world > 1:
                        keys = ["ce", "aux", "cos", "ans", "score", "cons", "digit", "n"]
                        totals = torch.stack([torch.as_tensor(running[k], dtype=torch.float32, device=device) for k in keys]
                                             + [torch.as_tensor(running_where[k], dtype=torch.float32, device=device)
                                                for k in ("kl", "ent", "n")])
                        sum_across_ranks([totals])
                        running.update(dict(zip(keys, totals[:len(keys)])))
                        running_where.update(dict(zip(("kl", "ent", "n"), totals[len(keys):])))
                        running["n"], running_where["n"] = int(running["n"]), int(running_where["n"])
                    record = {"epoch": epoch, "step": step, "ce": float(running["ce"] / running["n"]),
                              "aux": float(running["aux"] / running["n"]), "cos": float(running["cos"] / running["n"]),
                              "ans": float(running["ans"] / running["n"]), "lr": scheduler.get_last_lr()[0],
                              "minutes": round((time.time() - start) / 60, 1)}
                    if reader is not None:
                        record["gates"] = [round(g, 4) for g in reader.gate_values()]
                    if args.lambda_where > 0:
                        nw = max(1, running_where["n"])
                        record.update({"where_kl": float(running_where["kl"] / nw), "where_ent": float(running_where["ent"] / nw),
                                       "where_n": running_where["n"]})
                    if args.score_weight > 0:
                        record["score_mse"] = float(running["score"] / running["n"])
                    if args.score_digit_weight > 0:
                        record["digit_ce"] = float(running["digit"] / running["n"])
                    if aes_targets:  # rank 0's own share
                        record["aes_mse"] = float(running_aes) * world / max(1, running["n"])
                    if args.qformer_blur:  # blur and attribute sums are this rank's own share when world > 1
                        record.update({"blur_mse": running_blur["mse"] / max(1, running_blur["n"]),
                                       "blur_n": running_blur["n"]})
                    if rank_on:  # this rank's own share
                        nr = max(1, running_rank["n"])
                        record.update({"rank_mle": running_rank["mle"] / nr, "grade_ce": running_rank["grade"] / nr,
                                       "listnet": running_rank["net"], "chain_order_ok": running_rank["agree"] / max(1, running_rank["pairs"]),
                                       "rank_n": running_rank["n"],
                                       "chain_ok_by_kind": {k: round(v[0] / max(1, v[1]), 3) for k, v in sorted(running_rank["by_kind"].items())}})
                        if args.contrast_weight > 0:
                            record.update({"contrast": running_rank["con"] / max(1, running_rank["con_n"]), "contrast_n": running_rank["con_n"]})
                        running_rank = {"mle": 0.0, "net": 0.0, "grade": 0.0, "n": 0, "agree": 0.0, "pairs": 0, "con": 0.0, "con_n": 0, "by_kind": {}}
                    if attr_on:
                        record.update({"attr_bce": running_attr["bce"] / max(1, running_attr["n"]),
                                       "attr_sev_ce": running_attr["ce"] / max(1, running_attr["n"]),
                                       "attr_n": running_attr["n"],
                                       "attr_map_kl": running_attr["map"] / max(1, running_attr["map_n"]),
                                       "attr_map_n": running_attr["map_n"]})
                    if args.lambda_consistency > 0:
                        record["consistency"] = float(running["cons"] / running["n"])
                    if args.soft_answer > 0:  # rank 0's own share
                        record["soft_kl"] = float(running_soft) * world / max(1, running["n"])
                    if args.fidelity_weight > 0:  # rank 0's own share
                        record["fidelity"] = float(running_fid) * world / max(1, running["n"])
                    if typed_mod is not None:  # rank 0's own share (not summed across ranks)
                        record["typed_train_rows"] = float(running_typed["train"]) * world / max(1, running["n"])
                        record["typed_where_rows"] = float(running_typed["where_rows"]) * world / max(1, running_where["n"])
                        record["typed_where_kl"] = float(running_typed["where_kl"]) * world / max(1, running_where["n"])
                    if rank == 0:
                        log.write(json.dumps(record) + "\n")
                        log.flush()
                        print(json.dumps(record), flush=True)
                    running = {"ce": 0.0, "aux": 0.0, "cos": 0.0, "ans": 0.0, "score": 0.0, "cons": 0.0, "digit": 0.0, "n": 0}
                    running_where = {"kl": 0.0, "ent": 0.0, "n": 0}
                    running_blur = {"mse": 0.0, "n": 0}
                    running_attr = {"bce": 0.0, "ce": 0.0, "n": 0, "map": 0.0, "map_n": 0}
                    running_typed = {"train": 0.0, "where_rows": 0.0, "where_kl": 0.0}
                    running_soft = 0.0
                    running_fid = 0.0
                    running_aes = 0.0
        # every rank saves to its own pod's disk (the weights are identical after the summed steps), so each can
        # decode its shard without fetching the adapter from rank 0
        epoch_dir = out_dir / f"epoch{epoch}"
        peft_model.save_pretrained(epoch_dir / "adapter")
        if full is not None:  # loaded over the stock Qwen weights before the adapter (cotiqa.attention.load_full_base)
            from safetensors.torch import save_file

            save_file(full_base_state(base), str(epoch_dir / "base.safetensors"))
        if musiq is not None:  # the fine-tuned MUSIQ trunk (blocks up to --musiq-layer); recache_musiq.py rebuilds the token caches
            torch.save(musiq.net.state_dict(), epoch_dir / "musiq.pt")
        torch.save({"aux": aux_modules.state_dict(), "extra": extra.state_dict(),
                    "xattn": reader.to_heads() if reader is not None else None,
                    "target_norm": norm_stats, "aux_floor": aux_floor,
                    "flags": {"target_norm": args.target_norm, "head": args.head,
                              "reg_visible": args.reg_visible, "reg_init": args.reg_init,
                              "aux_layer": args.aux_layer, "target_control": args.target_control,
                              "answer_aux": args.answer_aux, "lambda_answer": args.lambda_answer,
                              "mos_mu": mos_mu, "mos_sd": mos_sd, "scales": scales,
                              "max_pixels": args.max_pixels, "model": args.model, "target_mode": args.target_mode,
                              "scale_contrast": args.scale_contrast, "teacher_input": args.teacher_input,
                              "teacher_eval_input": args.teacher_eval_input,
                              "teacher_control": args.teacher_control, "saliency_input": args.saliency_input,
                              "saliency_eval_input": args.saliency_eval_input, "saliency_cls": args.saliency_cls,
                              "saliency_scale_map": args.saliency_scale_map, "saliency_per_scale": args.saliency_per_scale,
                              "saliency_tau": args.saliency_tau, "score_weight": args.score_weight,
                              "saliency_select": args.saliency_select, "saliency_grid": args.saliency_grid,
                              "saliency_fuse_rest": args.saliency_fuse_rest, "soft_answer": args.soft_answer,
                              "fidelity_weight": args.fidelity_weight, "aes_targets": args.aes_targets, "aes_weight": args.aes_weight,
                              "lambda_consistency": args.lambda_consistency,
                              "consistency_mode": args.consistency_mode,
                              "saliency_scorer_width": args.saliency_scorer_width,
                              "saliency_scorer_depth": args.saliency_scorer_depth, "zoom_boxes": args.zoom_boxes, "zoom_crops": args.zoom_crops, "zoom_subject": args.zoom_subject, "zoom_atypical": args.zoom_atypical,
                              "zoom_registers": bool(args.zoom_registers), "musiq_train": bool(args.musiq_train),
                              "qformer_vision_select": args.qformer_vision_select,
                              "musiq_weights": args.musiq_weights, "musiq_layer": args.musiq_layer, "musiq_lr": args.musiq_lr,
                              "qformer": args.qformer, "qformer_layers": args.qformer_layers, "qformer_heads": args.qformer_heads,
                              "plus_saliency_scale": args.plus_saliency_scale, "plus_saliency_score": args.plus_saliency_score,
                          "qformer_plus_select": args.qformer_plus_select,
                              "qformer_vision": args.qformer_vision, "qformer_width": args.qformer_width,
                              "qformer_vision_input": args.qformer_vision_input,
                              "qformer_vision_block": args.qformer_vision_block,
                              "qformer_vision_patches": bool(args.qformer_vision_patches),
                              "score_digit_weight": args.score_digit_weight,
                              "legible_registers": args.legible_registers, "attr_loc": args.attr_loc,
                              "grade_register": args.grade_register, "grade_register_dropout": args.grade_register_dropout, "grade_bins": args.grade_bins,
                              "vision_lora": args.vision_lora, "vision_lora_rank": args.vision_lora_rank, "vision_lr": args.vision_lr,
                              "full_ft": bool(args.full_ft), "full_lr": args.full_lr,
                              "xattn_layers": args.xattn_layers, "xattn_block": (reader.block if reader is not None else None),
                              "xattn_view_dropout": args.xattn_view_dropout, "xattn_ffn": args.xattn_ffn,
                              "qformer_score_weight": args.qformer_score_weight, "qformer_blur": args.qformer_blur,
                              "blur_manifest": args.blur_manifest, "blur_tokens": args.blur_tokens,
                              "blur_weight": args.blur_weight, "blur_batch": blur_batch,
                              "attr_queries": args.attr_queries, "attr_weight": args.attr_weight,
                              "attr_map_weight": args.attr_map_weight, "free_queries": args.free_queries,
                              "token_per_query": args.token_per_query, "replace_visual": args.replace_visual,
                              "where_manifest_attr": args.where_manifest if attr_on else None,
                              "typed_queries": args.typed_queries, "typed_scale": args.typed_scale,
                              "typed_layers": args.typed_layers, "typed_heads": args.typed_heads,
                              "typed_score": args.typed_score, "typed_fuse": args.typed_fuse, "typed_fuse_stable": args.typed_fuse_stable,
                              "typed_name_init": args.typed_name_init, "typed_evidence": args.typed_evidence,
                              "typed_families": TYPED_FAMILIES if args.typed_queries else None,
                              **({"lambda_where": args.lambda_where, "where_scale": args.where_scale,
                                  "where_maps": args.where_maps, "where_manifest": args.where_manifest,
                                  "where_tokens": args.where_tokens, "where_batch": where_batch}
                                 if args.lambda_where > 0 else {})}},
                   epoch_dir / "heads.pt")

    if world > 1:
        import torch.distributed as dist

        dist.destroy_process_group()
        if rank != 0:
            return
    peft_model.eval()
    aux_modules.eval()
    if reader is not None:
        reader.eval()
    for spec in args.eval:
        manifest, mode = spec.rsplit(":", 1)
        name = Path(manifest).stem
        out_path = out_dir / f"{name}.{mode}.jsonl"
        steps = args.latent_steps if args.arm == "latent" else 0
        kept = None
        if args.arm == "register" and args.reg_visible:
            if teacher_reg is not None and vision:
                def kept(image_id, image_embeds, inputs, image=None):  # the register reads the eval image's visual tokens
                    if args.replace_visual:
                        teacher_reg.set_tokens(*vision_tokens(base, processor, image, scales, device, capture=capture))
                    else:
                        teacher_reg.set_tokens(*view_features(image_embeds, inputs, capture))
                    return teacher_reg(image_id).detach()
            elif teacher_reg is not None:
                eval_specs = args.saliency_eval_input if args.saliency_input else args.teacher_eval_input
                if not teacher_reg.load_eval(name, eval_specs, args.teacher_control, args.seed):
                    print(json.dumps({"skip_eval": spec, "reason": "no --teacher-eval-input for this manifest"}), flush=True)
                    continue
                kept = lambda image_id, image_embeds=None, inputs=None, image=None: teacher_reg(image_id).detach()  # noqa: E731
            else:
                kept = extra["register"].detach()
        with torch.inference_mode():
            decode_manifest(base, processor, manifest, mode, steps, out_path, args.data_root,
                            args.eval_limit, register=kept, scales=scales,
                            reg_assign=getattr(teacher_reg, "assign", None), text_only=bool(args.replace_visual))
    log.close()
    print(json.dumps({"arm": args.arm, "lambda_aux": lam, "steps": step, "aux_floor": aux_floor,
                      "minutes": round((time.time() - start) / 60, 1),
                      **({"lambda_where": args.lambda_where, "where_only_rows": len(where_rows)} if args.lambda_where > 0 else {})}))


if __name__ == "__main__":
    main()
