"""Attention backend for Qwen2.5-VL: SDPA or FlashAttention-3 (Hopper-class GPUs).

`load_qwen(path, attn)` loads the model and, for `flash_attention_3`, makes two adjustments that
transformers 4.57.1 does not:

1. The vision tower calls FA3's variable-length kernel once per layer over all attention windows.
   Transformers only takes that path for `flash_attention_2`; for any other backend it loops over
   the windows one call at a time, which at full resolution means hundreds of small calls per layer.
2. A language-model call with a custom 4-D boolean mask (the scale-scoped registers of
   `vlm.register_mask`) runs with SDPA. FlashAttention cannot take an arbitrary mask; these calls
   only query the K register rows, so they cost nothing. Every unmasked call (prompt, response,
   decoding) stays on FA3, and the KV cache is shared between the two backends.

The positions the code passes are 3 x 1 x L (no text-only row), so transformers never infers packed
sequences from them under FA3.
"""

from __future__ import annotations

import contextlib
import contextvars
import types

BACKENDS = ("sdpa", "flash_attention_3")


def _model_type(model_path: str) -> str:
    """model_type of a checkpoint from its config.json ("qwen2_5_vl", "qwen3_vl"); AutoConfig resolves some saved
    composite configs to their text sub-config, so the file is read directly and a `_text` suffix is dropped."""
    import json
    import os
    path = os.path.join(model_path, "config.json")
    if os.path.exists(path):
        with open(path) as handle:
            kind = json.load(handle).get("model_type", "")
    else:
        from transformers import AutoConfig
        kind = AutoConfig.from_pretrained(model_path).model_type
    return kind[:-5] if kind.endswith("_text") else kind


def load_qwen(model_path: str, attn: str = "sdpa", **kwargs):
    """Qwen2.5-VL or Qwen3-VL (by the checkpoint's model_type) in bf16 on the given attention backend."""
    import torch

    if attn not in BACKENDS:
        raise ValueError(f"attention backend {attn!r}: expected one of {BACKENDS}")
    model_type = _model_type(model_path)
    if model_type == "qwen3_vl":
        from transformers import Qwen3VLForConditionalGeneration as cls
    elif model_type == "qwen2_5_vl":
        from transformers import Qwen2_5_VLForConditionalGeneration as cls
    else:
        raise ValueError(f"{model_path}: model_type {model_type!r} is not a Qwen2.5-VL or Qwen3-VL checkpoint")
    model = cls.from_pretrained(model_path, dtype=torch.bfloat16, attn_implementation=attn, **kwargs)
    if model_type == "qwen3_vl":
        _linear_patch_embed(model)
    if attn == "flash_attention_3":
        _vision_varlen(model)
        _masked_calls_on_sdpa(model.model.language_model)
    return model


def _linear_patch_embed(model) -> None:
    """Run the vision patch embedding as a matmul instead of its Conv3d.

    The patch embedding's kernel equals its stride and each sample is exactly one patch, so the convolution is a
    linear map over the flattened (channels, temporal, height, width) patch: weight.reshape(embed_dim, -1) in that
    same order. Mathematically identical, but for Qwen3-VL's (2, 16, 16) kernel in bf16 cuDNN picks a pathological
    algorithm on H200 (about 40 s per image, 32x the Qwen2.5-VL step; profiled 2026-11-05), while the matmul is
    instant. The conv parameters stay in place, so checkpoints and adapters are unaffected."""
    import torch

    patch_embed = model.model.visual.patch_embed
    conv = patch_embed.proj
    if not isinstance(conv, torch.nn.Conv3d) or tuple(conv.kernel_size) != tuple(conv.stride):
        return

    def forward(self, hidden_states):
        weight = self.proj.weight
        flat = weight.reshape(weight.shape[0], -1)
        return torch.nn.functional.linear(hidden_states.view(-1, flat.shape[1]).to(flat.dtype), flat, self.proj.bias)

    patch_embed.forward = types.MethodType(forward, patch_embed)


def load_full_base(model, adapter: str, flags: dict) -> None:
    """A --full-ft SFT saved its trained base weights as <epoch>/base.safetensors; GRPO checkpoints point at their
    start's file through flags["full_base"]. Load it over the stock weights, before the adapter goes on."""
    from pathlib import Path

    from safetensors.torch import load_file

    path = Path(adapter) / "base.safetensors"
    if not path.is_file():
        if not flags.get("full_ft"):
            return
        path = Path(flags.get("full_base") or "")
        if not path.is_file():
            raise FileNotFoundError(f"--full-ft checkpoint without base weights: {adapter}/base.safetensors or flags full_base {path}")
    state = load_file(str(path), device="cuda")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or missing:
        raise ValueError(f"base weights {path}: {len(missing)} missing, {len(unexpected)} unexpected (e.g. {(missing or unexpected)[:3]})")
    print({"full_base": str(path), "tensors": len(state)}, flush=True)


def _vision_varlen(model) -> None:
    # Both vision towers share the attention layout (qkv, proj, scaling, (hidden, cu_seqlens, position_embeddings));
    # the rotary helper comes from whichever modeling module built this tower.
    import importlib
    import torch
    from flash_attn_interface import flash_attn_varlen_func
    apply_rotary_pos_emb_vision = importlib.import_module(type(model.model.visual).__module__).apply_rotary_pos_emb_vision

    def forward(self, hidden_states, cu_seqlens, rotary_pos_emb=None, position_embeddings=None, **kwargs):
        seq_length = hidden_states.shape[0]
        q, k, v = self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
        cu = cu_seqlens.to(torch.int32)
        max_len = int((cu[1:] - cu[:-1]).max())
        out = flash_attn_varlen_func(q, k, v, cu, cu, max_len, max_len, softmax_scale=self.scaling, causal=False)
        out = out[0] if isinstance(out, tuple) else out
        return self.proj(out.reshape(seq_length, -1).contiguous())

    for block in model.model.visual.blocks:
        block.attn.forward = types.MethodType(forward, block.attn)


def _masked_calls_on_sdpa(language_model) -> None:
    original = language_model.forward

    def forward(*args, attention_mask=None, **kwargs):
        if attention_mask is not None and attention_mask.dim() == 4:
            with _backend(language_model.config, "sdpa"):
                return original(*args, attention_mask=attention_mask, **kwargs)
        return original(*args, attention_mask=attention_mask, **kwargs)

    language_model.forward = forward


@contextlib.contextmanager
def _backend(config, name: str):
    # The decoder layers read config._attn_implementation at call time; the text config object is
    # shared by the text model and every attention layer.
    previous = config._attn_implementation
    config._attn_implementation = name
    try:
        yield
    finally:
        config._attn_implementation = previous


# --- packed training forward --------------------------------------------------------------------------------
# Several examples [prompt | K registers | response] concatenated into one sequence. Every row attends causally
# within its own example (FA3 varlen over cu_seqlens), except the register rows, whose scale-scoped mask
# FlashAttention cannot express: their outputs are recomputed with SDPA over their own example's keys and
# swapped in. The result equals running the examples one by one.

PACKED = "cotiqa_packed_fa3"
_pack = contextvars.ContextVar("cotiqa_pack")


def packed_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    import torch
    import torch.nn.functional as F
    from flash_attn_interface import flash_attn_varlen_func

    pack = _pack.get()
    q, k, v = (t[0].transpose(0, 1) for t in (query, key, value))  # (N, heads, dim)
    out = flash_attn_varlen_func(q, k, v, pack["cu"], pack["cu"], pack["max_len"], pack["max_len"],
                                 softmax_scale=scaling, causal=True)
    out = out[0] if isinstance(out, tuple) else out
    if pack["registers"]:
        rows, values = [], []
        for start, reg_start, count, mask in pack["registers"]:
            end = reg_start + count
            r = F.scaled_dot_product_attention(query[:, :, reg_start:end], key[:, :, start:end], value[:, :, start:end],
                                               attn_mask=mask, scale=scaling, enable_gqa=True)
            rows.append(torch.arange(reg_start, end, device=out.device))
            values.append(r[0].transpose(0, 1))
        out = out.index_put((torch.cat(rows),), torch.cat(values).to(out.dtype))  # out of place: FA3 keeps `out` for backward
    return out.unsqueeze(0), None


def _register_packed() -> None:
    from transformers import AttentionInterface

    AttentionInterface.register(PACKED, packed_attention)


@contextlib.contextmanager
def packed(language_model, cu, max_len: int, registers):
    """Run `language_model` calls inside on the packed backend; `registers` = [(example start, first register row,
    K, (1, 1, K, prompt + K) bool mask)]."""
    _register_packed()
    token = _pack.set({"cu": cu, "max_len": max_len, "registers": registers})
    try:
        with _backend(language_model.config, PACKED):
            yield
    finally:
        _pack.reset(token)
