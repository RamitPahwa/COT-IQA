"""The cross-attention reader: the language model reads the low-level vision map itself.

Gated cross-attention blocks appended to chosen decoder layers of the LM (forward hooks on
``base.model.language_model.layers[i]``). Every LM position (prompt, image tokens, registers, rationale, answer)
may attend over the merged block-``block`` vision tokens of all views of ITS image: the Q-Former's input, read
DETACHED (no gradient into the vision tower). Flamingo-style tanh gates start at zero, so a fresh reader leaves the
model numerically unchanged.

    h = h + tanh(g_attn) * Attn(LN(h), K, V)
    h = h + tanh(g_ffn)  * FFN(LN(h))

A ``Context`` holds one image's per-layer keys/values and key mask; ``make_context`` builds it from the prompt's
image features (``view_features``), the caller hangs it on the prompt tensors (``cotiqa.vlm.attach_reader``) and
``cotiqa.vlm._step`` / ``decode_batch`` activate it right before the LM runs. Layouts: one context for a batch of
one; one context expanded over G rows (GRPO's repeated cache); N contexts for N rows (batched decode), padded with
a key mask. The reader lives outside the PEFT model and is saved in heads.pt under "xattn".
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from . import vlm


class Context:
    """One image's reader context: per-layer (K, V) of shape (1, H, N, d_head) and a (1, N) key mask."""

    __slots__ = ("kv", "key_mask", "n_keys")

    def __init__(self, kv, key_mask):
        self.kv = kv
        self.key_mask = key_mask
        self.n_keys = int(key_mask.shape[1])


class _Block(nn.Module):
    def __init__(self, d_model, n_heads, vis_dim, ffn_mult):
        super().__init__()
        self.n_heads = n_heads
        self.ln_q = nn.LayerNorm(d_model)
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(vis_dim, d_model)
        self.v = nn.Linear(vis_dim, d_model)
        self.o = nn.Linear(d_model, d_model)
        self.ln_f = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, ffn_mult * d_model), nn.GELU(), nn.Linear(ffn_mult * d_model, d_model))
        self.g_attn = nn.Parameter(torch.zeros(()))
        self.g_ffn = nn.Parameter(torch.zeros(()))

    def heads(self, x):  # (B, N, D) -> (B, H, N, d_head)
        b, n, d = x.shape
        return x.view(b, n, self.n_heads, d // self.n_heads).transpose(1, 2)

    def forward(self, hidden, k, v, key_mask):
        x = hidden.float()
        q = self.heads(self.q(self.ln_q(x)))
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask[:, None, None, :])
        attn = attn.transpose(1, 2).reshape(x.shape)
        x = x + torch.tanh(self.g_attn) * self.o(attn)
        x = x + torch.tanh(self.g_ffn) * self.ffn(self.ln_f(x))
        return x.to(hidden.dtype)


def _sinusoid_2d(rows, cols, dim, device):
    """Fixed 2-D code of a rows x cols token grid, row-major: half the channels over the row coordinate, the rest
    over the column, both normalised to [0, 1] within the view. Sin/cos pairs at geometrically spaced frequencies
    from pi (one half-wave across the view) up to pi * extent (adjacent tokens a half-wave apart), so every channel
    is a finite, non-aliased position signal at any width."""
    r = torch.arange(rows, device=device, dtype=torch.float32) / max(rows - 1, 1)
    c = torch.arange(cols, device=device, dtype=torch.float32) / max(cols - 1, 1)
    half = dim // 2

    def code(coord, width, extent):  # (n,) -> (n, width)
        pairs = (width + 1) // 2
        freqs = math.pi * (2.0 ** torch.linspace(0.0, math.log2(max(extent, 2)), pairs, device=device))
        ang = coord[:, None] * freqs[None]
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=1)[:, :width]

    rc = code(r, half, rows)[:, None, :].expand(rows, cols, half)
    cc = code(c, dim - half, cols)[None, :, :].expand(rows, cols, dim - half)
    return torch.cat([rc, cc], dim=-1).reshape(rows * cols, dim)


class CrossAttentionReader(nn.Module):
    def __init__(self, d_model: int, n_heads: int, vis_dim: int, layers, n_views: int = 4, ffn_mult: int = 2,
                 view_dropout: float = 0.0):
        super().__init__()
        self.d_model, self.n_heads, self.vis_dim = int(d_model), int(n_heads), int(vis_dim)
        self.layers = [int(i) for i in layers]
        self.n_views, self.ffn_mult, self.view_dropout = int(n_views), int(ffn_mult), float(view_dropout)
        self.blocks = nn.ModuleList([_Block(self.d_model, self.n_heads, self.vis_dim, self.ffn_mult) for _ in self.layers])
        self.ln_ctx = nn.LayerNorm(self.vis_dim)
        self.view_emb = nn.Embedding(self.n_views, self.vis_dim)
        self.block = None
        self.capture = None
        self.handles = []
        self._active = None  # ([K per block], [V per block], key mask (B, N)) or None

    # ---- installation -------------------------------------------------------------------------------------------
    def install(self, base, block: int, capture=None) -> None:
        """Hook the chosen LM layers, keep the block capture the contexts read from, and become vlm.ACTIVE_READER."""
        from .vlm import BlockCapture

        self.block = int(block)
        self.capture = capture if capture is not None else BlockCapture(base, self.block)
        for handle in self.handles:
            handle.remove()
        layers = base.model.language_model.layers
        self.handles = [layers[i].register_forward_hook(self._hook(j)) for j, i in enumerate(self.layers)]
        vlm.ACTIVE_READER = self

    def _hook(self, j):
        def hook(module, args, output):
            if self._active is None:
                return output
            hidden = output[0] if isinstance(output, tuple) else output
            new = self._read(j, hidden)
            return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new
        return hook

    def _read(self, j, hidden):  # not _apply: nn.Module uses that name for .to()/.cuda()
        ks, vs, mask = self._active
        k, v = ks[j], vs[j]
        b = hidden.shape[0]
        if k.shape[0] == 1 and b > 1:  # one image, several rows (GRPO's repeated cache)
            k, v, mask = k.expand(b, -1, -1, -1), v.expand(b, -1, -1, -1), mask.expand(b, -1)
        elif k.shape[0] != b:
            raise RuntimeError(f"reader context has {k.shape[0]} rows, hidden states {b}")
        return self.blocks[j](hidden, k, v, mask)

    # ---- contexts -----------------------------------------------------------------------------------------------
    def make_context_from_views(self, views, grids) -> Context:
        """Context of one image from its per-view token tensors [(N_k, vis_dim)] and grids [(rows, cols)]."""
        device = views[0].device
        parts, keep = [], []
        drop = torch.zeros(len(views), dtype=torch.bool)
        if self.training and self.view_dropout > 0:
            drop = torch.rand(len(views)) < self.view_dropout
            if bool(drop.all()):
                drop[torch.randint(len(views), ())] = False
        for i, (tokens, (rows, cols)) in enumerate(zip(views, grids)):
            x = tokens.detach().float() + _sinusoid_2d(rows, cols, self.vis_dim, device) + self.view_emb.weight[min(i, self.n_views - 1)]
            parts.append(x)
            keep.append(torch.full((tokens.shape[0],), not bool(drop[i]), dtype=torch.bool, device=device))
        x = self.ln_ctx(torch.cat(parts, dim=0)).unsqueeze(0)  # (1, N, vis_dim)
        kv = [(blk.heads(blk.k(x)), blk.heads(blk.v(x))) for blk in self.blocks]
        return Context(kv, torch.cat(keep).unsqueeze(0))

    def make_context(self, image_embeds, inputs) -> Context:
        """Context of the prompt whose image features prefix_state returned, read from the block capture (detached)."""
        views, grids = vlm.view_features(image_embeds, inputs, self.capture)
        return self.make_context_from_views(views, grids)

    def activate(self, contexts, repeat: int = 1) -> None:
        """Make `contexts` (one per batch row, each repeated `repeat` times) the active context of the hooks."""
        n = max(c.n_keys for c in contexts)
        ks, vs = [], []
        for j in range(len(self.blocks)):
            ks.append(torch.cat([F.pad(c.kv[j][0], (0, 0, 0, n - c.n_keys)) for c in contexts]).repeat_interleave(repeat, dim=0))
            vs.append(torch.cat([F.pad(c.kv[j][1], (0, 0, 0, n - c.n_keys)) for c in contexts]).repeat_interleave(repeat, dim=0))
        mask = torch.cat([F.pad(c.key_mask, (0, n - c.n_keys), value=False) for c in contexts]).repeat_interleave(repeat, dim=0)
        self._active = (ks, vs, mask)

    def clear(self) -> None:
        self._active = None

    # ---- introspection and persistence --------------------------------------------------------------------------
    def gate_values(self):
        return [float(torch.tanh(g.detach())) for blk in self.blocks for g in (blk.g_attn, blk.g_ffn)]

    def config(self):
        return {"d_model": self.d_model, "n_heads": self.n_heads, "vis_dim": self.vis_dim, "layers": self.layers,
                "n_views": self.n_views, "ffn_mult": self.ffn_mult, "view_dropout": self.view_dropout, "block": self.block}

    def to_heads(self):
        return {"config": self.config(), "state": {k: v.detach().cpu() for k, v in self.state_dict().items()}}

    @classmethod
    def from_heads(cls, base, heads, capture=None):
        """The reader a heads.pt describes, installed on `base`; None (and vlm.ACTIVE_READER untouched) without one."""
        spec = heads.get("xattn") if isinstance(heads, dict) else None
        if not spec:
            return None
        cfg = dict(spec["config"])
        block = cfg.pop("block")
        reader = cls(**cfg)
        reader.load_state_dict(spec["state"])
        reader.install(base, block, capture)
        return reader


def assert_no_reader(heads, where: str) -> None:
    """Scripts that load a heads.pt but do not install the reader must refuse --xattn-layers checkpoints: a forward
    without the reader is a different model, and its numbers would describe the wrong thing."""
    if isinstance(heads, dict) and heads.get("xattn"):
        raise ValueError(f"{where}: this checkpoint has a cross-attention reader (heads.pt['xattn']); {where} does not "
                         "install it, so its outputs would not be the model's. Use decode_adapter/readout_forced or wire the reader in.")
