"""DETR-style learned distortion queries over a frozen vision tower's patch tokens.

N learned queries cross-attend (a small transformer decoder) over one image's patch tokens (Qwen2.5-VL block-7 cache,
cache_qwen_vit_tokens.py, all scales, with hashed 10x10 positions and scale ids). Each query predicts one distortion
"object": family (taxonomy families + no-object), leaf (taxonomy leaves), severity (none..extreme) and a box
(cx, cy, w, h in [0, 1]; a global distortion is the whole frame). Training matches queries to the image's known
distortions one-to-one (Hungarian, as in DETR); unmatched queries learn no-object.

Targets are partial: a family-only object (e.g. "noise" from a rationale) supervises the family head only, an object
without a box skips the box terms. Used two ways in GRPO: as the reward's grader (the predicted set the model's cited
distortions are matched against) and as an input, `register_delta` added to the policy's registers (zero-init, so the
policy starts exactly at its SFT behaviour and the GRPO gradient reaches the queries through the log-probs).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

SEVERITIES = ["none", "slight", "moderate", "strong", "severe", "extreme"]


def box_cxcywh_to_xyxy(b):
    cx, cy, w, h = b.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)


def giou(a, b):
    """Pairwise generalized IoU of xyxy boxes a (N, 4), b (M, 4) -> (N, M)."""
    area_a = (a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0)
    area_b = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
    lt = torch.max(a[:, None, :2], b[None, :, :2]); rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    union = area_a[:, None] + area_b[None] - inter
    iou = inter / union.clamp(min=1e-6)
    lt2 = torch.min(a[:, None, :2], b[None, :, :2]); rb2 = torch.max(a[:, None, 2:], b[None, :, 2:])
    hull = (rb2 - lt2).clamp(min=0).prod(-1)
    return iou - (hull - union) / hull.clamp(min=1e-6)


class DistortionQueries(nn.Module):
    def __init__(self, in_dim: int, n_families: int, n_leaves: int, n_queries: int = 16, d: int = 256,
                 layers: int = 2, heads: int = 8, lm_hidden: int = 0, n_registers: int = 0):
        super().__init__()
        self.n_families, self.n_leaves = n_families, n_leaves
        self.inp = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, d))
        self.pos = nn.Embedding(100, d); self.scale = nn.Embedding(3, d)
        self.queries = nn.Embedding(n_queries, d)
        layer = nn.TransformerDecoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, layers)
        self.family = nn.Linear(d, n_families + 1)  # last = no-object
        self.leaf = nn.Linear(d, n_leaves)
        self.severity = nn.Linear(d, len(SEVERITIES))
        self.box = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 4))
        self.reg_proj = None
        if lm_hidden and n_registers:  # queries -> additive deltas on the policy's K registers (attention pooling)
            self.reg_query = nn.Parameter(torch.randn(n_registers, d) * 0.02)
            self.reg_proj = nn.Linear(d, lm_hidden)
            nn.init.zeros_(self.reg_proj.weight); nn.init.zeros_(self.reg_proj.bias)

    def forward(self, tokens, scale_ids, hse, mask=None):
        """tokens (B, T, in_dim), scale_ids/hse (B, T) long, mask (B, T) bool valid. Returns dict of (B, N, .)."""
        x = self.inp(tokens) + self.pos(hse.clamp(0, 99)) + self.scale(scale_ids.clamp(0, 2))
        q = self.queries.weight.unsqueeze(0).expand(x.shape[0], -1, -1)
        h = self.decoder(q, x, memory_key_padding_mask=None if mask is None else ~mask)
        self.last_h = h
        return {"family": self.family(h), "leaf": self.leaf(h), "severity": self.severity(h),
                "box": self.box(h).sigmoid()}

    def register_delta(self):
        """(B, K, lm_hidden) additive deltas for the policy's registers, from the last forward's query states."""
        att = torch.softmax(self.reg_query @ self.last_h.transpose(1, 2) / self.last_h.shape[-1] ** 0.5, -1)
        return self.reg_proj(att @ self.last_h)

    @torch.no_grad()
    def predicted_set(self, out, b: int = 0, thresh: float = 0.5):
        """Objects of image b whose no-object probability is below thresh: list of dicts (family, leaf, severity, box, p)."""
        pf = out["family"][b].softmax(-1); keep = pf[:, -1] < thresh
        objs = []
        for i in keep.nonzero().flatten().tolist():
            objs.append({"family": int(pf[i, :-1].argmax()), "leaf": int(out["leaf"][b, i].argmax()),
                         "severity": int(out["severity"][b, i].argmax()), "box": out["box"][b, i].tolist(),
                         "p": float(1 - pf[i, -1])})
        return objs


def match_and_loss(out, targets, w_family=1.0, w_leaf=1.0, w_sev=0.5, w_l1=5.0, w_giou=2.0, eos_coef=0.1):
    """Hungarian matching + DETR losses. targets: list (len B) of lists of objects
    {"family": int, "leaf": int or -1, "severity": int or -1, "box": [cx, cy, w, h] or None}."""
    from scipy.optimize import linear_sum_assignment
    B, N, _ = out["family"].shape
    nf = out["family"].shape[-1] - 1
    fam_t = torch.full((B, N), nf, dtype=torch.long, device=out["family"].device)
    leaf_l, sev_l, box_l, n_obj = [], [], [], 0
    for b, objs in enumerate(targets):
        if not objs:
            continue
        pf = out["family"][b].softmax(-1)
        cost = -pf[:, [o["family"] for o in objs]] * w_family
        lf = [o["leaf"] for o in objs]
        if any(l >= 0 for l in lf):
            pl = out["leaf"][b].softmax(-1)
            cost = cost - w_leaf * torch.stack([pl[:, l] if l >= 0 else torch.zeros(N, device=pl.device) for l in lf], 1)
        bx = [o["box"] for o in objs]
        if any(x is not None for x in bx):
            tb = torch.tensor([x if x is not None else [0.5, 0.5, 1, 1] for x in bx], device=pf.device)
            has = torch.tensor([x is not None for x in bx], device=pf.device, dtype=pf.dtype)
            cl1 = torch.cdist(out["box"][b], tb, p=1)
            cg = -giou(box_cxcywh_to_xyxy(out["box"][b]), box_cxcywh_to_xyxy(tb))
            cost = cost + (w_l1 * cl1 + w_giou * cg) * has
        qi, ti = linear_sum_assignment(cost.detach().float().cpu().numpy())
        for q, t in zip(qi, ti):
            o = objs[t]; fam_t[b, q] = o["family"]; n_obj += 1
            if o["leaf"] >= 0: leaf_l.append(F.cross_entropy(out["leaf"][b, q][None], torch.tensor([o["leaf"]], device=pf.device)))
            if o["severity"] >= 0: sev_l.append(F.cross_entropy(out["severity"][b, q][None], torch.tensor([o["severity"]], device=pf.device)))
            if o["box"] is not None:
                tb1 = torch.tensor([o["box"]], device=pf.device)
                box_l.append(w_l1 * F.l1_loss(out["box"][b, q][None], tb1, reduction="sum")
                             + w_giou * (1 - giou(box_cxcywh_to_xyxy(out["box"][b, q][None]), box_cxcywh_to_xyxy(tb1))).sum())
    weight = torch.ones(nf + 1, device=out["family"].device); weight[-1] = eos_coef
    loss_f = F.cross_entropy(out["family"].flatten(0, 1), fam_t.flatten(), weight=weight)
    z = out["family"].sum() * 0
    loss_l = torch.stack(leaf_l).mean() if leaf_l else z
    loss_s = torch.stack(sev_l).mean() if sev_l else z
    loss_b = torch.stack(box_l).sum() / max(n_obj, 1) if box_l else z
    total = w_family * loss_f + w_leaf * loss_l + w_sev * loss_s + loss_b
    return total, {"family": float(loss_f), "leaf": float(loss_l), "severity": float(loss_s), "box": float(loss_b)}
