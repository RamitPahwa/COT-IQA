"""CPU check of --qformer-plus-select: register count, view scoping, shared tokens, heads.pt round trip (python tests/check_qformer_select.py)."""
import sys, types
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(REPO / "scripts" / "grpo")]
import numpy as np, torch
import train_arm
from train_arm import build_qformer_register, scale_mask, CompositeRegister
import decode_adapter
from cotiqa import vlm

torch.manual_seed(0)
H, D = 64, 48
scales = ["1", "L384", "L224"]
scale_map = [2, 1, 0]
n_tok = {2: 100, 1: 60, 0: 42}  # native, L384, L224 tokens (L224 of 1024x768: 7 x 6)
T = sum(n_tok.values())
scale_ids = np.concatenate([np.full(n, s) for s, n in n_tok.items()])
def cache(ids):
    return {"index": {i: k for k, i in enumerate(ids)}, "tokens": [torch.randn(T, D) for _ in ids],
            "scale": [torch.from_numpy(scale_ids) for _ in ids], "mask": [torch.ones(T, dtype=torch.bool) for _ in ids],
            "hse": [np.zeros((T, 3), np.int64) for _ in ids]}
data = cache(["a", "b"])
train_arm.load_token_data = lambda *a, **k: data  # build_qformer_register loads the cache through this

args = types.SimpleNamespace(saliency_scale_map="2,1,0", saliency_cls=False, saliency_input="x.npz", teacher_control="none", seed=0,
    qformer_layers=2, qformer_heads=6, saliency_dropout=0.3, qformer_blur=True, attr_queries=True, free_queries=0,
    token_per_query=True, legible_registers=False, attr_loc=False, qformer_plus_select=32, saliency_per_scale=False,
    saliency_tau=1.0, score_weight=0.1, saliency_scorer_width=128, saliency_scorer_depth=1, plus_saliency_scale=None)
reg = build_qformer_register(args, scales, H, "cpu", torch.zeros(1, H))
assert isinstance(reg, CompositeRegister)
n_qf = len(reg.qf.assign)
print("qf registers", n_qf, "(per scale", reg.qf.per_scale, ")")

reg.eval()
out = reg("a")
print("eval rows", out.shape[0], "expected", n_qf + 3 * 32)
assert out.shape == (n_qf + 3 * 32, H)
assign = reg.assign(out.shape[0])
assert assign[:n_qf] == reg.qf.assign and assign[n_qf:] == [r % 3 for r in range(96)]

# shared tokens: one standardized_tokens call per composite forward
calls = []
orig = train_arm.SaliencyRegister.standardized_tokens
def counted(self, image_id):  # count the real lookups, not the shared-token hits
    if not (self._shared_tokens is not None and self._shared_tokens[0] == image_id):
        calls.append(type(self).__name__)
    return orig(self, image_id)
train_arm.SaliencyRegister.standardized_tokens = counted
reg("b")
train_arm.SaliencyRegister.standardized_tokens = orig
print("token computations per composite forward:", calls)
assert calls == ["QFormerRegister"]
assert reg.qf._shared_tokens is None and reg.sal._shared_tokens is None

# same tokens to both parts == the parts run alone
x_q = reg.qf("a"); x_s = reg.sal("a")
assert torch.allclose(out, torch.cat([x_q, x_s])), "composite != parts"

# training: dropout can leave a scale < 32 tokens -> fewer rows, assign follows
reg.train()
rows = [reg("a").shape[0] for _ in range(20)]
print("train rows over 20 draws (dropout 0.3):", sorted(set(rows)))
for n in set(rows):
    a = reg.assign(n); assert len(a) == n

# attention scoping through scale_mask: 4 images (3 views + zoom crop), prompt text around them
class FakeBase:
    config = types.SimpleNamespace(image_token_id=7)
seq = [1] * 5
ranges = []
for n in (30, 20, 10, 15):  # image token runs: view0, view1, view2, zoom crop
    ranges.append((len(seq), len(seq) + n)); seq += [7] * n + [1] * 3
inputs = {"input_ids": torch.tensor([seq]), "image_grid_thw": torch.tensor([[1, 2, n * 2] for n in (30, 20, 10, 15)])}
embeds = torch.zeros(1, len(seq), H)
reg.eval(); r = reg("a")
m = scale_mask(r, embeds, inputs, FakeBase(), "cpu", reg.assign)[0, 0]
P = len(seq)
for k in range(r.shape[0]):
    own = reg.assign(r.shape[0])[k]
    seen = [bool(m[k, s:e].all()) for s, e in ranges]
    hidden = [not bool(m[k, s:e].any()) for s, e in ranges]
    assert seen[own] and all(hidden[j] for j in range(4) if j != own), (k, own, seen)
    assert bool(m[k, P + k]) and int(m[k, P:].sum()) == 1
print("mask", tuple(m.shape), "every register sees only its own view; the zoom crop is hidden from all")

# heads.pt round trip through decode_adapter.rebuild_input_register
flags = {"saliency_input": "x.npz", "qformer": True, "saliency_scale_map": "2,1,0", "qformer_layers": 2, "qformer_heads": 6,
         "qformer_blur": True, "attr_queries": True, "free_queries": 0, "token_per_query": True, "qformer_plus_select": 32,
         "plus_saliency_scale": None, "scales": scales}
heads = {"flags": flags, "aux": {f"teacher.{k}": v for k, v in reg.state_dict().items()}}
torch.cuda.is_available = lambda: False
import torch.nn as nn
nn.Module.cuda = lambda self, *a, **k: self  # CPU test: rebuild calls .cuda()
re_reg, specs = decode_adapter.rebuild_input_register(heads, types.SimpleNamespace(saliency_eval_input=[], teacher_eval_input=[]))
re_reg.data = data
r2 = re_reg("a")
print("rebuilt", type(re_reg).__name__, "rows", r2.shape[0], "max |diff|", float((r2 - r).abs().max()))
assert torch.allclose(r2, r, atol=1e-6)
assert re_reg.assign(r2.shape[0]) == reg.assign(r.shape[0])

# musiq-train fields reach both parts
reg._online = ["m"]; reg.online_images = {"a": "x"}; reg.online_max_pixels = 5
assert reg.qf._online == reg.sal._online == ["m"] and reg.sal.online_images == {"a": "x"} and reg.qf.online_max_pixels == 5

# backward: grads reach Q-Former, selected-register MLPs and scorer
reg._online = None; reg.train()
reg("a").sum().backward()
g = {n: p.grad is not None and float(p.grad.abs().sum()) > 0 for n, p in reg.named_parameters()}
print("grad reaches: qf.proj", g["qf.proj.weight"], "| sal.mlps.0", g["sal.mlps.0.2.weight"], "| sal.scorers", g["sal.scorers.0.0.weight"])
print("ALL OK")

# older composite (--plus-saliency-scale, no select): no assign, default scoping as trained
args.qformer_plus_select, args.plus_saliency_scale, args.plus_saliency_score = 0, 2, False
old = build_qformer_register(args, scales, H, "cpu", torch.zeros(1, H))
assert getattr(old, "assign", None) is None and old.sal.select == 0
print("plus-saliency composite unchanged: assign", getattr(old, "assign", None), "rows", old.eval()("a").shape[0])
