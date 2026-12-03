"""CPU tests of cotiqa.reader (the gated cross-attention reader hooked into the LM layers) and the vlm protocol."""
import sys
import types
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cotiqa import vlm  # noqa: E402
from cotiqa.reader import CrossAttentionReader  # noqa: E402


class Layer(torch.nn.Module):
    def forward(self, h, *args, **kwargs):
        return h * 1.0


class TupleLayer(torch.nn.Module):
    def forward(self, h, *args, **kwargs):
        return (h * 1.0,)


def fake_base(layer_cls=Layer, n=4):
    lm = types.SimpleNamespace(layers=torch.nn.ModuleList([layer_cls() for _ in range(n)]))
    return types.SimpleNamespace(model=types.SimpleNamespace(language_model=lm),
                                 config=types.SimpleNamespace(model_type="qwen3_vl"))


def run(base, h):
    for layer in base.model.language_model.layers:
        out = layer(h)
        h = out[0] if isinstance(out, tuple) else out
    return h


def views_of(sizes, dim=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    views = [torch.randn(r * c, dim, generator=g) for r, c in sizes]
    return views, list(sizes)


def reader_on(base, **kw):
    args = dict(d_model=16, n_heads=2, vis_dim=8, layers=[1, 3], n_views=2)
    args.update(kw)
    reader = CrossAttentionReader(**args)
    reader.install(base, block=7, capture=object())
    return reader


def open_gates(reader, value=1.0):
    for block in reader.blocks:
        block.g_attn.data.fill_(value)
        block.g_ffn.data.fill_(value)


class ReaderTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.h = torch.randn(1, 5, 16)

    def test_zero_gates_are_identity(self):
        base = fake_base(); reader = reader_on(base)
        ctx = reader.make_context_from_views(*views_of([(2, 3), (2, 2)]))
        reader.activate([ctx])
        self.assertTrue(torch.allclose(run(base, self.h), self.h))

    def test_gate_moves_output_and_depends_on_context(self):
        base = fake_base(); reader = reader_on(base); open_gates(reader)
        ctx_a = reader.make_context_from_views(*views_of([(2, 3), (2, 2)], seed=1))
        ctx_b = reader.make_context_from_views(*views_of([(2, 3), (2, 2)], seed=2))
        reader.activate([ctx_a]); out_a = run(base, self.h)
        reader.activate([ctx_b]); out_b = run(base, self.h)
        self.assertFalse(torch.allclose(out_a, self.h))
        self.assertFalse(torch.allclose(out_a, out_b))

    def test_no_context_is_identity_and_stale_context_cleared(self):
        base = fake_base(); reader = reader_on(base); open_gates(reader)
        self.assertTrue(torch.allclose(run(base, self.h), self.h))  # never activated
        reader.activate([reader.make_context_from_views(*views_of([(2, 3), (2, 2)]))])
        self.assertFalse(torch.allclose(run(base, self.h), self.h))
        reader.clear()
        self.assertTrue(torch.allclose(run(base, self.h), self.h))

    def test_one_context_many_rows(self):
        base = fake_base(); reader = reader_on(base); open_gates(reader)
        reader.activate([reader.make_context_from_views(*views_of([(2, 3), (2, 2)]))])
        h3 = torch.randn(3, 5, 16)
        out3 = run(base, h3)
        for i in range(3):
            self.assertTrue(torch.allclose(out3[i:i + 1], run(base, h3[i:i + 1]), atol=1e-5))

    def test_batched_padding_matches_single(self):
        base = fake_base(); reader = reader_on(base); open_gates(reader)
        ctx_a = reader.make_context_from_views(*views_of([(1, 3), (1, 2)], seed=3))  # 5 keys
        ctx_b = reader.make_context_from_views(*views_of([(2, 3), (1, 3)], seed=4))  # 9 keys
        h2 = torch.randn(2, 5, 16)
        reader.activate([ctx_a, ctx_b]); out = run(base, h2)
        reader.activate([ctx_a]); out_a = run(base, h2[0:1])
        reader.activate([ctx_b]); out_b = run(base, h2[1:2])
        self.assertTrue(torch.allclose(out[0:1], out_a, atol=1e-5))
        self.assertTrue(torch.allclose(out[1:2], out_b, atol=1e-5))

    def test_repeat_duplicates_each_context(self):
        base = fake_base(); reader = reader_on(base); open_gates(reader)
        ctx_a = reader.make_context_from_views(*views_of([(1, 3), (1, 2)], seed=3))
        ctx_b = reader.make_context_from_views(*views_of([(2, 3), (1, 3)], seed=4))
        h4 = torch.randn(4, 5, 16)
        reader.activate([ctx_a, ctx_b], repeat=2); out = run(base, h4)
        reader.activate([ctx_b]); out_b = run(base, h4[3:4])
        self.assertTrue(torch.allclose(out[3:4], out_b, atol=1e-5))

    def test_view_dropout_keeps_one_view(self):
        base = fake_base(); reader = reader_on(base, view_dropout=1.0); open_gates(reader); reader.train()
        views, grids = views_of([(2, 3), (2, 2)])
        ctx = reader.make_context_from_views(views, grids)
        kept = int(ctx.key_mask.sum())
        self.assertIn(kept, (6, 4))  # exactly one whole view survives
        reader.activate([ctx])
        self.assertFalse(torch.isnan(run(base, self.h)).any())
        reader.eval()
        self.assertEqual(int(reader.make_context_from_views(views, grids).key_mask.sum()), 10)  # no dropout in eval

    def test_tuple_layer_output_preserved(self):
        base = fake_base(TupleLayer); reader = reader_on(base); open_gates(reader)
        reader.activate([reader.make_context_from_views(*views_of([(2, 3), (2, 2)]))])
        out = base.model.language_model.layers[1](self.h)
        self.assertIsInstance(out, tuple)
        self.assertFalse(torch.allclose(out[0], self.h))

    def test_heads_round_trip(self):
        base = fake_base(); reader = reader_on(base); open_gates(reader, 0.5)
        views, grids = views_of([(2, 3), (2, 2)])
        reader.activate([reader.make_context_from_views(views, grids)]); out1 = run(base, self.h)
        heads = {"xattn": reader.to_heads(), "flags": {"xattn_block": 7}}
        base2 = fake_base()
        reader2 = CrossAttentionReader.from_heads(base2, heads, capture=object())
        self.assertEqual(reader2.layers, [1, 3])
        self.assertEqual(reader2.block, 7)
        reader2.activate([reader2.make_context_from_views(views, grids)]); out2 = run(base2, self.h)
        self.assertTrue(torch.allclose(out1, out2, atol=1e-6))
        sentinel = object(); vlm.ACTIVE_READER = sentinel
        self.assertIsNone(CrossAttentionReader.from_heads(fake_base(), {"flags": {}}, capture=object()))
        self.assertIs(vlm.ACTIVE_READER, sentinel)

    def test_real_width_context_is_finite_and_zero_gates_are_exact_identity(self):
        # Qwen3-VL-8B (1,152) and Qwen2.5-VL-7B (1,280) vision widths on a full-view-sized grid
        for vis_dim in (1152, 1280):
            base = fake_base(); reader = reader_on(base, d_model=64, n_heads=4, vis_dim=vis_dim)
            views, grids = views_of([(31, 32), (10, 12)], dim=vis_dim)
            ctx = reader.make_context_from_views(views, grids)
            self.assertTrue(all(torch.isfinite(k).all() and torch.isfinite(v).all() for k, v in ctx.kv), vis_dim)
            reader.activate([ctx])
            h = torch.randn(1, 7, 64)
            self.assertTrue(torch.equal(run(base, h), h), vis_dim)
            open_gates(reader)
            self.assertTrue(torch.isfinite(run(base, h)).all(), vis_dim)

    def test_odd_vision_widths_build(self):
        from cotiqa.reader import _sinusoid_2d
        for dim in (10, 1154):
            code = _sinusoid_2d(3, 4, dim, torch.device("cpu"))
            self.assertEqual(tuple(code.shape), (12, dim))
            self.assertTrue(torch.isfinite(code).all())

    def test_gate_values(self):
        reader = reader_on(fake_base()); open_gates(reader, 0.5)
        self.assertEqual(len(reader.gate_values()), 4)
        self.assertAlmostEqual(reader.gate_values()[0], float(torch.tanh(torch.tensor(0.5))), places=6)

    def test_vlm_protocol(self):
        ctx = object()
        e, p = torch.zeros(1, 2, 3), torch.zeros(3, 1, 2)
        vlm.attach_reader(e, p, ctx)
        self.assertIs(vlm.reader_of(e), ctx)
        self.assertIs(vlm.reader_of(p), ctx)
        self.assertIsNone(vlm.reader_of(torch.zeros(1)))

    def test_sync_reader_activates_or_clears(self):
        calls = []
        fake = types.SimpleNamespace(activate=lambda ctxs, repeat=1: calls.append(("activate", ctxs, repeat)),
                                     clear=lambda: calls.append(("clear",)))
        vlm.ACTIVE_READER = fake
        try:
            prefix = torch.zeros(1, 2, 3); pos = torch.zeros(3, 1, 2); ctx = object()
            vlm._attach(prefix, pos, None); vlm.attach_reader(prefix, pos, ctx)
            vlm._sync_reader(prefix, pos)                      # a prefix with a context: activate it
            bare = torch.zeros(1, 2, 3); bare_pos = torch.zeros(3, 1, 2); vlm._attach(bare, bare_pos, None)
            vlm._sync_reader(bare, bare_pos)                   # a prefix without one: clear the stale context
            vlm._sync_reader(torch.zeros(1, 1, 3), torch.zeros(3, 1, 1))  # response tokens: leave it alone
        finally:
            vlm.ACTIVE_READER = None
        self.assertEqual(calls, [("activate", [ctx], 1), ("clear",)])


if __name__ == "__main__":
    unittest.main()
