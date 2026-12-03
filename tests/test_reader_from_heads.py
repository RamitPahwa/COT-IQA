"""Loading the reader from heads.pt as decode_adapter, train_grpo2 and readout_forced do (CPU)."""
import sys
import types
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cotiqa import vlm  # noqa: E402
from cotiqa.reader import CrossAttentionReader  # noqa: E402


def fake_base(n=4):
    lm = types.SimpleNamespace(layers=torch.nn.ModuleList([torch.nn.Identity() for _ in range(n)]))
    visual = types.SimpleNamespace(config=types.SimpleNamespace(hidden_size=8), spatial_merge_unit=4,
                                   blocks=torch.nn.ModuleList([torch.nn.Identity() for _ in range(8)]))
    return types.SimpleNamespace(model=types.SimpleNamespace(language_model=lm, visual=visual),
                                 config=types.SimpleNamespace(model_type="qwen3_vl"))


class FromHeadsTests(unittest.TestCase):
    def setUp(self):
        vlm.ACTIVE_READER = None

    def test_from_heads_absent_returns_none(self):
        sentinel = object(); vlm.ACTIVE_READER = sentinel
        base = fake_base()
        for heads in ({"flags": {}}, {"xattn": None, "flags": {}}):  # pre-reader checkpoints and train_arm's "xattn": None
            self.assertIsNone(CrossAttentionReader.from_heads(base, heads))
        self.assertIs(vlm.ACTIVE_READER, sentinel)
        self.assertEqual(sum(len(layer._forward_hooks) for layer in base.model.language_model.layers), 0)

    def test_from_heads_installs_hooks_on_listed_layers_and_owns_a_capture(self):
        reader = CrossAttentionReader(16, 2, 8, [1, 3], n_views=2)
        reader.install(fake_base(), block=7, capture=object())
        heads = {"xattn": reader.to_heads(), "flags": {"xattn_block": 7}}
        base = fake_base()
        loaded = CrossAttentionReader.from_heads(base, heads)
        self.assertIs(vlm.ACTIVE_READER, loaded)
        hooked = [i for i, layer in enumerate(base.model.language_model.layers) if layer._forward_hooks]
        self.assertEqual(hooked, [1, 3])
        self.assertEqual(loaded.capture.blocks, [7])  # its own BlockCapture on the saved block
        self.assertTrue(loaded.training and all(p.requires_grad for p in loaded.parameters()))  # eval() and freezing are the caller's job

    def test_assert_no_reader_guards_scripts_that_cannot_read(self):
        from cotiqa.reader import assert_no_reader
        assert_no_reader({"flags": {}}, "eval_ev_readout")          # pre-reader checkpoint: fine
        assert_no_reader({"xattn": None, "flags": {}}, "x")         # train_arm's empty entry: fine
        with self.assertRaises(ValueError):
            assert_no_reader({"xattn": {"config": {}, "state": {}}}, "eval_ev_readout")


if __name__ == "__main__":
    unittest.main()
