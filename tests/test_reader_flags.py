"""train_arm's reader flags and builder (CPU)."""
import argparse
import sys
import types
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import train_arm  # noqa: E402
from cotiqa.reader import CrossAttentionReader  # noqa: E402


def fake_base():
    lm = types.SimpleNamespace(layers=torch.nn.ModuleList([torch.nn.Identity() for _ in range(4)]))
    visual = types.SimpleNamespace(config=types.SimpleNamespace(hidden_size=8), spatial_merge_unit=4,
                                   blocks=torch.nn.ModuleList([torch.nn.Identity() for _ in range(8)]))  # BlockCapture hooks these
    return types.SimpleNamespace(model=types.SimpleNamespace(language_model=lm, visual=visual),
                                 config=types.SimpleNamespace(model_type="qwen3_vl",
                                                              text_config=types.SimpleNamespace(hidden_size=16, num_attention_heads=2)))


class ReaderFlagTests(unittest.TestCase):
    def parse(self, argv):
        parser = argparse.ArgumentParser()
        parser.add_argument("--qformer-vision-block", type=int, default=None)
        train_arm.add_reader_args(parser)
        return parser.parse_args(argv)

    def test_flags_default_off(self):
        args = self.parse([])
        self.assertIsNone(args.xattn_layers)
        self.assertIsNone(train_arm.build_reader(args, fake_base(), n_views=2, device="cpu"))

    def test_builder_reads_flags_and_defaults_block_to_qformer(self):
        args = self.parse(["--xattn-layers", "1,3", "--qformer-vision-block", "7"])
        reader = train_arm.build_reader(args, fake_base(), n_views=2, device="cpu", capture=object())
        self.assertIsInstance(reader, CrossAttentionReader)
        self.assertEqual(reader.layers, [1, 3])
        self.assertEqual(reader.block, 7)
        self.assertEqual((reader.d_model, reader.n_heads, reader.vis_dim, reader.n_views), (16, 2, 8, 2))
        self.assertEqual(reader.ffn_mult, 2)
        self.assertAlmostEqual(reader.view_dropout, 0.1)
        self.assertEqual(reader.blocks[0].q.weight.dtype, torch.float32)

    def test_explicit_block_wins(self):
        args = self.parse(["--xattn-layers", "2", "--xattn-block", "5", "--xattn-view-dropout", "0", "--xattn-ffn", "1", "--qformer-vision-block", "7"])
        reader = train_arm.build_reader(args, fake_base(), n_views=4, device="cpu", capture=object())
        self.assertEqual((reader.block, reader.view_dropout, reader.ffn_mult), (5, 0.0, 1))


if __name__ == "__main__":
    unittest.main()
