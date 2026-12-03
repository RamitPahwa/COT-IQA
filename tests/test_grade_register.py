"""--grade-register: one legible grade token built from the grade head's bin probabilities (CPU)."""
import argparse
import sys
import types
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts" / "grpo")]
import train_arm  # noqa: E402
from train_arm import VisionQFormerRegister  # noqa: E402

H, D, W = 16, 8, 8  # LM width, vision-token width, Q-Former width


def make(grade_bins=4, select=0, dropout=0.0, n_views=2):
    reg = VisionQFormerRegister(H, torch.zeros(1, H), D, n_views, width=W, layers=1, heads=2, input="direct",
                                attrs=True, select=select, grade_bins=grade_bins, grade_dropout=dropout)
    torch.manual_seed(0)
    reg.set_tokens([torch.randn(5, D) for _ in range(n_views)], [(1, 5)] * n_views)
    return reg


def fake_args(**over):
    args = dict(qformer_vision_block=None, zoom_crops=1, zoom_registers=False, qformer_width=W, qformer_layers=1,
                qformer_heads=2, saliency_dropout=0.0, qformer_blur=False, qformer_vision_input="direct", attr_queries=True,
                free_queries=0, token_per_query=False, legible_registers=False, attr_loc=False, qformer_vision_select=0,
                aes_targets=None, grade_register=False, grade_bins=10, grade_weight=0.0, grade_register_dropout=0.3,
                qformer_vision_patches=False)
    args.update(over)
    return types.SimpleNamespace(**args)


def fake_base():
    return types.SimpleNamespace(config=types.SimpleNamespace(vision_config=types.SimpleNamespace(hidden_size=D, out_hidden_size=D)))


class GradeTokenTests(unittest.TestCase):
    def test_off_by_default(self):
        reg = VisionQFormerRegister(H, torch.zeros(1, H), D, 2, width=W, layers=1, heads=2, input="direct", attrs=True).eval()
        self.assertIsNone(reg.grade_head)
        reg.set_tokens([torch.randn(5, D) for _ in range(2)], [(1, 5)] * 2)
        self.assertEqual(reg().shape, (2, H))
        self.assertEqual(list(reg.assign), [0, 1])

    def test_adds_one_global_token_after_the_qformer_tokens(self):
        reg = make().eval()
        self.assertEqual(reg().shape, (3, H))
        self.assertEqual(list(reg.assign), [0, 1, -1])

    def test_token_is_base_plus_the_grade_heads_word_mixture(self):
        reg = make().eval()
        with torch.no_grad():
            reg.grade_emb.copy_(torch.eye(4, H) * 3)  # bin b -> 3 e_b
            reg.grade_head.weight.zero_()
            reg.grade_head.bias.copy_(torch.tensor([0.0, 0.0, 30.0, 0.0]))  # bin 2 certain
            reg.grade_base.fill_(0.5)
        tok = reg()[2]
        expect = torch.full((H,), 0.5)
        expect[2] += 3
        self.assertTrue(torch.allclose(tok, expect, atol=1e-4), tok)
        self.assertEqual(reg.last_grade_logits.shape, (4,))

    def test_dropout_hides_the_evidence_only_in_training(self):
        reg = make(dropout=1.0)
        with torch.no_grad():
            reg.grade_emb.normal_()
            reg.grade_base.fill_(0.5)
        reg.train()
        self.assertTrue(torch.allclose(reg()[2], torch.full((H,), 0.5)))
        reg.eval()
        self.assertFalse(torch.allclose(reg()[2], torch.full((H,), 0.5)))

    def test_mixture_is_detached_from_the_grade_head(self):
        reg = make().eval()
        with torch.no_grad():
            reg.grade_emb.normal_()
        reg()[2].sum().backward()
        self.assertIsNone(reg.grade_head.weight.grad)
        self.assertIsNotNone(reg.grade_base.grad)

    def test_selected_rows_follow_the_grade_token(self):
        reg = make(select=2).eval()
        out = reg()
        self.assertEqual(out.shape, (2 + 1 + 2 * 2, H))
        self.assertEqual(reg.assign(out.shape[0]), [0, 1, -1, 0, 1, 0, 1])

    def test_set_grade_words_writes_the_centres_as_the_answer_does(self):
        reg = make()
        emb = torch.nn.Embedding(50, H)

        class Tok:  # one id per character, as Qwen tokenizes digits
            def __call__(self, text, add_special_tokens=False):
                return types.SimpleNamespace(input_ids=[ord(c) % 50 for c in text])

        words = reg.set_grade_words(Tok(), emb, torch.tensor([1.9, 2.7, 3.4, 4.2]))
        self.assertEqual(words, ["1.90", "2.70", "3.40", "4.20"])
        ids = [ord(c) % 50 for c in " 2.70"]
        self.assertTrue(torch.allclose(reg.grade_emb[1], emb.weight[ids].mean(0)))


class BuilderTests(unittest.TestCase):
    def parse(self, argv):
        parser = argparse.ArgumentParser()
        train_arm.add_grade_register_args(parser)
        return parser.parse_args(argv)

    def test_flags_default_off(self):
        args = self.parse([])
        self.assertFalse(args.grade_register)
        self.assertAlmostEqual(args.grade_register_dropout, 0.3)

    def test_builder_passes_bins_and_dropout(self):
        args = fake_args(grade_register=True, grade_weight=0.1, grade_bins=5, grade_register_dropout=0.2)
        reg = train_arm.build_vision_qformer_register(args, [1, "L384"], fake_base(), H, "cpu", torch.zeros(1, H))
        self.assertEqual(reg.grade_head.out_features, 5)
        self.assertAlmostEqual(reg.grade_dropout, 0.2)

    def test_builder_without_the_flag_has_no_grade_token(self):
        reg = train_arm.build_vision_qformer_register(fake_args(), [1, "L384"], fake_base(), H, "cpu", torch.zeros(1, H))
        self.assertIsNone(reg.grade_head)

    def test_builder_refuses_a_grade_register_without_the_grade_loss(self):
        with self.assertRaises(ValueError):
            train_arm.build_vision_qformer_register(fake_args(grade_register=True, grade_weight=0.0), [1, "L384"],
                                                    fake_base(), H, "cpu", torch.zeros(1, H))


class RebuildTests(unittest.TestCase):
    def test_decode_rebuilds_the_grade_register_from_heads(self):
        import decode_adapter
        reg = make(select=2)
        with torch.no_grad():
            reg.grade_emb.normal_()
        heads = {"aux": {"teacher." + k: v for k, v in reg.state_dict().items()},
                 "flags": {"qformer_vision": True, "qformer_layers": 1, "qformer_heads": 2, "scales": [1, "L384"],
                           "zoom_registers": False, "attr_queries": True, "qformer_vision_select": 2, "grade_register": True}}
        args = types.SimpleNamespace(saliency_eval_input=[], teacher_eval_input=[])
        orig = torch.nn.Module.cuda
        torch.nn.Module.cuda = lambda self, *a, **k: self  # CPU test
        try:
            rebuilt, _ = decode_adapter.rebuild_input_register(heads, args)
        finally:
            torch.nn.Module.cuda = orig
        self.assertEqual(rebuilt.grade_head.out_features, 4)
        self.assertTrue(torch.equal(rebuilt.grade_emb, reg.grade_emb))
        rebuilt.set_tokens(reg.tokens, reg.grids)
        reg.eval()
        self.assertTrue(torch.allclose(rebuilt(), reg(), atol=1e-5))


if __name__ == "__main__":
    unittest.main()
