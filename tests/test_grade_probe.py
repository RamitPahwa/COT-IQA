"""Grade-register probe at decode: per-image grade probabilities in the records, and a decode-time confidence gate (CPU)."""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts" / "grpo"), str(ROOT / "tests")]
import decode_adapter  # noqa: E402
from test_grade_register import make  # noqa: E402


def uniform_head(reg):
    with torch.no_grad():
        reg.grade_head.weight.zero_(); reg.grade_head.bias.zero_(); reg.grade_emb.normal_()


class GateTests(unittest.TestCase):
    def test_gate_hides_the_mixture_when_the_head_is_unsure(self):
        reg = make(); uniform_head(reg); reg.eval()  # 4 bins, uniform -> max prob 0.25
        reg.grade_gate = 0.5
        self.assertTrue(torch.equal(reg()[2], reg.grade_base[0]))
        reg.grade_gate = 0.2
        self.assertFalse(torch.equal(reg()[2], reg.grade_base[0]))
        reg.grade_gate = 0.0
        self.assertFalse(torch.equal(reg()[2], reg.grade_base[0]))

    def test_gate_is_off_by_default_and_ignored_in_training(self):
        reg = make(); uniform_head(reg)
        self.assertEqual(reg.grade_gate, 0.0)
        reg.train(); reg.grade_gate = 0.9
        self.assertFalse(torch.equal(reg()[2], reg.grade_base[0]))


class ProbeTests(unittest.TestCase):
    def test_grade_probs_reads_the_last_forward(self):
        reg = make(); reg.eval(); reg()
        p = decode_adapter.grade_probs(reg)
        self.assertEqual(len(p), 4)
        self.assertAlmostEqual(sum(p), 1.0, places=3)
        self.assertIsNone(decode_adapter.grade_probs(make(grade_bins=0)))

    def test_attach_records_adds_fields_by_id(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.jsonl"
            path.write_text("".join(json.dumps({"id": i, "pred": 3.0}) + "\n" for i in ("a", "b", "c")))
            n = decode_adapter.attach_records(path, {"a": {"grade_p": [0.5, 0.5]}, "c": {"grade_p": [1.0, 0.0]}, "zz": {"grade_p": []}})
            rows = [json.loads(l) for l in path.read_text().splitlines()]
        self.assertEqual(n, 2)
        self.assertEqual([r["id"] for r in rows], ["a", "b", "c"])
        self.assertEqual(rows[0]["grade_p"], [0.5, 0.5]); self.assertNotIn("grade_p", rows[1]); self.assertEqual(rows[2]["pred"], 3.0)


class RebuildGateTests(unittest.TestCase):
    def rebuild(self, **args):
        reg = make(select=2)
        heads = {"aux": {"teacher." + k: v for k, v in reg.state_dict().items()},
                 "flags": {"qformer_vision": True, "qformer_layers": 1, "qformer_heads": 2, "scales": [1, "L384"],
                           "zoom_registers": False, "attr_queries": True, "qformer_vision_select": 2, "grade_register": True}}
        orig = torch.nn.Module.cuda
        torch.nn.Module.cuda = lambda self, *a, **k: self  # CPU test
        try:
            rebuilt, _ = decode_adapter.rebuild_input_register(heads, types.SimpleNamespace(saliency_eval_input=[], teacher_eval_input=[], **args))
        finally:
            torch.nn.Module.cuda = orig
        return rebuilt

    def test_rebuild_sets_the_gate_from_args(self):
        self.assertEqual(self.rebuild(grade_gate=0.6).grade_gate, 0.6)
        self.assertEqual(self.rebuild().grade_gate, 0.0)


if __name__ == "__main__":
    unittest.main()
