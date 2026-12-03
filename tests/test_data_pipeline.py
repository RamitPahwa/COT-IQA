import argparse
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cotiqa.data import IQAManifestDataset, audit_manifests, read_manifest, write_manifest


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare = load_script("prepare_manifests")


class DataPipelineTests(unittest.TestCase):
    def test_koniq_label_scale_and_first_turn_join(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "scores.csv").write_text(
                "image_name,MOS,MOS_zscore\na.jpg,3.8,77.0\nb.jpg,2.2,31.0\n")
            # Deliberately different MOS scale in split metadata.
            (root / "splits.csv").write_text(
                "image_name,MOS,set\na.jpg,77.0,training\nb.jpg,31.0,test\n")
            prepare.prepare_koniq(argparse.Namespace(
                scores=root / "scores.csv", splits=root / "splits.csv",
                split_image_column="image_name", split_column="set", image_column="image_name",
                mos_column="MOS", image_prefix="images", score_min=1, score_max=5, out_dir=root))
            train_path = root / "koniq_train.jsonl"
            train = read_manifest(train_path)
            self.assertEqual(train[0]["score"], 3.8)
            self.assertEqual(train[0]["mos_zscore"], 77)
            with self.assertRaises(ValueError):
                prepare.score_to_five(77, 1, 5)
            thought = ("<think>Image Quality Summary:\nNoise in the sky.\n\n"
                       "Directions for Improvement:\nA clear sky.\n\n"
                       "Issues to Avoid:\nVisible grain in the sky.\n\n"
                       "4) **Decision & Rationale:**\nI need a crop, rating 4.9.</think>"
                       '<answer>{"tool":"crop","rating":4.9}</answer>')
            record = {"images": ["koniq/images/a.jpg", "koniq/crops/crop.png"],
                      "messages": [{"role": "user", "content": "<image> crop?"},
                                   {"role": "assistant", "content": thought},
                                   {"role": "user", "content": "<image>"},
                                   {"role": "assistant", "content": "<think>LATER CROP</think>"}]}
            heldout = {**record, "images": ["koniq/images/b.jpg"]}
            annotation = root / "gr.json"
            annotation.write_text(json.dumps([record, record, heldout]))
            output = root / "joined.jsonl"
            prepare.prepare_gr(argparse.Namespace(train_manifest=train_path, gr_json=annotation, out=output))
            joined = read_manifest(output)
            self.assertEqual(len(joined), 1)
            self.assertIn("<answer>3.80</answer>", joined[0]["response"])
            self.assertNotIn("LATER CROP", joined[0]["rationale"])
            self.assertNotIn("Decision", joined[0]["rationale"])
            self.assertNotIn("4.9", joined[0]["response"])

    def test_gr_first_thought_cuts_single_line_decision(self):
        # Real GR-IQA records can put every section on one line with no newline before the decision.
        thought = ("<think>Image Quality Summary: Grain in the sky.Directions for Improvement: A clear sky."
                   "Issues to Avoid: Visible grain.Decision & Rationale: I will crop, rating 3.65.</think>"
                   '<answer>{"bbox_2d": [0.1, 0.2, 0.3, 0.4], "rating": 3.65, "tool": "crop"}</answer>')
        record = {"images": ["koniq/images/c.jpg"],
                  "messages": [{"role": "user", "content": "<image> rate?"},
                               {"role": "assistant", "content": thought}]}
        name, rationale = prepare.first_thought(record)
        self.assertEqual(name, "c.jpg")
        self.assertIn("Issues to Avoid", rationale)
        self.assertNotIn("Decision", rationale)
        self.assertNotIn("crop", rationale)

    def test_kadid_direction_and_reference_group_leakage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            labels = root / "dmos.csv"
            labels.write_text("dist_img,dmos\nI01_01_01.png,4.9\nI01_01_05.png,1.2\n")
            output = root / "kadid.jsonl"
            prepare.prepare_kadid(argparse.Namespace(
                labels=labels, image_column="dist_img", mos_column="dmos",
                image_prefix="kadid/images", out=output))
            rows = read_manifest(output)
            self.assertAlmostEqual(rows[0]["score"], 4.9)
            self.assertGreater(rows[0]["score"], rows[1]["score"])
            self.assertEqual(rows[0]["content_id"], rows[1]["content_id"])
            rows[1]["split"] = "train"
            write_manifest(output, rows)
            with self.assertRaisesRegex(ValueError, "content leaks"):
                audit_manifests([output])

    def test_dataset_preserves_pixels_and_rejects_unsafe_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image = Image.fromarray(np.arange(12 * 15 * 3, dtype=np.uint8).reshape(12, 15, 3))
            image.save(root / "a.png")
            row = {"id": "one", "dataset": "fixture", "image": "a.png",
                   "content_id": "a", "split": "train", "score": 4.0, "rationale": "Clean."}
            path = root / "manifest.jsonl"
            write_manifest(path, [row])
            dataset = IQAManifestDataset(path, root, require_rationale=True)
            actual = dataset[0]["pil_image"]
            np.testing.assert_array_equal(np.asarray(actual), np.asarray(image))
            row["image"] = "../a.png"
            write_manifest(path, [row])
            with self.assertRaisesRegex(ValueError, "relative"):
                read_manifest(path)

if __name__ == "__main__":
    unittest.main()
