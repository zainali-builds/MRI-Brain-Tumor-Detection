"""Tests: run from project root with  python -m unittest discover -s tests -v"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dataset_utils import map_folder_name  # noqa: E402
from model_utils import (CLASSES, binary_from_probs, gradcam_overlay,  # noqa: E402
                         load_model, predict_image, preprocess_image)


class TestFilesExist(unittest.TestCase):
    def test_required_files(self):
        for rel in ["app.py", "predict.py", "model_utils.py", "train.py",
                    "evaluate.py", "prepare_dataset.py", "requirements.txt",
                    "run_windows.bat", "README.md",
                    "models/mri_mobilenetv2_best.keras",
                    "samples/sample_glioma.jpg", "samples/sample_meningioma.jpg",
                    "samples/sample_notumor.jpg", "samples/sample_pituitary.jpg",
                    "docs/Project_Proposal.pdf", "docs/DATASET_NOTE.md",
                    "data/README.md"]:
            self.assertTrue((ROOT / rel).exists(), f"Missing: {rel}")


class TestBinaryLogic(unittest.TestCase):
    def test_class_order(self):
        self.assertEqual(CLASSES, ["glioma", "meningioma", "notumor", "pituitary"])

    def test_tumor_sum_rule(self):
        b = binary_from_probs([0.3, 0.3, 0.1, 0.3])
        self.assertEqual(b["label"], "Tumor")
        self.assertAlmostEqual(b["tumor_prob"], 0.9)
        self.assertAlmostEqual(b["no_tumor_prob"], 0.1)

    def test_no_tumor_rule(self):
        b = binary_from_probs([0.05, 0.05, 0.85, 0.05])
        self.assertEqual(b["label"], "No Tumor")
        self.assertAlmostEqual(b["confidence"], 0.85)


class TestDatasetMapping(unittest.TestCase):
    def test_layout_a(self):
        self.assertEqual(map_folder_name("glioma"), "glioma")
        self.assertEqual(map_folder_name("notumor"), "notumor")

    def test_braindx10_layout(self):
        self.assertEqual(map_folder_name("BT Glioma"), "glioma")
        self.assertEqual(map_folder_name("BT Meningioma"), "meningioma")
        self.assertEqual(map_folder_name("BT Pituitary"), "pituitary")
        self.assertEqual(map_folder_name("Normal"), "notumor")
        self.assertEqual(map_folder_name("Brain Stroke"), "ignored")
        self.assertEqual(map_folder_name("Parkinson"), "ignored")


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_model()

    def test_preprocess_shape(self):
        arr = preprocess_image(ROOT / "samples" / "sample_glioma.jpg")
        self.assertEqual(arr.shape, (1, 224, 224, 3))

    def test_sample_predictions(self):
        expected = {"sample_glioma.jpg": "Tumor",
                    "sample_meningioma.jpg": "Tumor",
                    "sample_pituitary.jpg": "Tumor",
                    "sample_notumor.jpg": "No Tumor"}
        for fname, label in expected.items():
            result = predict_image(ROOT / "samples" / fname)
            self.assertEqual(result["result"], label,
                             f"{fname}: got {result}")
            total = sum(result["probabilities_percent"].values())
            self.assertAlmostEqual(total, 100.0, delta=0.1)

    def test_gradcam_returns_image(self):
        overlay, heatmap = gradcam_overlay(ROOT / "samples" / "sample_glioma.jpg")
        self.assertIsNotNone(overlay)
        self.assertEqual(overlay.size, (224, 224))
        self.assertIsNotNone(heatmap)


if __name__ == "__main__":
    unittest.main()
