import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "project5_live_training_dashboard"))

from training import build_model, evaluate_model, load_hospital_data, train_one_epoch


class Project5Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_hospital_data()

    def test_split_sizes_and_binary_target(self):
        self.assertEqual(len(self.data.y_train), 398)
        self.assertEqual(len(self.data.y_valid), 85)
        self.assertEqual(len(self.data.y_test), 86)
        self.assertEqual(set(self.data.y_train), {0, 1})
        self.assertEqual(set(self.data.y_test), {0, 1})

    def test_scaler_uses_training_statistics(self):
        np.testing.assert_allclose(self.data.X_train.mean(axis=0), 0, atol=1e-12)
        np.testing.assert_allclose(self.data.X_train.std(axis=0), 1, atol=1e-12)

    def test_epochs_are_cumulative(self):
        model = build_model("8", "relu", 0.001, 0.001, 42)
        rows = [train_one_epoch(model, self.data, epoch) for epoch in range(1, 4)]
        self.assertEqual([row["epoch"] for row in rows], [1, 2, 3])
        self.assertTrue(all(0 <= row["validation_accuracy"] <= 1 for row in rows))

    def test_evaluation_returns_expected_metrics(self):
        model = build_model("8", "relu", 0.001, 0.001, 42)
        for epoch in range(1, 4):
            train_one_epoch(model, self.data, epoch)
        results = evaluate_model(model, self.data)
        self.assertEqual(set(results), {"accuracy", "roc_auc", "test_loss", "confusion_matrix"})
        self.assertEqual(results["confusion_matrix"].shape, (2, 2))
        self.assertEqual(int(results["confusion_matrix"].sum()), 86)


class Project1Tests(unittest.TestCase):
    def test_outputs_exist_and_are_consistent(self):
        output = ROOT / "project1_little_data_big_model" / "outputs"
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["train_rows"], 1437)
        self.assertEqual(summary["test_rows"], 360)
        self.assertGreaterEqual(summary["untouched_test_accuracy"], 0.9)
        self.assertTrue((output / "curves.png").is_file())
        self.assertTrue((output / "learning_curve_results.csv").is_file())


if __name__ == "__main__":
    unittest.main()
