"""Check correspondence between test paths, group labels and archived counts."""

import unittest

import numpy as np
import pandas as pd

from config import CLASS_NAMES
from scripts.replay_cnn import compare_counts, compare_metrics
from visusalizatio.visualizer import prediction_table


class ReplayTests(unittest.TestCase):
    def test_matrix_axes_and_differences(self):
        counts = np.eye(len(CLASS_NAMES), dtype=int)
        reference = pd.DataFrame(counts.copy(), index=CLASS_NAMES, columns=CLASS_NAMES)
        self.assertTrue(compare_counts(counts, reference)["identical"])
        counts[1, 1], counts[1, 2] = 0, 1
        comparison = compare_counts(counts, reference)
        self.assertFalse(comparison["identical"])
        self.assertEqual(comparison["max_abs_count_error"], 1)
        self.assertEqual(len(comparison["differences"]), 2)
        self.assertEqual(comparison["differences"][1]["predicted"], CLASS_NAMES[2])
        for wrong in (reference.iloc[::-1], reference.iloc[:, ::-1]):
            with self.assertRaisesRegex(ValueError, "axes"):
                compare_counts(counts, wrong)
        with self.assertRaisesRegex(ValueError, "integer"):
            compare_counts(counts, reference * 0.5)

    def test_equal_accuracy_does_not_prove_macro_metrics_agree(self):
        labels = list(range(len(CLASS_NAMES)))
        reference = pd.DataFrame([{
            "Backbone": "resnet18", "ConvKernel": "device",
            "Accuracy": 1.0, "Precision": 1.0, "Recall": 1.0, "F1": 1.0,
        }])
        args = (labels, labels, reference, "resnet18", "device")
        self.assertTrue(compare_metrics(*args)["agree_at_1e-12"])
        reference.loc[0, "F1"] = 0.999
        self.assertFalse(compare_metrics(*args)["agree_at_1e-12"])

    def test_predictions_distinguish_both_laplacian_input_paths(self):
        paths = ["a/a.tif", "b/b.tif"]
        for mode, kernel, group in (
            ("area_averaged", "laplacian", "conventional"),
            ("raw", "laplacian", "direct_laplacian"),
            ("raw", "device", "OECK"),
        ):
            rows = prediction_table(paths, [0, 1], [1, 1], "resnet18", kernel, mode, ("a", "b"))
            self.assertEqual(rows["sample"].tolist(), paths)
            self.assertEqual(rows["predicted_class"].tolist(), ["b", "b"])
            self.assertEqual(set(rows["group"]), {group})
        for invalid in (paths[:1], paths[:1] * 2):
            with self.assertRaisesRegex(ValueError, "one test sample"):
                prediction_table(invalid, [0, 1], [1, 1], "resnet18", "device", "raw")
