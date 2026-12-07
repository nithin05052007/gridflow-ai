import unittest
import numpy as np
from gridflow_evaluation.metrics import classification_metrics, voltage_metrics


class TestEvaluationMetrics(unittest.TestCase):
    def test_confusion_counts_and_undefined_ratios(self):
        r = classification_metrics(
            [True, True, False, False], [True, False, True, False]
        )
        self.assertEqual([r[k] for k in ("tp", "fp", "fn", "tn")], [1, 1, 1, 1])
        self.assertEqual(r["precision"], 0.5)
        self.assertIsNone(classification_metrics([False], [False])["recall"])
        self.assertIsNone(classification_metrics([True], [False])["precision"])

    def test_boundaries_and_snapshot_aggregation(self):
        y = np.array([[0.95, 1.05], [0.94, 1.0], [1.0, 1.06]])
        p = np.array([[0.95, 1.05], [0.96, 1.0], [0.94, 1.06]])
        r = voltage_metrics(y, p)
        self.assertEqual(r["snapshot_violation"]["tp"], 1)
        self.assertEqual(r["snapshot_violation"]["fn"], 1)
        self.assertEqual(r["bus_violation"]["fp"], 1)
        self.assertAlmostEqual(r["max_abs_error_pu"], 0.06)

    def test_nonfinite_and_shape_rejected(self):
        for y, p in [([[float("nan")]], [[1.0]]), ([[1.0]], [[1.0, 2.0]]), ([], [])]:
            with self.assertRaises(ValueError):
                voltage_metrics(y, p)

    def test_constant_target_r2_is_undefined(self):
        r = voltage_metrics(np.ones((2, 2)), np.ones((2, 2)))
        self.assertIsNone(r["pooled_r2"])
        self.assertIsNone(r["mean_variable_bus_r2"])
        self.assertEqual(r["rmse_pu"], 0.0)
