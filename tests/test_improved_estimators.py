"""Check saved research predictions against the actual inference path."""
import unittest
from pathlib import Path
import joblib
import numpy as np
from pydantic import ValidationError
import api_server
from hybrid_voltage_estimator import HybridVoltageEstimator

RUN = Path(__file__).resolve().parents[1] / "results/runs/state-estimation-optimization-20261028"


@unittest.skipUnless((RUN / "scenario_cache.joblib").exists(), "Improvement run artifacts required")
class TestImprovedEstimators(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.estimator = HybridVoltageEstimator(RUN)
        cls.data = joblib.load(RUN / "scenario_cache.joblib")

    def test_export_matches_research_predictions_on_every_heldout_topology(self):
        for code, rows in self.data["test_outages"].items():
            expected = np.load(RUN / "evidence" / f"outage_{code}_predictions.npz")["hybrid"]
            for index in (0, len(rows) // 2, len(rows) - 1):
                x = rows[index][0]
                actual = self.estimator.predict(x[:14], x[14:], code)
                np.testing.assert_allclose(actual, expected[index], atol=2e-6, rtol=0)

    def test_intact_routing_matches_saved_ridge(self):
        x = self.data["test_intact"][0][0]
        expected = np.load(RUN / "evidence/intact_predictions.npz")["ridge"][0]
        np.testing.assert_allclose(self.estimator.predict(x[:14], x[14:]), expected, atol=2e-6, rtol=0)

    def test_islanded_case_is_rejected(self):
        x = self.data["test_intact"][0][0]
        with self.assertRaises(ValueError):
            self.estimator.predict(x[:14], x[14:], 18)

    def test_nonfinite_and_wrong_length_loads_are_rejected(self):
        with self.assertRaises(ValidationError):
            api_server.BusLoadPredictionRequest(p_mw=[0.0] * 13, q_mvar=[0.0] * 14)
        with self.assertRaises(ValidationError):
            api_server.BusLoadPredictionRequest(p_mw=[float("nan")] * 14, q_mvar=[0.0] * 14)

    def test_live_api_reports_model_inference(self):
        x = self.data["test_outages"][8][0][0]
        request = api_server.BusLoadPredictionRequest(p_mw=x[:14].tolist(), q_mvar=x[14:].tolist(), outage_code=8, model="hybrid")
        result = api_server.predict_voltage(request)
        np.testing.assert_allclose(result["bus_voltages_pu"], self.estimator.predict(x[:14], x[14:], 8), atol=2e-6)
        self.assertIn("live learned-model inference", result["result_source"])
        self.assertIn("GNN", result["model_used"])

    def test_mlp_api_matches_saved_evaluation(self):
        for code, rows in [(None, self.data["test_intact"]), *self.data["test_outages"].items()]:
            x = rows[0][0]
            request = api_server.BusLoadPredictionRequest(p_mw=x[:14].tolist(), q_mvar=x[14:].tolist(), outage_code=code, model="mlp")
            response = api_server.predict_voltage(request)
            expected = np.load(RUN / "evidence" / f"mlp_{code}_predictions.npz")["prediction"][0]
            np.testing.assert_allclose(response["bus_voltages_pu"], expected, atol=2e-6, rtol=0)
            self.assertIn("MLP", response["model_used"])


if __name__ == "__main__":
    unittest.main()
