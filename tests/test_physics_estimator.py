"""Numerical derivative, boundary, and saved-inference checks for outage models."""
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from physics_voltage_estimator import PhysicsHybridEstimator

RUN = Path(__file__).resolve().parents[1] / "results/runs/outage-physics-20261028"


@unittest.skipUnless((RUN / "models/physics_preprocessing.joblib").exists(), "Trained physics estimator required")
class TestPhysicsEstimator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.estimator = PhysicsHybridEstimator(RUN)

    def test_live_inference_matches_batched_benchmark(self):
        for code in (None, 0, 4, 8, 12, 15, 19):
            saved = np.load(RUN / "evidence" / f"predictions_{code}.npz")
            for index in (0, len(saved["loads"]) // 2, len(saved["loads"]) - 1):
                x = saved["loads"][index]
                actual = self.estimator.predict(x[:14], x[14:], code)
                np.testing.assert_allclose(actual, saved["physics_gnn"][index], atol=2e-6, rtol=0)

    def test_known_generator_and_reference_voltages_are_exact(self):
        for code in (None, 0, 19):
            saved = np.load(RUN / "evidence" / f"predictions_{code}.npz")
            x = saved["loads"][0]
            fixed = self.estimator.bundle["physics"].topology(code)["fixed"]
            np.testing.assert_array_equal(self.estimator.predict(x[:14], x[14:], code)[fixed], np.ones(fixed.sum()))

    def test_jacobian_agrees_with_finite_difference(self):
        rng = np.random.default_rng(84)
        for code in (None, 0, 19):
            t = self.estimator.bundle["physics"].topology(code)
            direction = rng.normal(size=len(t["inverse"]))
            eps = 1e-6
            injections = []
            for sign in (-1, 1):
                va, vm = t["va0"].copy(), t["vm0"].copy()
                va[t["nonref"]] += sign * eps * direction[:len(t["nonref"])]
                vm[t["pq"]] += sign * eps * direction[len(t["nonref"]):]
                v = vm * np.exp(1j * va)
                s = v * np.conj(t["ybus"] @ v)
                injections.append(np.r_[s.real[t["nonref"]], s.imag[t["pq"]]])
            finite_difference = (injections[1] - injections[0]) / (2 * eps)
            analytical = np.linalg.solve(t["inverse"], direction)
            np.testing.assert_allclose(finite_difference, analytical, atol=1e-7, rtol=1e-7)

    def test_inference_does_not_call_full_powerflow(self):
        x = np.load(RUN / "evidence/predictions_0.npz")["loads"][0]
        # Force construction from known network parameters as well as inference.
        physics = self.estimator.bundle["physics"]
        cached = physics.topologies.pop(0, None)
        try:
            with patch("pandapower.runpp", side_effect=AssertionError("Solver must not run in inference")):
                actual = self.estimator.predict(x[:14], x[14:], 0)
                self.assertTrue(np.isfinite(actual).all())
        finally:
            if cached is not None:
                physics.topologies[0] = cached

    def test_bad_inputs_and_islanded_topology_are_rejected(self):
        for code in (18, -1, 20):
            with self.assertRaises(ValueError):
                self.estimator.predict(np.zeros(14), np.zeros(14), code)
        with self.assertRaises(ValueError):
            self.estimator.predict(np.full(14, np.nan), np.zeros(14))

    def test_api_defaults_to_electrical_estimator(self):
        import api_server
        saved = np.load(RUN / "evidence/predictions_19.npz")
        x = saved["loads"][0]
        request = api_server.BusLoadPredictionRequest(p_mw=x[:14].tolist(), q_mvar=x[14:].tolist(), outage_code=19)
        result = api_server.predict_voltage(request)
        np.testing.assert_allclose(result["bus_voltages_pu"], saved["physics_gnn"][0], atol=2e-6, rtol=0)
        self.assertIn("Linear AC approximation", result["model_used"])


if __name__ == "__main__":
    unittest.main()
