"""Contract tests for the real GridFlow API behavior."""

import unittest
from pydantic import ValidationError

import api_server


class TestApiContract(unittest.TestCase):
    def test_health_reports_loaded_artifacts(self):
        result = api_server.health()
        self.assertIn("ppo_policy_loaded", result)

    def test_estimator_identifies_cached_ac_source(self):
        result = api_server.estimate_voltage(api_server.VoltageEstimationRequest(network="case14", ev_penetration_pct=30))
        self.assertEqual(result.result_source, "precomputed scenario; this endpoint did not run GATv2 inference")
        self.assertEqual(len(result.bus_voltages_pu), 14)
        self.assertGreaterEqual(result.lookup_time_ms, 0.0)

    def test_estimator_does_not_silently_substitute_another_outage(self):
        request = api_server.VoltageEstimationRequest(network="case14", ev_penetration_pct=30, outage_branch="not-a-branch")
        with self.assertRaises(api_server.HTTPException) as raised:
            api_server.estimate_voltage(request)
        self.assertEqual(raised.exception.status_code, 404)

    def test_control_endpoint_returns_a_trained_policy_action_or_clear_unavailable(self):
        request = api_server.VoltageControlRequest(bus_voltages_pu=[0.96] * 14, ev_load_mw=10.0)
        if api_server.ppo_model is None:
            with self.assertRaises(api_server.HTTPException) as raised:
                api_server.control_voltage(request)
            self.assertEqual(raised.exception.status_code, 503)
            return
        result = api_server.control_voltage(request)
        self.assertEqual(result.policy_source, "ppo_voltage_controller.zip")
        self.assertTrue(result.advisory_only)
        self.assertEqual(len(result.generator_voltage_trims_pu), 4)

    def test_control_rejects_wrong_voltage_vector_size(self):
        with self.assertRaises(ValidationError):
            api_server.VoltageControlRequest(bus_voltages_pu=[0.96] * 13, ev_load_mw=10.0)


if __name__ == "__main__":
    unittest.main()
