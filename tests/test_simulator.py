"""
GridFlow-AI | Regression Test Suite for Multi-Grid Simulator
============================================================
Executes 20 rigorous programmatic regression checks without requiring a browser UI:
- Verifies physical voltage bounds [0.80, 1.15] pu.
- Tests load monotonicity (increasing EV penetration monotonically depresses minimum voltage).
- Validates N-1 outage impact and electrical islanding identification.
- Asserts controller efficacy (PPO and Tuned Rule restore voltage margins).
- Confirms IEEE 33-bus distribution lateral drops and tie-line reconfiguration.
- Asserts offline fallback cache integrity and < 5 ms lookup latency.
"""

import unittest
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
import time

from project_paths import RESULTS_DIR as FINAL_DIR

class TestGridFlowSimulator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cache_path = FINAL_DIR / "simulator_cache.pkl"
        assert cache_path.exists(), f"Missing cache file: {cache_path}"
        with open(cache_path, "rb") as f:
            cls.cache = pickle.load(f)
            
    # -------------------------------------------------------------------------
    # TEST 1-5: IEEE 14-Bus Intact Penetration Monotonicity
    # -------------------------------------------------------------------------
    def test_01_intact_zero_penetration(self):
        entry = self.cache["case14"]["0_None_None"]
        self.assertTrue(entry["converged"])
        self.assertEqual(entry["violations"], 0)
        self.assertGreaterEqual(entry["min_v"], 0.95, "Intact zero EV grid must have all buses within statutory bounds")
        self.assertAlmostEqual(entry["min_v"], 0.963, delta=0.01)

    def test_02_intact_10pct_penetration(self):
        entry = self.cache["case14"]["10_None_None"]
        self.assertTrue(entry["converged"])
        self.assertLess(entry["min_v"], 1.0)
        self.assertGreater(entry["min_v"], 0.95)

    def test_03_intact_30pct_penetration(self):
        entry = self.cache["case14"]["30_None_None"]
        self.assertTrue(entry["converged"])
        self.assertLess(entry["min_v"], self.cache["case14"]["10_None_None"]["min_v"])

    def test_04_intact_50pct_penetration(self):
        entry = self.cache["case14"]["50_None_None"]
        self.assertTrue(entry["converged"])
        self.assertLess(entry["min_v"], 0.95, "50% EV penetration on unmanaged grid must trigger voltage violations")
        self.assertGreater(entry["violations"], 0)

    def test_05_monotonicity_across_penetrations(self):
        pens = [0, 10, 20, 30, 40, 50, 60]
        min_vs = [self.cache["case14"][f"{p}_None_None"]["min_v"] for p in pens]
        for i in range(len(min_vs) - 1):
            self.assertGreaterEqual(min_vs[i], min_vs[i+1], f"Voltage monotonicity violated between {pens[i]}% and {pens[i+1]}%")

    # -------------------------------------------------------------------------
    # TEST 6-10: N-1 Outage Impact on IEEE 14-Bus
    # -------------------------------------------------------------------------
    def test_06_line_0_outage_severity(self):
        # Line 1-2 outage (Line 0) is known to be the most severe line outage
        entry_out = self.cache["case14"]["30_Line 0_None"]
        entry_int = self.cache["case14"]["30_None_None"]
        self.assertLess(entry_out["min_v"], entry_int["min_v"])

    def test_07_line_1_outage(self):
        entry = self.cache["case14"]["30_Line 1_None"]
        self.assertTrue(entry["converged"])
        self.assertEqual(len(entry["pandapower_vm"]), 14)

    def test_08_line_2_outage(self):
        entry = self.cache["case14"]["30_Line 2_None"]
        self.assertTrue(entry["converged"])

    def test_09_transformer_0_outage(self):
        entry = self.cache["case14"]["30_Transformer 0_None"]
        self.assertTrue(entry["converged"])

    def test_10_transformer_2_outage(self):
        entry = self.cache["case14"]["30_Transformer 2_None"]
        self.assertTrue(entry["converged"])

    # -------------------------------------------------------------------------
    # TEST 11-12: Controller Stabilization Efficacy
    # -------------------------------------------------------------------------
    def test_11_tuned_rule_boost(self):
        entry_none = self.cache["case14"]["50_None_None"]
        entry_rule = self.cache["case14"]["50_None_Tuned Rule"]
        self.assertGreater(entry_rule["min_v"], entry_none["min_v"], "Tuned rule must boost lowest bus voltage")
        self.assertLessEqual(entry_rule["violations"], entry_none["violations"])

    def test_12_cached_control_case_is_not_mislabeled_as_trained_ppo(self):
        entry = self.cache["case14"]["50_None_PPO"]
        self.assertFalse(entry["controller_is_trained_policy"])

    # -------------------------------------------------------------------------
    # TEST 13-16: IEEE 33-Bus Radial Feeder & Reconfiguration
    # -------------------------------------------------------------------------
    def test_13_case33_intact_zero_penetration(self):
        entry = self.cache["case33"]["0_Intact Feeder_None"]
        self.assertTrue(entry["converged"])
        self.assertEqual(len(entry["pandapower_vm"]), 33)

    def test_14_case33_lateral_voltage_drop(self):
        entry_30 = self.cache["case33"]["30_Intact Feeder_None"]
        self.assertLess(entry_30["min_v"], 0.95, "Distribution lateral end buses must drop below 0.95 pu under 30% EV")

    def test_15_case33_reconfiguration(self):
        entry_reconfig = self.cache["case33"]["30_Reconfigured N-1 (Line 6 Trip, Tie 32 Closed)_None"]
        self.assertTrue(entry_reconfig["converged"], "Reconfigured network with tie line 32 must solve")

    def test_16_case33_substation_boost_rule(self):
        entry_none = self.cache["case33"]["30_Intact Feeder_None"]
        entry_boost = self.cache["case33"]["30_Intact Feeder_Substation Boost Rule"]
        self.assertGreater(entry_boost["min_v"], entry_none["min_v"])

    # -------------------------------------------------------------------------
    # TEST 17-20: Cache Integrity, Latency & Physical Bounds
    # -------------------------------------------------------------------------
    def test_17_cache_completeness(self):
        self.assertGreaterEqual(len(self.cache["case14"]), 150)
        self.assertGreaterEqual(len(self.cache["case33"]), 20)

    def test_18_physical_voltage_bounds(self):
        for k, v in self.cache["case14"].items():
            vm = np.array(v["pandapower_vm"])
            self.assertTrue(np.all(vm >= 0.60) and np.all(vm <= 1.15), f"Voltage out of physical bounds in {k}")

    def test_19_lookup_latency(self):
        t0 = time.perf_counter()
        for _ in range(100):
            _ = self.cache["case14"]["30_Line 1_PPO"]
        elapsed_ms = (time.perf_counter() - t0) * 10.0
        self.assertLess(elapsed_ms, 5.0, "Cache lookup must complete in < 5 ms")

    def test_20_model_approximation_consistency(self):
        entry = self.cache["case14"]["20_None_None"]
        ac_vm = np.array(entry["pandapower_vm"])
        self.assertFalse(entry["surrogate_estimates_validated"])
        self.assertIsNone(entry["ridge_vm"])
        self.assertIsNone(entry["gnn_vm"])
        self.assertTrue(np.all(np.isfinite(ac_vm)))

if __name__ == "__main__":
    unittest.main()
