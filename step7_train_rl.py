"""
GridFlow-AI  |  Phase 9: Reinforcement Learning Voltage Controller
===================================================================
Plain Analogy:
  Imagine a substation operator sitting in front of a console.
  When an EV charging surge hits and pulls voltage down below 0.95 pu,
  the operator can turn knobs (inject reactive power Q from generators
  or curtail/throttle a fraction of EV charging load) to bring the
  voltage back into the safe [0.95, 1.05] pu band.

What this script does:
  1. Implements a Gymnasium environment wrapping the IEEE 14-bus system.
     - State: Current bus voltages (14-dim) and total EV demand.
     - Action: Continuous reactive power setpoint adjustments [-10, +10] MVAr
               and EV curtailment fraction [0.0 to 0.3].
     - Reward: Penalizes voltage violations outside [0.95, 1.05] pu and control effort.
  2. Compares 3 strategies on held-out test episodes:
     - Baseline A: No Control (passive grid response)
     - Baseline B: Rule-based Heuristic (boost Q when V < 0.96)
     - RL Agent: Trained PPO policy (Proximal Policy Optimization)
  3. Records violation count, mean voltage deviation, and control cost.
  4. Saves comparison metrics to results/rl_controller_results.csv.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
import pandapower as pp
import pickle
from pathlib import Path
from copy import deepcopy
from stable_baselines3 import PPO

# ── Paths & Setup ─────────────────────────────────────────────────────────────
from project_paths import BASE_DIR, GRID_DIR, MODEL_DIR
RESULTS_DIR = Path(__import__("os").environ.get("GRIDFLOW_RESULTS_DIR", BASE_DIR / "results" / "final")).resolve()
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

with open(GRID_DIR / "net_case14.pkl", "rb") as f:
    net_template = pickle.load(f)

net_template.ext_grid["vm_pu"] = 1.0
net_template.gen["vm_pu"] = 1.0

# Load test set timestamps from 50pct scenario
res_df = pd.read_parquet(GRID_DIR / "grid_results_50pct.parquet")
sc_df  = pd.read_parquet(GRID_DIR / "scenarios_input.parquet")
sc_50  = sc_df[sc_df["scenario"] == "50pct"]

ts_dt = pd.to_datetime(res_df.index)
train_timestamps = res_df.index[ts_dt.year <= 2019]
test_mask = (ts_dt.year == 2020) & (ts_dt.month >= 4)
test_timestamps = res_df.index[test_mask]
validation_timestamps = res_df.index[(ts_dt.year == 2020) & (ts_dt.month <= 3)]

# Pre-aggregate loads for fast lookups
bus_pq_by_ts = {}
for ts in res_df.index:
    sub = sc_50.loc[ts] if ts in sc_50.index else None
    if sub is not None:
        pq = {}
        for _, row in sub.iterrows():
            pq[int(row["bus_id"])] = (float(row["p_mw"]), float(row["q_mvar"]), float(row["ev_mw"]))
        bus_pq_by_ts[ts] = pq

SITE_BUS_MAP = {
    "California_Garage_01": 3,
    "California_Garage_02": 4,
    "N_Wilson_Garage_01": 8,
    "Arroyo_Garage_01": 9,
    "S_Wilson_Garage_01": 11,
    "LIGO_01": 12,
    "Parking_Lot_01": 13,
}
BUS_IDS = list(SITE_BUS_MAP.values())
bus_load_idx = {}
for b in BUS_IDS:
    bus_load_idx[b] = int(net_template.load[net_template.load["bus"] == b].index[0])

BASELINE_OBSERVATION_CACHE = {}

# ── 1. Define Grid Control Environment ─────────────────────────────────────────
class GridVoltageEnv(gym.Env):
    def __init__(self, timestamps, max_steps=20):
        super().__init__()
        self.timestamps = list(timestamps)
        self.max_steps = max_steps
        self.current_step = 0
        self.current_ts = None
        self.start_index = 0
        self.net = deepcopy(net_template)

        # Four symmetric generator voltage trims and one nonnegative curtailment
        # command. SB3 scales each action dimension to its declared bounds.
        self.action_space = spaces.Box(
            low=np.array([-1, -1, -1, -1, 0], dtype=np.float32),
            high=np.ones(5, dtype=np.float32), dtype=np.float32,
        )

        # Observation: 14 bus voltages + total EV demand MW
        self.observation_space = spaces.Box(low=0.5, high=1.5, shape=(15,), dtype=np.float32)

    def _baseline_observation(self, timestamp):
        """Cache the uncontrolled AC state for a timestamp (shared across envs)."""
        if timestamp not in BASELINE_OBSERVATION_CACHE:
            base_net = deepcopy(net_template)
            loads = bus_pq_by_ts.get(timestamp, {})
            for bus, (p_total, q_total, _ev_mw) in loads.items():
                idx = bus_load_idx[bus]
                base_net.load.at[idx, "p_mw"] = p_total
                base_net.load.at[idx, "q_mvar"] = q_total
            pp.runpp(base_net, numba=True, verbose=False)
            vm = base_net.res_bus["vm_pu"].values.astype(np.float32)
            total_ev = sum(values[2] for values in loads.values()) if loads else 0.0
            BASELINE_OBSERVATION_CACHE[timestamp] = np.append(vm, total_ev / 100.0).astype(np.float32)
        return BASELINE_OBSERVATION_CACHE[timestamp].copy()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        max_start = max(1, len(self.timestamps) - self.max_steps)
        self.start_index = int(self.np_random.integers(0, max_start))
        self.current_ts = self.timestamps[self.start_index]
        self.net = deepcopy(net_template)
        return self._baseline_observation(self.current_ts), {}

    def _apply_timestep_loads(self, timestamp, curtail_fraction):
        """Update existing mapped loads using base + current EV power exactly once."""
        loads = bus_pq_by_ts.get(timestamp, {})
        for bus, (p_total, q_total, ev_mw) in loads.items():
            base_p = p_total - ev_mw
            base_q = q_total - ev_mw * 0.3287
            idx = bus_load_idx[bus]
            self.net.load.at[idx, "p_mw"] = max(0.0, base_p + ev_mw * (1.0 - curtail_fraction))
            self.net.load.at[idx, "q_mvar"] = base_q + ev_mw * 0.3287 * (1.0 - curtail_fraction)
        return loads

    def step(self, action):
        # The action is applied to the exact timestep represented by the
        # observation. Only after scoring it do we advance to the next state.
        ts_index = min(self.start_index + self.current_step, len(self.timestamps) - 1)
        self.current_ts = self.timestamps[ts_index]
        loads = bus_pq_by_ts.get(self.current_ts, {})
        vm_adjust = action[:4] * 0.02  # Adjust voltage setpoints by up to +/- 0.02 pu
        curtail = float(np.clip(action[4], 0.0, 1.0) * 0.30)

        # Apply vm_pu setpoint adjustments to generators
        for i, vm_delta in enumerate(vm_adjust):
            self.net.gen.at[i, "vm_pu"] = float(np.clip(net_template.gen.at[i, "vm_pu"] + vm_delta, 0.95, 1.05))

        # Move to this interval's loads and curtail EV demand only.
        loads = self._apply_timestep_loads(self.current_ts, float(curtail))

        try:
            pp.runpp(self.net, numba=True, verbose=False)
            vm = self.net.res_bus["vm_pu"].values.astype(np.float32)
        except Exception:
            vm = np.full(14, 0.90, dtype=np.float32)

        # Reward formulation: penalize violations below 0.95 or above 1.05
        pq_vm = vm[1:]
        under = np.maximum(0.0, 0.95 - pq_vm)
        over  = np.maximum(0.0, pq_vm - 1.05)
        violation_penalty = 100.0 * np.sum(under**2 + over**2)
        effort_penalty = 0.05 * np.sum(np.abs(action[:4])) + 2.0 * (curtail**2)
        reward = float(- (violation_penalty + effort_penalty))

        self.current_step += 1
        terminated = self.current_step >= self.max_steps
        total_ev = sum([loads[b][2] for b in loads]) if loads else 0.0
        violations = int(np.sum((pq_vm < 0.95) | (pq_vm > 1.05)))
        if not terminated:
            next_index = min(self.start_index + self.current_step, len(self.timestamps) - 1)
            self.current_ts = self.timestamps[next_index]
            obs = self._baseline_observation(self.current_ts)
        else:
            obs = np.append(vm, total_ev / 100.0).astype(np.float32)
        return obs, reward, terminated, False, {"violations": violations}

# ── 2. Train PPO candidates and select on validation only ─────────────────────
print("Training PPO candidates and selecting by the separate 2020-Q1 validation period...", flush=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
ppo_candidates = []
for seed in (42, 123, 456):
    env = GridVoltageEnv(train_timestamps)
    agent = PPO("MlpPolicy", env, n_steps=256, batch_size=64, gamma=0.95,
                learning_rate=3e-4, verbose=0, seed=seed)
    agent.learn(total_timesteps=6000)
    val_env = GridVoltageEnv(validation_timestamps, max_steps=10)
    val_violations, val_rewards = [], []
    for episode in range(30):
        obs, _ = val_env.reset(seed=1000 + episode)
        done, ep_reward, ep_violations = False, 0.0, 0
        while not done:
            action, _ = agent.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = val_env.step(action)
            ep_reward += reward
            ep_violations += info["violations"]
            done = terminated or truncated
        val_rewards.append(ep_reward)
        val_violations.append(ep_violations)
    score = float(np.mean(val_rewards))
    ppo_candidates.append((score, seed, agent))
    print(f"  seed={seed}: validation mean reward={score:.4f}, violations={sum(val_violations)}", flush=True)

# Choose the candidate with the best held-out validation reward; the final test
# period is not used for checkpoint selection.
best_score, best_seed, ppo_agent = max(ppo_candidates, key=lambda item: item[0])
pd.DataFrame([{"seed": seed, "validation_mean_reward": score,
               "selected": seed == best_seed}
              for score, seed, _ in ppo_candidates]).to_csv(
                  RESULTS_DIR / "ppo_seed_selection.csv", index=False)
ppo_agent.save(MODEL_DIR / "ppo_voltage_controller.zip")
print(f"Selected validation-best PPO seed {best_seed} and saved the controller.")

# ── 3. Evaluation against Baselines on Held-Out Test Scenarios ─────────────────
print("\nEvaluating No-Control, Rule-Based, and PPO on 50 test episodes...", flush=True)
eval_env = GridVoltageEnv(test_timestamps, max_steps=10)

def evaluate_policy(policy_type="none"):
    total_violations = 0
    total_rewards = []
    min_voltages = []

    for ep in range(50):
        obs, _ = eval_env.reset(seed=ep + 100)
        done = False
        ep_reward = 0.0
        while not done:
            if policy_type == "none":
                action = np.zeros(5, dtype=np.float32)
            elif policy_type == "heuristic":
                # Rule-based: If any bus < 0.96, inject +5 MVAr on all gens
                action = np.zeros(5, dtype=np.float32)
                if np.any(obs[:14] < 0.96):
                    action[:4] = 0.5  # +5 MVAr
            elif policy_type == "ppo":
                action, _ = ppo_agent.predict(obs, deterministic=True)

            obs, reward, terminated, truncated, info = eval_env.step(action)
            ep_reward += reward
            total_violations += info["violations"]
            min_voltages.append(float(np.min(obs[:14])))
            done = terminated or truncated
        total_rewards.append(ep_reward)

    return {
        "Policy": policy_type.upper(),
        "Total Violations": total_violations,
        "Mean Reward": np.mean(total_rewards),
        "Lowest Voltage": np.min(min_voltages),
    }

res_none = evaluate_policy("none")
res_heur = evaluate_policy("heuristic")
res_ppo  = evaluate_policy("ppo")

results_df = pd.DataFrame([res_none, res_heur, res_ppo])
print("\n" + "=" * 55)
print("  RL VOLTAGE CONTROLLER TEST BENCHMARK RESULTS")
print("=" * 55)
print(results_df.to_string(index=False))

results_df.to_csv(RESULTS_DIR / "rl_controller_results.csv", index=False)
print(f"\nSaved RL evaluation results -> {RESULTS_DIR / 'rl_controller_results.csv'}")
