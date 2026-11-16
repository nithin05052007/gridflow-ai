"""
GridFlow-AI | Real-Time Grid Dispatch REST API (FastAPI)
========================================================
Provides cached scenarios and academic surrogate inference:
1. POST /estimate_voltage: Exact lookup of a precomputed AC scenario.
2. POST /predict_voltage: Live electrical-approximation/GNN inference from bus loads.
2. POST /control_voltage: Real-time PPO generator trim & EV throttle setpoints.
3. GET /health: Health check and model registry status.

Run with:
  uvicorn api_server:app --host 0.0.0.0 --port 8000
"""

import pickle
import numpy as np
from pathlib import Path
from typing import List, Literal
from functools import lru_cache
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator
from stable_baselines3 import PPO

app = FastAPI(
    title="GridFlow-AI Real-Time Voltage Security API",
    description="AC scenario lookup, learned voltage estimation, and advisory RL actions",
    version="1.0.0"
)

from project_paths import BASE_DIR, RESULTS_DIR as FINAL_DIR, MODEL_DIR

# Load precomputed fallback cache
cache = None
cache_path = FINAL_DIR / "simulator_cache.pkl"
if cache_path.exists():
    with open(cache_path, "rb") as f:
        cache = pickle.load(f)

ppo_model = None
ppo_path = MODEL_DIR / "ppo_voltage_controller.zip"
if ppo_path.exists():
    try:
        ppo_model = PPO.load(str(ppo_path), device="cpu")
    except Exception:
        ppo_model = None

class VoltageEstimationRequest(BaseModel):
    network: Literal["case14", "case33"] = "case14"
    ev_penetration_pct: int = Field(default=30, ge=0, le=50)
    outage_branch: str = "None"
    control_mode: Literal["None", "Tuned Rule", "PPO"] = "None"

class VoltageEstimationResponse(BaseModel):
    converged: bool
    lowest_bus_voltage_pu: float
    violations_count: int
    bus_voltages_pu: List[float]
    lookup_time_ms: float
    model_used: str
    result_source: str

class VoltageControlRequest(BaseModel):
    bus_voltages_pu: List[float] = Field(min_length=14, max_length=14)
    ev_load_mw: float = Field(ge=0.0, le=1000.0)

    @field_validator("bus_voltages_pu")
    @classmethod
    def validate_voltages(cls, values):
        if any(not np.isfinite(v) or v < 0.0 or v > 2.0 for v in values):
            raise ValueError("Bus voltages must be finite values between 0 and 2 pu")
        return values

class VoltageControlResponse(BaseModel):
    generator_voltage_trims_pu: List[float]
    ev_curtailment_factor: float
    status: str
    policy_source: str
    advisory_only: bool = True


class BusLoadPredictionRequest(BaseModel):
    model: Literal["physics", "hybrid", "mlp"] = "physics"
    p_mw: List[float] = Field(min_length=14, max_length=14, description="Total active loads in IEEE bus order 1 through 14")
    q_mvar: List[float] = Field(min_length=14, max_length=14, description="Total reactive loads in IEEE bus order 1 through 14")
    outage_code: int | None = Field(default=None, ge=0, le=19, description="None for intact; 0-14 for lines, 15-19 for transformers")

    @field_validator("p_mw", "q_mvar")
    @classmethod
    def finite_loads(cls, values):
        if not np.isfinite(values).all():
            raise ValueError("Load inputs must be finite")
        return values


@lru_cache(maxsize=1)
def get_hybrid_estimator():
    from hybrid_voltage_estimator import HybridVoltageEstimator
    return HybridVoltageEstimator()


@lru_cache(maxsize=1)
def get_mlp_estimator():
    from voltage_mlp import MLPVoltageEstimator
    return MLPVoltageEstimator()


@lru_cache(maxsize=1)
def get_physics_estimator():
    from physics_voltage_estimator import PhysicsHybridEstimator
    return PhysicsHybridEstimator()


@app.post("/predict_voltage")
def predict_voltage(req: BusLoadPredictionRequest):
    """Predict for the fixed IEEE 14-bus case and nominal generator setpoints."""
    import time
    try:
        estimator = {"physics": get_physics_estimator, "hybrid": get_hybrid_estimator,
                     "mlp": get_mlp_estimator}[req.model]()
    except (FileNotFoundError, OSError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail="Selected model artifacts are unavailable") from exc
    started = time.perf_counter()
    try:
        vm = estimator.predict(req.p_mw, req.q_mvar, req.outage_code)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "bus_voltages_pu": vm.tolist(),
        "lowest_bus_voltage_pu": float(np.min(vm)),
        "predicted_voltage_limit_violations": int(np.sum((vm < 0.95) | (vm > 1.05))),
        "inference_time_ms": (time.perf_counter() - started) * 1000,
        "model_used": ("Linear AC approximation + three-seed residual GNN" if req.model == "physics" else
                       "Scaled three-seed MLP" if req.model == "mlp" else
                       "Ridge" if req.outage_code is None else "Ridge + three-seed residual GNN"),
        "result_source": "live learned-model inference; AC convergence was not checked",
        "validated_scope": "IEEE 14-bus, fixed nominal generator setpoints, 50pct scenario load distribution",
    }

@app.get("/")
def root():
    return {
        "service": "GridFlow-AI Voltage Security Engine",
        "status": "Online",
        "documentation": "/docs"
    }

@app.get("/health")
def health():
    return {
        "status": "ready" if cache is not None else "degraded",
        "cache_loaded": cache is not None,
        "ppo_policy_loaded": ppo_model is not None,
        "control_actions_are_advisory": True,
        "supported_networks": ["case14", "case33"]
    }

@app.post("/estimate_voltage", response_model=VoltageEstimationResponse)
def estimate_voltage(req: VoltageEstimationRequest):
    import time
    t0 = time.perf_counter()
    
    net_key = req.network
    p = req.ev_penetration_pct
    out = req.outage_branch
    ctrl = req.control_mode
    
    lookup_key = f"{p}_{out}_{ctrl}"
    sub_dict = cache.get(net_key, {}) if cache else {}
    
    entry = sub_dict.get(lookup_key, None)
    if entry is None:
        raise HTTPException(status_code=404, detail="No exact precomputed scenario exists for this request")

    vm = entry["pandapower_vm"]
    conv = bool(entry["converged"])
        
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    min_v = float(min(vm))
    viols = sum(1 for v in vm if v < 0.95)
    
    return VoltageEstimationResponse(
        converged=conv,
        lowest_bus_voltage_pu=min_v,
        violations_count=viols,
        bus_voltages_pu=[round(v, 4) for v in vm],
        lookup_time_ms=round(elapsed_ms, 3),
        model_used="Pandapower AC power-flow cache",
        result_source="precomputed scenario; this endpoint did not run GATv2 inference"
    )

@app.post("/control_voltage", response_model=VoltageControlResponse)
def control_voltage(req: VoltageControlRequest):
    if ppo_model is None:
        raise HTTPException(status_code=503, detail="Trained PPO policy is unavailable; no dispatch action was produced")
    observation = np.append(np.asarray(req.bus_voltages_pu, dtype=np.float32), req.ev_load_mw / 100.0)
    action, _ = ppo_model.predict(observation, deterministic=True)
    trims = [float(np.clip(v * 0.02, -0.02, 0.02)) for v in action[:4]]
    # PPO's fifth action is normalized to [0, 1], then mapped to 0-30% EV load.
    curtail = float(np.clip(action[4], 0.0, 1.0) * 0.30)
    status = "PPO action proposed; validate against AC power flow and operating constraints before dispatch"

    return VoltageControlResponse(
        generator_voltage_trims_pu=trims,
        ev_curtailment_factor=curtail,
        status=status,
        policy_source="ppo_voltage_controller.zip"
    )
