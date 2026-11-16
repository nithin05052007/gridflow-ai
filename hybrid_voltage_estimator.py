"""Inference helper for the validation-selected Ridge-residual GNN experiment.

Inputs are fourteen active-load totals in MW and fourteen reactive-load totals
in Mvar, in IEEE 14-bus order. ``outage_code`` is the zero-based branch code
used in ``experiment_config.py``; use ``None`` for the intact grid.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv

from project_paths import IMPROVED_RUN_DIR


class ResidualTopologyGNN(nn.Module):
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.conv1 = GATv2Conv(17, hidden, edge_dim=2, dropout=0.05)
        self.norm1 = nn.LayerNorm(hidden)
        self.conv2 = GATv2Conv(hidden, hidden, edge_dim=2, dropout=0.05)
        self.norm2 = nn.LayerNorm(hidden)
        self.conv3 = GATv2Conv(hidden, hidden, edge_dim=2, dropout=0.05)
        self.norm3 = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, edge_index, edge_attr):
        h = self.norm1(F.gelu(self.conv1(x, edge_index, edge_attr=edge_attr)))
        h = self.norm2(h + F.gelu(self.conv2(h, edge_index, edge_attr=edge_attr)))
        h = self.norm3(h + F.gelu(self.conv3(h, edge_index, edge_attr=edge_attr)))
        return self.head(h)


class HybridVoltageEstimator:
    """Ridge for intact operation and a GNN residual correction for outages."""

    def __init__(self, run_dir: str | Path | None = None, device: str = "cpu"):
        self.run_dir = Path(run_dir) if run_dir else IMPROVED_RUN_DIR
        self.device = torch.device(device)
        model_dir = self.run_dir / "models"
        self.bundle = joblib.load(model_dir / "hybrid_preprocessing.joblib")
        self.models = []
        for seed in (42, 123, 456):
            model = ResidualTopologyGNN().to(self.device)
            weights = torch.load(model_dir / f"residual_gnn_seed_{seed}.pt",
                                 map_location=self.device, weights_only=True)
            model.load_state_dict(weights)
            model.eval()
            self.models.append(model)

    def predict(self, p_mw: Sequence[float], q_mvar: Sequence[float],
                outage_code: int | None = None) -> np.ndarray:
        """Return fourteen voltage magnitudes in per unit.

        The model uses no outage correction on an intact grid. For an outage,
        pass the corresponding zero-based branch code from the project config.
        This estimator is an academic surrogate, not an operational protection
        or dispatch system.
        """
        p = np.asarray(p_mw, dtype=np.float32)
        q = np.asarray(q_mvar, dtype=np.float32)
        if p.shape != (14,) or q.shape != (14,):
            raise ValueError("p_mw and q_mvar must each contain 14 bus values")
        if not np.isfinite(p).all() or not np.isfinite(q).all():
            raise ValueError("Load inputs must be finite")

        feature = np.concatenate([p, q]).reshape(1, -1)
        base = self.bundle["ridge_model"].predict(
            self.bundle["input_scaler"].transform(feature)
        )[0].astype(np.float32)
        if outage_code is None and self.bundle.get("gate_intact", True):
            return base
        if outage_code is not None and (not isinstance(outage_code, (int, np.integer)) or not 0 <= int(outage_code) < 20):
            raise ValueError("outage_code must be None or an integer from 0 through 19")
        outage_code = int(outage_code) if outage_code is not None else None
        if outage_code in self.bundle["unsupported_islanded_outage_codes"]:
            raise ValueError("This branch removal islands the network and is unsupported")

        node_x = np.column_stack([p, q, base, np.eye(14)]).astype(np.float32)
        node_x[:, :3] = (node_x[:, :3] - self.bundle["node_mean"][:3]) / self.bundle["node_scale"][:3]
        raw_edge = self.bundle["raw_edge_attr"]
        edge_attr = (raw_edge - self.bundle["edge_mean"]) / self.bundle["edge_scale"]
        keep = np.ones(len(self.bundle["edge_from"]), dtype=bool)
        if outage_code is not None:
            keep[outage_code] = False
            keep[outage_code + 20] = False
        edge_index_t = torch.tensor(np.stack([
            self.bundle["edge_from"][keep], self.bundle["edge_to"][keep]
        ]), dtype=torch.long, device=self.device)
        edge_attr_t = torch.tensor(edge_attr[keep], dtype=torch.float32, device=self.device)
        node_x_t = torch.tensor(node_x, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            correction = np.mean([
                model(node_x_t, edge_index_t, edge_attr_t).squeeze(-1).cpu().numpy()
                for model in self.models
            ], axis=0)
        return base + self.bundle["correction_shrink"] * self.bundle["residual_scale"] * correction
