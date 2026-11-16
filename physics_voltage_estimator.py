"""Topology-conditioned linear AC approximation and neural residual inference.

The reference voltage is estimated from training-period intact states only.
An outage changes the network admittance and its linear sensitivity matrix.
Prediction uses a precomputed affine map; it does not call an AC power-flow
solver or read any scenario target. This physical baseline is reported separately
from the learned correction so their contributions can be measured.
"""
from copy import deepcopy
from pathlib import Path
import pickle
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv
from pandapower.auxiliary import _add_ppc_options
from pandapower.powerflow import _pd2ppc
from pandapower.pypower.makeYbus import makeYbus
from pandapower.pypower.dSbus_dV import dSbus_dV
from pandapower.pypower.idx_bus import BUS_TYPE, PQ, REF
from project_paths import OUTAGE_RUN_DIR


class LinearizedAC:
    def __init__(self, template, reference_vm, reference_va):
        self.template = deepcopy(template)
        self.template.gen["vm_pu"] = 1.0
        self.template.ext_grid["vm_pu"] = 1.0
        self.reference_vm = np.asarray(reference_vm, dtype=float)
        self.reference_va = np.asarray(reference_va, dtype=float)
        self.generation = np.zeros(14)
        for row in self.template.gen.itertuples():
            self.generation[int(row.bus)] += row.p_mw
        self.topologies = {}

    def topology(self, code=None):
        if code in self.topologies:
            return self.topologies[code]
        if code is not None and (not isinstance(code, (int, np.integer)) or not 0 <= code < 20 or code == 18):
            raise ValueError("Unsupported or islanding outage; use None or branch code 0-19 except 18")
        net = deepcopy(self.template)
        if code is not None:
            if code < len(net.line):
                net.line.at[code, "in_service"] = False
            else:
                net.trafo.at[code - len(net.line), "in_service"] = False
        # Conversion builds electrical parameters only. init='flat' explicitly
        # prevents use of any previously solved bus voltages in the template.
        net["_options"] = {}
        _add_ppc_options(net, calculate_voltage_angles=True, trafo_model="t", check_connectivity=True,
                         mode="pf", switch_rx_ratio=2, init_vm_pu="flat", init_va_degree="flat",
                         enforce_q_lims=False, enforce_p_lims=False, recycle=None, voltage_depend_loads=False)
        ppc, _ = _pd2ppc(net)
        if ppc["bus"].shape[0] != 14 or not np.array_equal(ppc["bus"][:, 0], np.arange(14)):
            raise ValueError("Only the original IEEE 14-bus ordering is supported")
        ybus = makeYbus(ppc["baseMVA"], ppc["bus"], ppc["branch"])[0].tocsr()
        pq = np.flatnonzero(ppc["bus"][:, BUS_TYPE] == PQ)
        nonref = np.flatnonzero(ppc["bus"][:, BUS_TYPE] != REF)
        fixed = np.ones(14, dtype=bool)
        fixed[pq] = False
        vm0 = self.reference_vm.copy()
        vm0[fixed] = 1.0
        va0 = self.reference_va.copy()
        va0[ppc["bus"][:, BUS_TYPE] == REF] = 0.0
        v0 = vm0 * np.exp(1j * va0)
        s0 = v0 * np.conj(ybus @ v0)
        dvm, dva = dSbus_dV(ybus, v0)
        dvm, dva = dvm.toarray(), dva.toarray()
        jacobian = np.block([[dva.real[np.ix_(nonref, nonref)], dvm.real[np.ix_(nonref, pq)]],
                             [dva.imag[np.ix_(pq, nonref)], dvm.imag[np.ix_(pq, pq)]]])
        inverse = np.linalg.solve(jacobian, np.eye(len(jacobian)))
        dense = ybus.toarray()
        sources, targets = np.where((np.abs(dense) > 1e-12) & ~np.eye(14, dtype=bool))
        edge_attr = np.column_stack([dense[sources, targets].real, dense[sources, targets].imag])
        state = dict(ybus=dense, vm0=vm0, va0=va0, s0=s0, inverse=inverse, pq=pq, nonref=nonref,
                     fixed=fixed, base_mva=ppc["baseMVA"], edge_index=np.stack([sources, targets]), edge_attr=edge_attr)
        self.topologies[code] = state
        return state

    def features(self, x, code=None):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        if x.shape[1] != 28 or not np.isfinite(x).all():
            raise ValueError("Expected finite [P for 14 buses, Q for 14 buses] rows")
        t = self.topology(code)
        p = (self.generation - x[:, :14]) / t["base_mva"]
        q = -x[:, 14:] / t["base_mva"]
        mismatch = np.c_[p[:, t["nonref"]] - t["s0"].real[t["nonref"]],
                         q[:, t["pq"]] - t["s0"].imag[t["pq"]]]
        delta = mismatch @ t["inverse"].T
        vm = np.broadcast_to(t["vm0"], (len(x), 14)).copy()
        va = np.broadcast_to(t["va0"], (len(x), 14)).copy()
        va[:, t["nonref"]] += delta[:, :len(t["nonref"])]
        vm[:, t["pq"]] += delta[:, len(t["nonref"]):]
        v = vm * np.exp(1j * va)
        s = v * np.conj(v @ t["ybus"].T)
        residual_p, residual_q = p - s.real, q - s.imag
        residual_q[:, t["fixed"]] = 0
        residual_p[:, 0] = 0
        features = np.stack([x[:, :14] / 100, x[:, 14:] / 100, (vm - 1) / 0.01,
                             va / 0.1, residual_p, residual_q], axis=-1)
        identity = np.broadcast_to(np.eye(14), (len(x), 14, 14))
        return vm.astype(np.float32), np.concatenate([features, identity], axis=-1).astype(np.float32)


class ElectricalResidualGNN(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.convs = nn.ModuleList([GATv2Conv(20 if i == 0 else hidden, hidden, edge_dim=2) for i in range(3)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(3)])
        self.head = nn.Linear(hidden, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, edge_index, edge_attr, pq_mask):
        h = x
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            update = F.gelu(conv(h, edge_index, edge_attr=edge_attr))
            h = norm(update if i == 0 else h + update)
        return self.head(h).squeeze(-1) * pq_mask


class PhysicsHybridEstimator:
    def __init__(self, run_dir=None):
        import joblib
        self.run_dir = Path(run_dir) if run_dir else OUTAGE_RUN_DIR
        self.bundle = joblib.load(self.run_dir / "models/physics_preprocessing.joblib")
        self.models = []
        for seed in self.bundle["seeds"]:
            model = ElectricalResidualGNN()
            model.load_state_dict(torch.load(self.run_dir / f"models/gnn_seed_{seed}.pt", map_location="cpu", weights_only=True))
            self.models.append(model.eval())

    def predict(self, p_mw, q_mvar, outage_code=None):
        p, q = np.asarray(p_mw), np.asarray(q_mvar)
        if p.shape != (14,) or q.shape != (14,) or not np.isfinite(np.r_[p, q]).all():
            raise ValueError("Expected fourteen finite active and reactive bus loads")
        b = self.bundle
        base, nodes = b["physics"].features(np.r_[p, q], outage_code)
        topology = b["physics"].topology(outage_code)
        nodes = (nodes[0] - b["node_mean"]) / b["node_scale"]
        edge = (topology["edge_attr"] - b["edge_mean"]) / b["edge_scale"]
        arguments = (torch.tensor(nodes, dtype=torch.float32), torch.tensor(topology["edge_index"], dtype=torch.long),
                     torch.tensor(edge, dtype=torch.float32), torch.tensor(~topology["fixed"], dtype=torch.float32))
        with torch.no_grad():
            correction = np.mean([m(*arguments).numpy() for m in self.models], axis=0)
        return base[0] + b["correction_scale"] * b["shrink"] * correction
