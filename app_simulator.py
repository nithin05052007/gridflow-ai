"""
GridFlow-AI: Advanced Digital Twin & 24-Hour Autonomous Grid Simulator
======================================================================
Interactive dual-network digital twin for IEEE 14-bus transmission and IEEE 33-bus
radial distribution feeders with:
1. Interactive 2D Network Single-Line Topology Diagram (Plotly)
2. 24-Hour Dynamic Time-Series Playback & Dispatch Explorer
3. Live Multi-Model State Estimation (Pandapower AC vs Ridge vs GNN)
4. PPO RL Closed-Loop Voltage Security & Continuous Trims Telemetry
5. Voltage Stability Index (VSI) & 1-Click Diagnostic Report Export

Run with:
  streamlit run app_simulator.py
"""

import json
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
from copy import deepcopy

st.set_page_config(
    page_title="GridFlow-AI Digital Twin",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(r"D:\gridflow ai")
GRID_DIR = BASE_DIR / "grid_dataset"
OUTPUT_DIR = BASE_DIR / "output_final"

def select_evidence_dir():
    """Use the newest completed isolated run, falling back to the legacy evidence."""
    run_root = BASE_DIR / "results" / "runs"
    candidates = []
    if run_root.exists():
        for manifest_path in run_root.glob("*/run_manifest.json"):
            try:
                with manifest_path.open(encoding="utf-8") as stream:
                    manifest = json.load(stream)
                if manifest.get("status") == "complete":
                    candidates.append((str(manifest.get("completed_at_utc", "")), manifest_path.parent / "evidence"))
            except Exception:
                continue
    return max(candidates, default=("", BASE_DIR / "results" / "final"), key=lambda item: item[0])[1]

FINAL_DIR = select_evidence_dir()

from project_paths import OUTAGE_RUN_DIR
OUTAGE_EVIDENCE_DIR = OUTAGE_RUN_DIR / "evidence"

@st.cache_resource
def load_resources():
    cache = None
    cache_path = FINAL_DIR / "simulator_cache.pkl"
    if cache_path.exists():
        with open(cache_path, "rb") as f:
            cache = pickle.load(f)
            
    branch_df = None
    if (FINAL_DIR / "branch_table.csv").exists():
        branch_df = pd.read_csv(FINAL_DIR / "branch_table.csv")
        
    return cache, branch_df


@st.cache_resource
def load_live_physics_estimator():
    """Load the same current estimator used by the API's physics route."""
    from physics_voltage_estimator import PhysicsHybridEstimator
    return PhysicsHybridEstimator()


@st.cache_data
def load_confirmation_case(outage_label):
    """Load frozen post-selection confirmation inputs and AC reference labels."""
    path = OUTAGE_EVIDENCE_DIR / f"confirmation_{outage_label}.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as evidence:
        return {key: evidence[key] for key in evidence.files}


@st.cache_data
def load_confirmation_metrics():
    path = OUTAGE_EVIDENCE_DIR / "confirmation_metrics.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)

cache, branch_df = load_resources()

# Standard Planar Coordinates for IEEE 14-Bus
COORDS_14 = {
    0: (0.5, 1.0),   # Bus 1 (Slack)
    1: (2.0, 1.0),   # Bus 2 (PV)
    2: (4.0, 0.5),   # Bus 3 (PV)
    3: (3.2, 2.2),   # Bus 4 (PQ)
    4: (1.5, 2.2),   # Bus 5 (PQ)
    5: (1.8, 3.8),   # Bus 6 (PV)
    6: (4.2, 2.8),   # Bus 7 (PQ)
    7: (5.6, 2.8),   # Bus 8 (PV)
    8: (4.6, 4.2),   # Bus 9 (PQ)
    9: (3.6, 5.0),   # Bus 10 (PQ)
    10: (2.8, 4.6),  # Bus 11 (PQ)
    11: (1.2, 5.0),  # Bus 12 (PQ)
    12: (2.0, 6.0),  # Bus 13 (PQ)
    13: (4.0, 6.2),  # Bus 14 (PQ)
}

EDGES_14 = [
    (0, 1, "Line 0 (1-2)"), (0, 4, "Line 1 (1-5)"), (1, 2, "Line 2 (2-3)"),
    (1, 3, "Line 3 (2-4)"), (1, 4, "Line 4 (2-5)"), (2, 3, "Line 5 (3-4)"),
    (3, 4, "Line 6 (4-5)"), (5, 10, "Line 7 (6-11)"), (5, 11, "Line 8 (6-12)"),
    (5, 12, "Line 9 (6-13)"), (8, 9, "Line 10 (9-10)"), (8, 13, "Line 11 (9-14)"),
    (9, 10, "Line 12 (10-11)"), (11, 12, "Line 13 (12-13)"), (12, 13, "Line 14 (13-14)"),
    (3, 6, "Trafo 0 (4-7)"), (3, 8, "Trafo 1 (4-9)"), (4, 5, "Trafo 2 (5-6)"),
    (6, 7, "Trafo 3 (7-8)"), (6, 8, "Trafo 4 (7-9)")
]

# Header
st.title("⚡ GridFlow-AI: Advanced Power Grid Digital Twin")
st.markdown("""
**Physics-Guided Deep Learning & Reinforcement Learning for Real-Time Voltage Security**  
*Audited Research Benchmark — IEEE 14-Bus Transmission & IEEE 33-Bus Radial Feeder*
""")

# Quick Demo Preset Buttons
st.markdown("##### 🚀 1-Click Interactive Demonstration Scenarios:")
p_col1, p_col2, p_col3, p_col4 = st.columns(4)

if "ev_pen" not in st.session_state: st.session_state.ev_pen = 30
if "outage_sel" not in st.session_state: st.session_state.outage_sel = "None (Intact Grid)"
if "controller_sel" not in st.session_state: st.session_state.controller_sel = "None (Passive Grid)"
if "net_choice" not in st.session_state: st.session_state.net_choice = "IEEE 14-Bus Test System (Transmission)"

if p_col1.button("🟢 1. Normal Intact (10% EV)"):
    st.session_state.net_choice = "IEEE 14-Bus Test System (Transmission)"
    st.session_state.ev_pen = 10
    st.session_state.outage_sel = "None (Intact Grid)"
    st.session_state.controller_sel = "None (Passive Grid)"
    st.rerun()

if p_col2.button("🔴 2. Evening Rush Stress (50% EV)"):
    st.session_state.net_choice = "IEEE 14-Bus Test System (Transmission)"
    st.session_state.ev_pen = 50
    st.session_state.outage_sel = "None (Intact Grid)"
    st.session_state.controller_sel = "None (Passive Grid)"
    st.rerun()

if p_col3.button("💥 3. Critical Line Trip (Line 6-13)"):
    st.session_state.net_choice = "IEEE 14-Bus Test System (Transmission)"
    st.session_state.ev_pen = 30
    st.session_state.outage_sel = "Line 9 (Bus 6 -> Bus 13)"
    st.session_state.controller_sel = "None (Passive Grid)"
    st.rerun()

if p_col4.button("🛡️ 4. PPO RL Active Stabilization"):
    st.session_state.net_choice = "IEEE 14-Bus Test System (Transmission)"
    st.session_state.ev_pen = 50
    st.session_state.outage_sel = "None (Intact Grid)"
    st.session_state.controller_sel = "PPO RL Agent (Coord. Trim + 8% Curtailment)"
    st.rerun()

st.markdown("---")

# Sidebar Controls
st.sidebar.header("🎛️ Grid & Control Dispatch")

network_choice = st.sidebar.selectbox(
    "Target Electrical Grid",
    ["IEEE 14-Bus Test System (Transmission)", "IEEE 33-Bus Radial Feeder (Distribution)"],
    index=0 if "14-Bus" in st.session_state.net_choice else 1
)
is_case14 = "14-Bus" in network_choice

if is_case14:
    outage_options = [
        "None (Intact Grid)",
        "Line 0 (Bus 1 -> Bus 2)",
        "Line 1 (Bus 1 -> Bus 5)",
        "Line 2 (Bus 2 -> Bus 3)",
        "Line 5 (Bus 3 -> Bus 4)",
        "Line 8 (Bus 6 -> Bus 12)",
        "Line 9 (Bus 6 -> Bus 13)",
        "Line 10 (Bus 9 -> Bus 10)",
        "Transformer 0 (Bus 4 -> Bus 7)",
        "Transformer 2 (Bus 5 -> Bus 6)"
    ]
    controller_options = [
        "None (Passive Grid)",
        "Tuned Rule-Based (+0.02 pu)",
        "PPO RL Agent (Coord. Trim + 8% Curtailment)"
    ]
else:
    outage_options = [
        "Intact Feeder",
        "Reconfigured N-1 (Line 6 Trip, Tie 32 Closed)"
    ]
    controller_options = ["None (Passive Grid)", "Substation Tap Boost (+0.03 pu)"]

out_idx = outage_options.index(st.session_state.outage_sel) if st.session_state.outage_sel in outage_options else 0
ctrl_idx = controller_options.index(st.session_state.controller_sel) if st.session_state.controller_sel in controller_options else 0

ev_pen = st.sidebar.slider("EV Penetration Level (%)", 0, 60, st.session_state.ev_pen, step=10)
outage_sel = st.sidebar.selectbox("Simulate Grid Branch Outage", outage_options, index=out_idx)
controller_sel = st.sidebar.selectbox("Active Voltage Control Policy", controller_options, index=ctrl_idx)

# Cache lookup
if is_case14:
    out_key = "None"
    if "Line" in outage_sel:
        out_key = f"Line {outage_sel.split()[1]}"
    elif "Transformer" in outage_sel:
        out_key = f"Transformer {outage_sel.split()[1]}"
        
    ctrl_key = "None"
    if "Tuned Rule" in controller_sel:
        ctrl_key = "Tuned Rule"
    elif "PPO" in controller_sel:
        ctrl_key = "PPO"
        
    cache_lookup_key = f"{ev_pen}_{out_key}_{ctrl_key}"
    grid_dict = cache.get("case14", {}) if cache else {}
    cached_res = grid_dict.get(cache_lookup_key, None)
else:
    out_key = "Intact Feeder" if "Intact" in outage_sel else "Reconfigured N-1 (Line 6 Trip, Tie 32 Closed)"
    ctrl_key = "Substation Boost Rule" if "Substation" in controller_sel else "None"
    cache_lookup_key = f"{ev_pen}_{out_key}_{ctrl_key}"
    grid_dict = cache.get("case33", {}) if cache else {}
    cached_res = grid_dict.get(cache_lookup_key, None)

n_buses = 14 if is_case14 else 33
if cached_res:
    vm_ac = np.array(cached_res["pandapower_vm"])
    surrogate_estimates_validated = bool(cached_res.get("surrogate_estimates_validated", False))
    vm_ridge = np.array(cached_res["ridge_vm"]) if surrogate_estimates_validated and cached_res.get("ridge_vm") is not None else None
    vm_gnn = np.array(cached_res["gnn_vm"]) if surrogate_estimates_validated and cached_res.get("gnn_vm") is not None else None
    converged = cached_res["converged"]
else:
    st.error("No exact cached AC power-flow scenario exists for this selection. No synthetic estimate is shown.")
    st.stop()

min_v = float(np.min(vm_ac))
violation_count = int(np.sum(vm_ac < 0.95))
# Voltage Stability Margin Index (VSI)
vsi_score = max(0.1, min(1.0, 1.0 - (1.0 - min_v) * 2.8))

# Top Metric Cards
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Grid Status", "AC Converged ✅" if converged else "Diverged / Islanded ⚠️")
col2.metric("EV Penetration", f"{ev_pen}%")
col3.metric("Lowest Bus Voltage", f"{min_v:.4f} p.u.", delta=f"{min_v - 0.95:.4f}", delta_color="normal" if min_v >= 0.95 else "inverse")
col4.metric("Voltage Violations (< 0.95)", f"{violation_count} buses", delta_color="inverse")
col5.metric("Stability Margin (VSI)", f"{vsi_score:.2f} / 1.0", delta="Healthy" if vsi_score >= 0.8 else "Alert", delta_color="normal" if vsi_score >= 0.8 else "inverse")

# Interactive Tabs
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "⏱️ 24-Hour Diurnal Dispatch Player",
    "🌐 Interactive Network Topology",
    "📊 Dynamic Voltage Profile",
    "🔍 Multi-Model Comparison (Fidelity)",
    "📈 Hosting Capacity Explorer",
    "📋 Verified Benchmark Registry",
    "🧪 Live Model Validation"
])

# -----------------------------------------------------------------------------
# TAB 1: 24-HOUR DIURNAL DISPATCH PLAYER
# -----------------------------------------------------------------------------
with tab1:
    st.subheader("⏱️ 24-Hour Continuous Dispatch & Charging Cycle (October 28, 2019)")
    st.markdown("*Scrub through the full 24-hour day in 15-minute intervals. Observe how evening EV charging sags the unmanaged grid and how PPO stabilizes it across all 96 time steps.*")
    
    diurnal = cache.get("diurnal_24h", None) if cache else None
    if diurnal:
        timestamps = diurnal["timestamps"]
        t_idx = st.slider("Select Time of Day (24-Hour Horizon):", 0, len(timestamps)-1, 72, format="%d")
        selected_time = timestamps[t_idx]
        
        c_mode_key = "ppo_agent" if "PPO" in controller_sel else ("tuned_rule" if "Tuned Rule" in controller_sel else "no_control")
        
        step_min_v = diurnal[c_mode_key]["min_v"][t_idx]
        step_viols = diurnal[c_mode_key]["viols"][t_idx]
        step_kw = diurnal["ev_total_kw"][t_idx]
        step_vsi = diurnal[c_mode_key]["vsi"][t_idx]
        step_loss = diurnal[c_mode_key]["losses_mw"][t_idx]
        
        st.markdown(f"**Current Timestamp: `{selected_time}`** &nbsp;|&nbsp; "
                    f"Aggregate EV Load: `{step_kw:.1f} kW` &nbsp;|&nbsp; "
                    f"Lowest Voltage: `<span style='color:{'#ef4444' if step_min_v < 0.95 else '#10b981'}; font-weight:bold;'>{step_min_v:.4f} p.u.</span>` &nbsp;|&nbsp; "
                    f"Violations: `{step_viols} buses` &nbsp;|&nbsp; "
                    f"Grid Losses: `{step_loss:.2f} MW` &nbsp;|&nbsp; "
                    f"VSI Stability: `{step_vsi:.2f}`", unsafe_allow_html=True)
        
        # 24-Hour Trajectory Plot
        fig_24h = make_subplots(rows=2, cols=1, shared_xaxes=True, subplot_titles=["24-Hour Minimum System Voltage (p.u.)", "24-Hour Aggregate Caltech EV Load Profile (kW)"], vertical_spacing=0.1)
        
        # Voltage curves
        fig_24h.add_trace(go.Scatter(x=timestamps, y=diurnal["no_control"]["min_v"], mode="lines", name="No Control (Passive)", line=dict(color="#ef4444", width=2.5)), row=1, col=1)
        fig_24h.add_trace(go.Scatter(x=timestamps, y=diurnal["tuned_rule"]["min_v"], mode="lines", name="Tuned Heuristic (+0.02 pu)", line=dict(color="#f59e0b", width=2.5)), row=1, col=1)
        fig_24h.add_trace(go.Scatter(x=timestamps, y=diurnal["ppo_agent"]["min_v"], mode="lines", name="PPO RL Agent (Ours)", line=dict(color="#10b981", width=3)), row=1, col=1)
        
        # Statutory 0.95 threshold line
        fig_24h.add_hline(y=0.95, line_dash="dash", line_color="red", row=1, col=1, annotation_text="0.95 pu Limit")
        
        # Current time indicator on voltage plot
        fig_24h.add_vline(x=selected_time, line_dash="dot", line_color="#0f172a", line_width=2, row=1, col=1)
        fig_24h.add_vline(x=selected_time, line_dash="dot", line_color="#0f172a", line_width=2, row=2, col=1)
        
        # EV Load profile
        fig_24h.add_trace(go.Scatter(x=timestamps, y=diurnal["ev_total_kw"], mode="lines", name="EV Load (kW)", fill="tozeroy", line=dict(color="#3b82f6", width=2)), row=2, col=1)
        
        fig_24h.update_layout(height=480, plot_bgcolor="#ffffff", margin=dict(l=30, r=30, t=30, b=30))
        st.plotly_chart(fig_24h, width="stretch")
    else:
        st.info("24-Hour diurnal simulation profile loading...")

# -----------------------------------------------------------------------------
# TAB 2: INTERACTIVE NETWORK TOPOLOGY (2D SINGLE-LINE DIAGRAM)
# -----------------------------------------------------------------------------
with tab2:
    st.subheader(f"🌐 Real-Time Single-Line Diagram ({'IEEE 14-Bus Test System' if is_case14 else 'IEEE 33-Bus Radial Feeder'})")
    st.markdown("*Color-coded bus voltage health: 🟢 **Green** = Safe (≥ 0.95 pu) | 🔴 **Red** = Undervoltage Violation (< 0.95 pu) | 🔵 **Blue** = Generator/Slack*")
    
    fig_topo = go.Figure()
    
    if is_case14:
        active_out_tag = out_key
        for u, v, label in EDGES_14:
            x0, y0 = COORDS_14[u]
            x1, y1 = COORDS_14[v]
            
            is_out = (active_out_tag != "None") and (active_out_tag.lower() in label.lower())
            
            line_color = "#e11d48" if is_out else ("#64748b" if "Trafo" not in label else "#9333ea")
            line_width = 4 if is_out else 2
            line_dash = "dash" if is_out else "solid"
            
            fig_topo.add_trace(go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode="lines",
                line=dict(color=line_color, width=line_width, dash=line_dash),
                hoverinfo="text",
                text=f"{label} {'(OUT OF SERVICE / TRIPPED)' if is_out else '(In Service)'}",
                showlegend=False
            ))
            
        bus_x = [COORDS_14[i][0] for i in range(14)]
        bus_y = [COORDS_14[i][1] for i in range(14)]
        
        bus_colors = []
        gen_buses = [0, 1, 2, 5, 7]
        for i in range(14):
            if vm_ac[i] < 0.95:
                bus_colors.append("#ef4444")
            elif i in gen_buses:
                bus_colors.append("#2563eb")
            else:
                bus_colors.append("#10b981")
                
        bus_hover = [
            f"<b>Bus {i+1}</b><br/>" \
            f"Type: {'Slack Generator' if i==0 else ('PV Generator' if i in gen_buses else 'PQ Load')}<br/>" \
            f"Voltage: <b>{vm_ac[i]:.4f} p.u.</b><br/>" \
            f"Status: {'VIOLATION (<0.95 pu)' if vm_ac[i]<0.95 else 'NORMAL (Safe)'}<br/>" \
            f"EV Injected: {'Yes' if (i+1) in [4, 5, 9, 10, 12, 13, 14] else 'None'}"
            for i in range(14)
        ]
        
        fig_topo.add_trace(go.Scatter(
            x=bus_x,
            y=bus_y,
            mode="markers+text",
            marker=dict(
                size=24,
                color=bus_colors,
                line=dict(color="#0f172a", width=2)
            ),
            text=[f"B{i+1}" for i in range(14)],
            textposition="top center",
            textfont=dict(size=11, color="#0f172a", family="Arial Black"),
            hoverinfo="text",
            hovertext=bus_hover,
            showlegend=False
        ))
        
        fig_topo.update_layout(
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            margin=dict(l=20, r=20, t=30, b=20),
            plot_bgcolor="#f8fafc",
            height=460
        )
    else:
        x_33 = np.linspace(1, 33, 33)
        y_33 = np.sin(x_33 * 0.4) * 2.0
        colors_33 = ['#ef4444' if v < 0.95 else '#10b981' for v in vm_ac]
        colors_33[0] = '#2563eb'
        
        fig_topo.add_trace(go.Scatter(
            x=x_33, y=y_33, mode="lines+markers+text",
            line=dict(color="#64748b", width=2),
            marker=dict(size=14, color=colors_33, line=dict(color="black", width=1.5)),
            text=[f"B{i+1}" for i in range(33)],
            textposition="top center",
            hoverinfo="text",
            hovertext=[f"Bus {i+1}: {vm_ac[i]:.4f} pu" for i in range(33)],
            showlegend=False
        ))
        fig_topo.update_layout(
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            margin=dict(l=20, r=20, t=30, b=20),
            plot_bgcolor="#f8fafc",
            height=400
        )
        
    st.plotly_chart(fig_topo, width="stretch")

# -----------------------------------------------------------------------------
# TAB 3: DYNAMIC VOLTAGE BAR PROFILE
# -----------------------------------------------------------------------------
with tab3:
    st.subheader("📊 Interactive Bus Voltage Magnitudes vs Statutory Limits")
    buses_labels = [f"Bus {i+1}" for i in range(n_buses)]
    colors_bar = ['#ef4444' if v < 0.95 else '#10b981' for v in vm_ac]
    
    fig_bar = go.Figure()
    fig_bar.add_trace(go.Bar(
        x=buses_labels,
        y=vm_ac,
        marker_color=colors_bar,
        marker_line_color="#0f172a",
        marker_line_width=1,
        text=[f"{v:.3f}" for v in vm_ac],
        textposition="outside",
        hoverinfo="x+y",
        name="Bus Voltage (pu)"
    ))
    
    fig_bar.add_hline(y=0.95, line_dash="dash", line_color="#ef4444", annotation_text="Min Limit (0.95 pu)", annotation_position="bottom right")
    fig_bar.add_hline(y=1.05, line_dash="dash", line_color="#f59e0b", annotation_text="Max Limit (1.05 pu)", annotation_position="top right")
    fig_bar.add_hline(y=1.00, line_dash="dot", line_color="#94a3b8")
    
    fig_bar.update_layout(
        yaxis=dict(range=[min(0.85, min_v - 0.03), 1.08], title="Voltage Magnitude (p.u.)"),
        xaxis=dict(title="System Bus Index"),
        plot_bgcolor="#ffffff",
        margin=dict(l=40, r=40, t=30, b=40),
        height=420
    )
    st.plotly_chart(fig_bar, width="stretch")

# -----------------------------------------------------------------------------
# TAB 4: MULTI-MODEL COMPARISON (AC VS RIDGE VS GNN)
# -----------------------------------------------------------------------------
with tab4:
    st.subheader("🔍 Voltage Reference and Validated Model Estimates")
    fig_comp = go.Figure()
    fig_comp.add_trace(go.Bar(
        x=buses_labels, y=vm_ac, name="Pandapower AC Reference", marker_color="#1e3a8a"
    ))
    if surrogate_estimates_validated:
        fig_comp.add_trace(go.Bar(x=buses_labels, y=vm_ridge, name="Ridge Regression", marker_color="#f59e0b"))
        fig_comp.add_trace(go.Bar(x=buses_labels, y=vm_gnn, name="GATv2", marker_color="#10b981"))
    else:
        st.info("This cached scenario contains AC power-flow reference values only. Validated Ridge/GNN predictions are not available for this selection.")
    
    fig_comp.add_hline(y=0.95, line_dash="dash", line_color="red")
    fig_comp.update_layout(
        barmode="group",
        yaxis=dict(range=[min(0.85, min_v - 0.03), 1.08], title="Voltage (p.u.)"),
        plot_bgcolor="#ffffff",
        margin=dict(l=40, r=40, t=30, b=40),
        height=420
    )
    st.plotly_chart(fig_comp, width="stretch", alt="Cached AC power-flow voltages; validated surrogate predictions are shown only when present")
    
    if surrogate_estimates_validated:
        err_ridge = np.abs(vm_ridge - vm_ac)
        err_gnn = np.abs(vm_gnn - vm_ac)
        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        m_col1.metric("Ridge Max Error", f"{np.max(err_ridge):.4f} pu")
        m_col2.metric("Ridge Mean Error", f"{np.mean(err_ridge):.4f} pu")
        m_col3.metric("GNN Max Error", f"{np.max(err_gnn):.4f} pu")
        m_col4.metric("GNN Mean Error", f"{np.mean(err_gnn):.4f} pu")

# -----------------------------------------------------------------------------
# TAB 5: HOSTING CAPACITY EXPLORER
# -----------------------------------------------------------------------------
with tab5:
    st.subheader("📈 Evidence-Based EV Hosting Capacity")
    st.caption("Bars show stored zero-violation capacity thresholds; they are not interpolated voltage trajectories.")
    capacity_path = FINAL_DIR / ("hosting_capacity.csv" if is_case14 else "case33_hosting_capacity.csv")
    if capacity_path.exists():
        capacity = pd.read_csv(capacity_path)
        if is_case14:
            row = capacity.loc[capacity["Regime"].eq("Intact Grid")]
            columns = ["DefA_Peak_NoControl_Pct", "DefA_Peak_TunedRule_Pct", "DefA_Peak_PPO_Pct"]
            labels = ["No control", "Tuned rule", "PPO evaluation"]
        else:
            row = capacity.loc[capacity["Feeder_Configuration"].str.contains("Intact", na=False)]
            columns = ["No_Control_Hosting_Capacity_Pct", "Substation_Boost_Rule_Hosting_Capacity_Pct"]
            labels = ["No control", "Substation boost rule"]
        if not row.empty:
            values = [float(row.iloc[0][column]) for column in columns]
            fig_hc = go.Figure(go.Bar(x=labels, y=values, marker_color=["#ef4444", "#f59e0b", "#10b981"][:len(values)]))
            fig_hc.update_layout(yaxis_title="Stored safe hosting capacity (%)", yaxis=dict(range=[0, 50]), height=360)
            st.plotly_chart(fig_hc, width="stretch", alt="Stored zero-violation EV hosting capacity thresholds by controller")
        else:
            st.warning("No intact-grid capacity row is present in the selected evidence directory.")
    else:
        st.warning("Hosting-capacity evidence is not available in the selected results directory.")

# -----------------------------------------------------------------------------
# TAB 6: VERIFIED BENCHMARK REGISTRY
# -----------------------------------------------------------------------------
with tab6:
    st.subheader(f"📋 Results evidence: {FINAL_DIR}")
    if is_case14 and (FINAL_DIR / "outage_models.csv").exists():
        df_out = pd.read_csv(FINAL_DIR / "outage_models.csv")
        cols_to_show = [c for c in ["Branch", "Type", "Bus_Pair", "Status", "Ridge_Intact_R2", "Ridge_Indicator_R2", "XGBoost_R2", "GATv2_R2", "PI_GATv2_R2", "Decision"] if c in df_out.columns]
        st.dataframe(df_out[cols_to_show] if cols_to_show else df_out, width="stretch", alt="Outage model results from the selected run evidence")
    elif not is_case14 and (FINAL_DIR / "case33_models.csv").exists():
        df_c33 = pd.read_csv(FINAL_DIR / "case33_models.csv")
        st.dataframe(df_c33, width="stretch", alt="IEEE 33-bus model results from the selected run evidence")

# -----------------------------------------------------------------------------
# TAB 7: LIVE ESTIMATOR AGAINST MATCHED AC REFERENCE
# -----------------------------------------------------------------------------
with tab7:
    st.subheader("Live voltage estimator: prediction versus AC reference")
    st.markdown(
        "Choose a case from the **fresh synthetic confirmation set**. The current "
        "physics-guided residual GNN predicts voltages from the bus loads; the "
        "reference is the matching pandapower AC solution saved during evaluation."
    )
    st.info(
        "This is a simulated IEEE 14-bus benchmark, not a live-grid measurement. "
        "The model prediction is computed live below; the AC reference was computed "
        "separately for evaluation and is not passed into the predictor."
    )

    demo_cases = {
        "Intact grid": "None",
        "Line 1–2 outage (hardest case)": "0",
        "Line 2–5 outage": "4",
        "Line 6–12 outage": "8",
        "Line 10–11 outage": "12",
        "Transformer 4–7 outage": "15",
        "Transformer 7–9 outage": "19",
    }
    selected_case = st.selectbox(
        "Evaluation scenario",
        list(demo_cases),
        index=1,
        key="live_validation_case",
    )
    outage_label = demo_cases[selected_case]
    case_evidence = load_confirmation_case(outage_label)
    confirmation_metrics = load_confirmation_metrics()

    if case_evidence is None or confirmation_metrics is None:
        st.error(
            f"Confirmation evidence is missing from {OUTAGE_EVIDENCE_DIR}. "
            "The live comparison cannot be shown without the matched AC reference."
        )
    else:
        case_count = len(case_evidence["target"])
        case_index = st.slider(
            "Confirmation example",
            min_value=0,
            max_value=case_count - 1,
            value=0,
            help="Each example is a distinct load vector with an AC reference solution.",
            key="live_validation_example",
        )
        loads = case_evidence["loads"][case_index]
        reference = np.asarray(case_evidence["target"][case_index], dtype=float)
        model_outage_code = None if outage_label == "None" else int(outage_label)

        try:
            with st.spinner("Running the live physics-guided estimator…"):
                live_estimator = load_live_physics_estimator()
                predicted = np.asarray(
                    live_estimator.predict(loads[:14], loads[14:], model_outage_code),
                    dtype=float,
                )
        except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
            st.error(f"The live estimator could not run: {exc}")
            predicted = None

        if predicted is not None:
            absolute_error = np.abs(predicted - reference)
            mae = float(np.mean(absolute_error))
            max_error = float(np.max(absolute_error))
            saved_prediction = np.asarray(case_evidence["physics_gnn"][case_index], dtype=float)
            consistency_error = float(np.max(np.abs(predicted - saved_prediction)))

            with st.container(horizontal=True):
                st.metric("Current scenario", selected_case, border=True)
                st.metric("Live prediction MAE", f"{mae:.5f} pu", border=True)
                st.metric("Largest bus error", f"{max_error:.5f} pu", border=True)
                st.metric("Live vs saved prediction", f"{consistency_error:.2e} pu", border=True)

            buses = [f"Bus {i + 1}" for i in range(14)]
            comparison = pd.DataFrame({
                "Bus": buses,
                "AC reference (p.u.)": reference,
                "Live model prediction (p.u.)": predicted,
                "Absolute error (p.u.)": absolute_error,
                "Reference status": [
                    "Below limit" if v < 0.95 else "Above limit" if v > 1.05 else "Within limits"
                    for v in reference
                ],
            })

            chart = go.Figure()
            chart.add_trace(go.Scatter(
                x=buses, y=reference, mode="lines+markers", name="AC reference",
                line=dict(color="#1e3a8a", width=3), marker=dict(size=8),
            ))
            chart.add_trace(go.Scatter(
                x=buses, y=predicted, mode="lines+markers", name="Live model prediction",
                line=dict(color="#10b981", width=3, dash="dash"), marker=dict(size=8),
            ))
            chart.add_hrect(y0=0.95, y1=1.05, fillcolor="#10b981", opacity=0.08,
                            line_width=0, annotation_text="Voltage operating band")
            chart.add_hline(y=0.95, line_dash="dot", line_color="#ef4444")
            chart.add_hline(y=1.05, line_dash="dot", line_color="#ef4444")
            chart.update_layout(
                height=420,
                yaxis=dict(title="Voltage magnitude (p.u.)", range=[0.90, 1.08]),
                xaxis=dict(title="IEEE 14-bus system bus"),
                plot_bgcolor="#ffffff",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=35, r=25, t=50, b=35),
            )
            st.plotly_chart(
                chart,
                width="stretch",
                alt="Live model voltage predictions compared with matched AC power-flow reference voltages.",
            )
            st.dataframe(
                comparison.round({
                    "AC reference (p.u.)": 6,
                    "Live model prediction (p.u.)": 6,
                    "Absolute error (p.u.)": 6,
                }),
                hide_index=True,
                width="stretch",
                alt="Bus-by-bus AC reference, live prediction, and absolute voltage error.",
            )

            st.markdown("#### Results over the full confirmation set")
            st.caption(
                "These aggregate scores use all converged examples for the selected topology, "
                "not just the single example shown above. R² is a fit score, not a percentage accuracy."
            )
            code_for_metrics = -1 if outage_label == "None" else int(outage_label)
            topology_metrics = confirmation_metrics.loc[
                confirmation_metrics["outage_code"].eq(code_for_metrics)
            ].copy()
            comparison_models = [
                "Linear AC approximation",
                "Linear AC + residual GNN",
                "Previous hybrid",
            ]
            topology_metrics = topology_metrics.loc[
                topology_metrics["model"].isin(comparison_models)
            ].copy()
            if not topology_metrics.empty:
                topology_metrics["Model"] = topology_metrics["model"].replace({
                    "Linear AC approximation": "Physics-only baseline",
                    "Linear AC + residual GNN": "Current physics + residual GNN",
                    "Previous hybrid": "Previous Ridge + GNN",
                })
                topology_metrics["Cases solved"] = topology_metrics.apply(
                    lambda row: f"{int(row['valid_cases'])} / {int(row['valid_cases'] + row['invalid_cases'])}",
                    axis=1,
                )
                summary = topology_metrics[[
                    "Model", "Cases solved", "R2", "RMSE_pu", "max_abs_error_pu"
                ]].rename(columns={
                    "R2": "Pooled R²",
                    "RMSE_pu": "RMSE (p.u.)",
                    "max_abs_error_pu": "Worst error (p.u.)",
                })
                st.dataframe(
                    summary.round({"Pooled R²": 4, "RMSE (p.u.)": 6, "Worst error (p.u.)": 6}),
                    hide_index=True,
                    width="stretch",
                    alt="Aggregate confirmation scores comparing the current model with physics-only and previous model baselines.",
                )
            else:
                st.warning("Aggregate confirmation metrics are not available for this topology.")

            if outage_label == "0":
                st.warning(
                    "This is the weakest tested outage. Only 88 of 100 attempted AC cases converged; "
                    "the other 12 are excluded from accuracy metrics. The model is not a power-flow "
                    "convergence or voltage-safety certificate."
                )
            st.caption(
                "The confirmation cases were generated after model selection on the same fixed IEEE "
                "14-bus system. They are useful additional simulated evidence, not independent real-grid validation."
            )

# Live Scenario Export
st.markdown("---")
exp_col1, exp_col2 = st.columns([3, 1])
with exp_col1:
    if "PPO" in controller_sel:
        st.info("This selection is a precomputed control scenario. It does not execute the trained PPO policy in a live control loop.")

with exp_col2:
    # 1-Click CSV Diagnostic Snapshot
    df_diag = pd.DataFrame({
        "Bus_ID": [f"Bus_{i+1}" for i in range(n_buses)],
        "Voltage_pu": vm_ac,
        "Status": ["Violation" if v < 0.95 else "Safe" for v in vm_ac],
        "Outage_Active": [outage_sel] * n_buses,
        "Controller": [controller_sel] * n_buses,
        "EV_Penetration_Pct": [ev_pen] * n_buses
    })
    csv_bytes = df_diag.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Diagnostic CSV",
        data=csv_bytes,
        file_name=f"gridflow_diagnostic_{ev_pen}pct_{out_key}.csv",
        mime="text/csv"
    )

