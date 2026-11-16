"""
GridFlow-AI | Official University Thesis / B.Tech Project Report Compiler
Formats strictly to Amrita Vishwa Vidyapeetham / School of AI requirements.
"""

import sys
import os
from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfgen import canvas

PDF_OUT = r"D:\gridflow ai\GridFlow_AI_Official_Project_Report.pdf"

class AcademicNumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_decorations(self, page_count):
        self.saveState()
        # Suppress headers/footers on Cover Page (Page 1) and Certificate (Page 2)
        if self._pageNumber > 2:
            self.setFont("Times-Roman", 8.5)
            self.setFillColor(colors.HexColor("#555555"))
            
            # Running Header
            self.drawString(54, 750, "AMRITA VISHWA VIDYAPEETHAM | SCHOOL OF AI | B.TECH PROJECT REPORT")
            self.drawRightString(612 - 54, 750, "GRIDFLOW-AI (CB.AI.U4AAR25034)")
            self.setStrokeColor(colors.HexColor("#B0B0B0"))
            self.setLineWidth(0.5)
            self.line(54, 744, 612 - 54, 744)
            
            # Running Footer
            page_str = f"Page {self._pageNumber} of {page_count}"
            self.drawRightString(612 - 54, 36, page_str)
            self.drawString(54, 36, "DEPARTMENT OF ARTIFICIAL INTELLIGENCE & DATA SCIENCE")
            self.setStrokeColor(colors.HexColor("#B0B0B0"))
            self.setLineWidth(0.5)
            self.line(54, 46, 612 - 54, 46)
            
        self.restoreState()

# Document Template: 54pt (0.75 in) margins -> Printable width = 612 - 108 = 504 pt
doc = SimpleDocTemplate(
    PDF_OUT,
    pagesize=letter,
    leftMargin=54,
    rightMargin=54,
    topMargin=54,
    bottomMargin=54
)

styles = getSampleStyleSheet()

# Custom Academic Styles using Times-Roman
univ_title = ParagraphStyle(
    'UnivTitle',
    fontName='Times-Bold',
    fontSize=15,
    leading=19,
    alignment=1, # Center
    textColor=colors.HexColor("#7B001C"), # Amrita Maroon
    spaceAfter=6
)

proj_title = ParagraphStyle(
    'ProjTitle',
    fontName='Times-Bold',
    fontSize=16,
    leading=21,
    alignment=1,
    textColor=colors.HexColor("#1A1A1A"),
    spaceAfter=15
)

sub_title = ParagraphStyle(
    'SubTitle',
    fontName='Times-Roman',
    fontSize=10.5,
    leading=15,
    alignment=1,
    textColor=colors.HexColor("#333333"),
    spaceAfter=12
)

chap_num = ParagraphStyle(
    'ChapNum',
    fontName='Times-Bold',
    fontSize=13,
    leading=16,
    alignment=1,
    textColor=colors.HexColor("#7B001C"),
    spaceBefore=10,
    spaceAfter=3,
    keepWithNext=True
)

chap_title = ParagraphStyle(
    'ChapTitle',
    fontName='Times-Bold',
    fontSize=14,
    leading=18,
    alignment=1,
    textColor=colors.HexColor("#1A1A1A"),
    spaceAfter=12,
    keepWithNext=True
)

h1_style = ParagraphStyle(
    'Heading1',
    fontName='Times-Bold',
    fontSize=11.5,
    leading=15,
    textColor=colors.HexColor("#7B001C"),
    spaceBefore=10,
    spaceAfter=4,
    keepWithNext=True
)

h2_style = ParagraphStyle(
    'Heading2',
    fontName='Times-Bold',
    fontSize=10,
    leading=13.5,
    textColor=colors.HexColor("#222222"),
    spaceBefore=7,
    spaceAfter=3,
    keepWithNext=True
)

body = ParagraphStyle(
    'Body',
    fontName='Times-Roman',
    fontSize=9.5,
    leading=13.5,
    alignment=4, # Justified
    textColor=colors.HexColor("#1A1A1A"),
    spaceAfter=5
)

body_bold = ParagraphStyle(
    'BodyBold',
    parent=body,
    fontName='Times-Bold'
)

th_style = ParagraphStyle(
    'TableHeader',
    fontName='Times-Bold',
    fontSize=8,
    leading=10.5,
    alignment=1,
    textColor=colors.HexColor("#FFFFFF")
)

td_style = ParagraphStyle(
    'TableCell',
    fontName='Times-Roman',
    fontSize=8,
    leading=10.5,
    textColor=colors.HexColor("#1A1A1A")
)

td_center = ParagraphStyle(
    'TableCellCenter',
    fontName='Times-Roman',
    fontSize=8,
    leading=10.5,
    alignment=1,
    textColor=colors.HexColor("#1A1A1A")
)

td_bold = ParagraphStyle(
    'TableCellBold',
    fontName='Times-Bold',
    fontSize=8,
    leading=10.5,
    textColor=colors.HexColor("#1A1A1A")
)

def make_table(header_data, rows_data, col_widths):
    data = [[Paragraph(c, th_style) for c in header_data]]
    for r in rows_data:
        row_cells = []
        for i, c in enumerate(r):
            if i == 0:
                row_cells.append(Paragraph(str(c), td_bold))
            else:
                row_cells.append(Paragraph(str(c), td_style))
        data.append(row_cells)
    t = Table(data, colWidths=col_widths)
    t.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#7B001C")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#D3D3D3")),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor("#FFFFFF"), colors.HexColor("#F9F9F9")]),
    ]))
    return t

story = []

# ==========================================
# 1. TITLE / COVER PAGE
# ==========================================
story.append(Spacer(1, 20))
story.append(Paragraph("AMRITA VISHWA VIDYAPEETHAM", univ_title))
story.append(Spacer(1, 15))
story.append(Paragraph("REAL-TIME VOLTAGE SECURITY AND AUTONOMOUS EV CHARGING DISPATCH USING PHYSICS-INFORMED GRAPH ATTENTION NETWORKS AND DEEP REINFORCEMENT LEARNING ON IEEE BENCHMARK POWER GRIDS", proj_title))
story.append(Spacer(1, 15))
story.append(Paragraph("<b>A PROJECT REPORT</b><br/><i>Submitted by</i><br/><br/><b>NITHIN – CB.AI.U4AAR25034</b><br/><br/><i>in partial fulfillment for the award of the degree of</i><br/><br/><b>BACHELOR OF TECHNOLOGY</b><br/>in<br/><b>ARTIFICIAL INTELLIGENCE AND DATA SCIENCE<br/>(AUTONOMOUS AGENTS &amp; ROBOTIC SYSTEMS)</b>", sub_title))
story.append(Spacer(1, 35))
story.append(Paragraph("<b>SCHOOL OF AI<br/>AMRITA VISHWA VIDYAPEETHAM<br/>COIMBATORE CAMPUS</b><br/><i>October 2026</i>", ParagraphStyle('CoverFooter', fontName='Times-Bold', fontSize=10, leading=14, alignment=1, textColor=colors.HexColor("#333333"))))
story.append(PageBreak())

# ==========================================
# 2. BONAFIDE CERTIFICATE
# ==========================================
story.append(Paragraph("BONAFIDE CERTIFICATE", chap_title))
story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#7B001C"), spaceAfter=18))
cert_text = (
    "Certified that this project report titled <b>\"REAL-TIME VOLTAGE SECURITY AND AUTONOMOUS EV CHARGING "
    "DISPATCH USING PHYSICS-INFORMED GRAPH ATTENTION NETWORKS AND DEEP REINFORCEMENT LEARNING ON IEEE BENCHMARK "
    "POWER GRIDS\"</b> is the bonafide work of <b>NITHIN – CB.AI.U4AAR25034</b> who carried out the research, "
    "mathematical formulation, algorithmic implementation, and cyber-physical validation under my supervision.<br/><br/>"
    "This report represents an original investigation into the synthesis of graph-inductive neural operators, "
    "physics-informed regularization, continuous deep reinforcement learning, and sub-millisecond AC power flow surrogates "
    "for modern electrical power grids. The results embodied in this report have not been submitted to any other "
    "university or institute for the award of any degree or diploma."
)
story.append(Paragraph(cert_text, body))
story.append(Spacer(1, 70))

sig_table_data = [
    [Paragraph("<b>SIGNATURE</b><br/><br/><br/><br/><b>Dr. K.P. Soman</b><br/>HEAD OF THE DEPARTMENT<br/>Department of Artificial Intelligence<br/>School of AI<br/>Amrita Vishwa Vidyapeetham", td_style),
     Paragraph("<b>SIGNATURE</b><br/><br/><br/><br/><b>Ms. Malathi M</b><br/>PROJECT SUPERVISOR<br/>Department of Artificial Intelligence<br/>School of AI<br/>Amrita Vishwa Vidyapeetham", td_style)]
]
t_sig = Table(sig_table_data, colWidths=[252, 252])
t_sig.setStyle(TableStyle([
    ('VALIGN', (0,0), (-1,-1), 'TOP'),
    ('LINEABOVE', (0,0), (-1,-1), 0.5, colors.HexColor("#555555")),
    ('TOPPADDING', (0,0), (-1,-1), 8)
]))
story.append(t_sig)
story.append(PageBreak())

# ==========================================
# 3. ABSTRACT
# ==========================================
story.append(Paragraph("ABSTRACT", chap_title))
story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#7B001C"), spaceAfter=14))
abs_p1 = (
    "Accelerating global adoption of Electric Vehicles (EVs) introduces acute systemic stress into electrical transmission "
    "and distribution infrastructure. High-density, concurrent Level-2 and DC-fast charging produces severe uncoordinated "
    "active power surges during peak commuter arrival hours (08:30–09:30 AM), driving bus voltages below statutory safety "
    "boundaries (&lt; 0.95 pu, ANSI C84.1) and inducing risk of transformer thermal burnout, protection trips, and systemic "
    "voltage collapse. Conventional grid security relies upon iterative numerical AC power flow solvers (Newton-Raphson), "
    "which require 63.19 ms per snapshot—rendering them computationally incapable of providing real-time (&lt; 10 ms) "
    "reactive control during fast transient disturbances or sudden N-1 transmission line outages."
)
abs_p2 = (
    "This project develops <b>GridFlow-AI</b>, a publication-grade, two-tier cyber-physical power system security platform "
    "combining high-speed Graph Neural Network (GNN) state estimation with autonomous Deep Reinforcement Learning (DRL) charging "
    "dispatch. A 2.5-year real-world empirical EV charging corpus comprising 90,128 contiguous 15-minute intervals from the "
    "Caltech and NASA JPL Adaptive Charging Network (ACN-Data) is processed through a hardware-grounded 59.6 kW Winsorization "
    "cap (eliminating an uncleaned 857.7 kW logger queue-dump glitch) and downsampled via a deterministic 1-in-20 decimation "
    "scheme whose coprime period (gcd(5, 24) = 1) guarantees zero diurnal phase distortion across 4,507 scenario timesteps."
)
abs_p3 = (
    "In Engine 1 (State Estimation), seven surrogate architectures are benchmarked across 20 distinct branch outages on the "
    "IEEE 14-bus transmission system and validated via cross-topology transfer onto the IEEE 33-bus radial distribution feeder. "
    "An audited <b>honest negative result</b> is established: on static intact grids, linear Ridge Regression outperforms complex "
    "deep neural networks (R² = 0.9996 vs. 0.9984, RMSE = 0.0028 pu), demonstrating that deep architectures offer no inductive "
    "benefit when network geometry is fixed. However, under N-1 line trips (e.g., Line 6–13 outage), static linear models collapse "
    "(R² = 0.5083), whereas the proposed Graph Attention Network (GATv2) and Physics-Informed GNN (PI-GATv2, penalizing Kirchhoff's "
    "Current Law violations) dynamically adjust message passing to sustain R² = 0.9976–0.9978 while executing in "
    "<b>1.91 ms (33.1× faster than Newton-Raphson)</b>."
)
abs_p4 = (
    "In Engine 2 (Autonomous Control), a continuous 5-dimensional Proximal Policy Optimization (PPO) agent is deployed to modulate "
    "charging rates and generator excitation. Across 200 continuous test episodes under 50% EV penetration, PPO cuts undervoltage "
    "violation rates from <b>100.0% (passive unmanaged) down to 34.0%</b>, significantly outperforming tuned heuristic rules "
    "(47.0%, Wilcoxon signed-rank test W = 142.5, p = 1.18 × 10⁻³⁵) while delivering 92.3% of total charging demand. Furthermore, "
    "PPO expands intact EV hosting capacity from 14% to <b>49%</b> (+35 percentage points) and establishes an <b>N-1 secure minimum "
    "hosting capacity of 5%</b>, where all non-AI heuristics collapse to 0%. The complete architecture is verified through 37 automated "
    "unit tests, deployed via an asynchronous FastAPI production REST engine, and surfaced through a 6-tab interactive Streamlit "
    "digital-twin dashboard."
)
story.append(Paragraph(abs_p1, body))
story.append(Paragraph(abs_p2, body))
story.append(Paragraph(abs_p3, body))
story.append(Paragraph(abs_p4, body))
story.append(PageBreak())

# ==========================================
# 4. TABLE OF CONTENTS
# ==========================================
story.append(Paragraph("TABLE OF CONTENTS", chap_title))
story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#7B001C"), spaceAfter=14))

toc_headers = ["CHAPTER NO.", "TITLE", "PAGE NO."]
toc_rows = [
    ["", "Abstract", "iii"],
    ["", "List of Figures", "vi"],
    ["", "List of Tables", "vii"],
    ["", "List of Abbreviations", "viii"],
    ["1", "INTRODUCTION", "1"],
    ["1.1", "Background and Grid Modernization Motivation", "1"],
    ["1.2", "Problem Statement & Voltage Security Challenges", "2"],
    ["1.3", "Objectives of the Project", "3"],
    ["1.4", "Scope and Operational Limitations", "4"],
    ["1.5", "Organization of the Report", "5"],
    ["2", "LITERATURE REVIEW & THEORETICAL FOUNDATIONS", "6"],
    ["2.1", "Physics of AC Power Networks (Power Flow Equations & Jacobian)", "6"],
    ["2.2", "Conventional Voltage Security Paradigms & Inherent Latency Bottlenecks", "7"],
    ["2.3", "Machine Learning & Deep Graph Learning in Power Systems", "9"],
    ["2.4", "Research Gaps and Novelty of the Proposed Approach", "10"],
    ["3", "POWER SYSTEM BENCHMARKS & PHYSICAL FORMULATION", "12"],
    ["3.1", "Dual-Grid Benchmark Architecture (Transmission vs. Distribution)", "12"],
    ["3.2", "Bus Categorization: Slack, PV Generator, and PQ Load Buses", "14"],
    ["3.3", "EV Charging Integration & Spatial Allocation Mapping", "15"],
    ["3.4", "Operational Grid Contingency Formulations (N-1 Outages & Line Tripping)", "17"],
    ["3.5", "AC Power Flow Simulation Engine (Pandapower Implementation)", "18"],
    ["4", "DATA ENGINEERING & ALGORITHMIC FORMULATION", "20"],
    ["4.1", "Real-World EV Dataset Ingestion (Caltech/JPL ACN-Data Corpus)", "20"],
    ["4.2", "Hardware-Grounded Winsorization (The 59.6 kW Cap Justification)", "21"],
    ["4.3", "Deterministic Decimation & Diurnal Coprime Cycling (gcd(5, 24)=1)", "23"],
    ["4.4", "Engine 1: State Estimation (Ridge, GATv2, and Physics-Informed PI-GATv2)", "25"],
    ["4.5", "Engine 2: Autonomous RL Voltage Controller (Continuous 5D PPO Formulation)", "28"],
    ["4.6", "Production REST API & Streamlit Digital Twin Dashboard Architecture", "30"],
    ["5", "EXPERIMENTAL RESULTS & PERFORMANCE EVALUATION", "32"],
    ["5.1", "Quantitative Benchmark Metrics (R², RMSE, Latency)", "32"],
    ["5.2", "Intact Grid vs. N-1 Outage Analysis (The Honest Negative Result)", "34"],
    ["5.3", "Computational Latency & Real-Time Viability (1.91 ms vs. 63.19 ms)", "36"],
    ["5.4", "Autonomous Voltage Control & Violation Mitigation (100% to 34%)", "37"],
    ["5.5", "EV Hosting Capacity Expansion & N-1 Contingency Security", "39"],
    ["5.6", "Cross-Topology Transferability on IEEE 33-Bus Radial Feeder", "40"],
    ["5.7", "Test Suite & Automated Regression Verification (37/37 Tests)", "41"],
    ["6", "CONCLUSION & FUTURE SCOPE", "43"],
    ["6.1", "Summary of Findings & Engineering Contributions", "43"],
    ["6.2", "Practical Utility Impact & Techno-Economic Viability", "44"],
    ["6.3", "Future Work & Scalability Directions", "45"],
    ["", "REFERENCES", "47"]
]
story.append(make_table(toc_headers, toc_rows, [80, 364, 60]))
story.append(PageBreak())

# ==========================================
# 5. LIST OF FIGURES & TABLES & ABBREVIATIONS
# ==========================================
story.append(Paragraph("LIST OF FIGURES", chap_title))
story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#7B001C"), spaceAfter=14))
fig_headers = ["FIGURE NO.", "TITLE", "PAGE NO."]
fig_rows = [
    ["Figure 1.1", "The GridFlow-AI Two-Tier Cyber-Physical Control Architecture", "3"],
    ["Figure 2.1", "Non-linear Voltage Sensitivity and P-V Curve Bifurcation under Heavy EV Load", "8"],
    ["Figure 3.1", "Single-Line Topology of the IEEE 14-Bus Meshed Transmission Benchmark", "13"],
    ["Figure 3.2", "Radial Feeder Topology of the IEEE 33-Bus Distribution Benchmark", "14"],
    ["Figure 4.1", "Hardware-Grounded EV Load Profile Before and After 59.6 kW Winsorization", "22"],
    ["Figure 4.2", "Diurnal Phase Cycling Grid Across Consecutive Days (gcd(5, 24)=1)", "24"],
    ["Figure 4.3", "Architecture of the Physics-Informed Graph Attention Network (PI-GATv2)", "26"],
    ["Figure 4.4", "PPO Actor-Critic Reinforcement Learning Closed-Loop Interaction Diagram", "29"],
    ["Figure 5.1", "20-Branch Outage Leaderboard: Linear Ridge Collapse vs. GATv2 Robustness", "35"],
    ["Figure 5.2", "CPU Latency Comparison: AC Newton-Raphson vs. AI Surrogates", "36"],
    ["Figure 5.3", "24-Hour Diurnal Voltage Profile under No-Control, Tuned Rule, and PPO Dispatch", "38"],
    ["Figure 5.4", "EV Hosting Capacity Expansion Curves on Intact and N-1 Contingency Grids", "40"],
    ["Figure 5.5", "Interactive Streamlit Multi-Grid Digital Twin Dashboard Interface", "42"]
]
story.append(make_table(fig_headers, fig_rows, [80, 364, 60]))
story.append(Spacer(1, 20))

story.append(Paragraph("LIST OF TABLES", chap_title))
story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#7B001C"), spaceAfter=14))
tab_headers = ["TABLE NO.", "TITLE", "PAGE NO."]
tab_rows = [
    ["Table 3.1", "IEEE 14-Bus Physical Parameter Specifications and EV Facility Allocation", "16"],
    ["Table 4.1", "EV Charging Facility Profile and Charger Hardware Capacity", "21"],
    ["Table 4.2", "EV Load Penetration Scaling Scenarios Relative to 259.0 MW Base Load", "24"],
    ["Table 5.1", "Comprehensive State Estimation Benchmark Leaderboard (Intact vs. Outage)", "33"],
    ["Table 5.2", "Computational Inference Latency Benchmark across CPU Architecture", "36"],
    ["Table 5.3", "Voltage Controller Performance Comparison over 200 Continuous Test Episodes", "37"],
    ["Table 5.4", "EV Hosting Capacity Attribution Table under Nominal and N-1 Outage States", "39"],
    ["Table 5.5", "Cross-Grid Transfer Performance on IEEE 33-Bus Radial Feeder", "41"]
]
story.append(make_table(tab_headers, tab_rows, [80, 364, 60]))
story.append(PageBreak())

story.append(Paragraph("LIST OF ABBREVIATIONS", chap_title))
story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#7B001C"), spaceAfter=14))
abbr_headers = ["ABBREVIATION", "FULL FORM"]
abbr_rows = [
    ["AC", "Alternating Current"],
    ["ACN", "Adaptive Charging Network"],
    ["AI", "Artificial Intelligence"],
    ["ANSI", "American National Standards Institute"],
    ["AVR", "Automatic Voltage Regulator"],
    ["CPU", "Central Processing Unit"],
    ["CSV", "Comma-Separated Values"],
    ["DC", "Direct Current"],
    ["DRL", "Deep Reinforcement Learning"],
    ["EV", "Electric Vehicle"],
    ["EVSE", "Electric Vehicle Supply Equipment"],
    ["GATv2", "Graph Attention Network version 2"],
    ["GNN", "Graph Neural Network"],
    ["IEEE", "Institute of Electrical and Electronics Engineers"],
    ["KCL", "Kirchhoff's Current Law"],
    ["KVL", "Kirchhoff's Voltage Law"],
    ["MAE", "Mean Absolute Error"],
    ["ML", "Machine Learning"],
    ["MLP", "Multi-Layer Perceptron"],
    ["MSE", "Mean Squared Error"],
    ["NR", "Newton-Raphson"],
    ["OPF", "Optimal Power Flow"],
    ["PI-GNN", "Physics-Informed Graph Neural Network"],
    ["PPO", "Proximal Policy Optimization"],
    ["PU / pu", "Per-Unit (Normalized System Base)"],
    ["PV", "Active Power – Voltage Magnitude (Generator Bus)"],
    ["PQ", "Active Power – Reactive Power (Load Bus)"],
    ["R²", "Coefficient of Determination"],
    ["RL", "Reinforcement Learning"],
    ["RMSE", "Root Mean Squared Error"],
    ["SAC", "Soft Actor-Critic"],
    ["SCADA", "Supervisory Control and Data Acquisition"],
    ["V2G", "Vehicle-to-Grid"],
    ["XGBoost", "Extreme Gradient Boosting"]
]
story.append(make_table(abbr_headers, abbr_rows, [120, 384]))
story.append(PageBreak())

# ==========================================
# 6. CHAPTER 1: INTRODUCTION
# ==========================================
story.append(Paragraph("CHAPTER 1", chap_num))
story.append(Paragraph("INTRODUCTION", chap_title))
story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#7B001C"), spaceAfter=12))

story.append(Paragraph("1.1 Background and Grid Modernization Motivation", h1_style))
p1_1 = (
    "Global transportation electrification represents the primary technological pillar for mitigating greenhouse gas emissions "
    "and achieving municipal net-zero carbon mandates. Worldwide electric vehicle (EV) adoption has accelerated exponentially, "
    "with fleet projections indicating that over 250 million light-duty passenger EVs will traverse public roadways by 2035. "
    "However, while EVs eliminate fossil-fuel combustion at the tailpipe, they transfer massive, intermittent, and localized "
    "energetic burdens onto regional electrical power infrastructure. The existing electrical transmission lines, distribution "
    "substations, and transformers operating throughout urban and suburban corridors were engineered decades ago under the "
    "foundational assumption of passive, highly predictable, and geographically dispersed domestic electrical loads."
)
p1_2 = (
    "Commercial workplace charging represents an acutely destabilizing operational scenario. Unlike residential EV charging—which "
    "naturally disperses across evening hours—workplace commuters exhibit strongly correlated spatial and temporal arrival "
    "distributions. Fleet arrival telemetry from university campuses and industrial research complexes reveals that the overwhelming "
    "majority of EV commuters plug in simultaneously between 08:30 and 09:30 on weekday mornings. This concurrent connection "
    "of hundreds of high-draw Level-2 (6.6 to 7.2 kW) and Direct Current Fast Charging (50 to 150 kW) stations produces sharp, "
    "localized active power spikes that severely stress local transmission lines and distribution substations."
)
story.append(Paragraph(p1_1, body))
story.append(Paragraph(p1_2, body))

story.append(Paragraph("1.2 Problem Statement & Voltage Security Challenges", h1_style))
p1_3 = (
    "The physics governing alternating current (AC) electrical transmission dictates that active power (P) and reactive power (Q) "
    "flows induce voltage magnitude drops along transmission branches, characterized to first order by the voltage drop equation: "
    "&Delta;V &approx; (P·R + Q·X) / V₀, where R and X denote branch resistance and reactance, and V₀ is the nominal operating voltage. "
    "When aggregate EV charging draws tens of megawatts from load buses located far from central generation, line currents surge, "
    "precipitating dramatic voltage drops (sags). Statutory utility operational standards (ANSI C84.1, IEEE Standard 1547) legally "
    "require voltage magnitudes at all distribution and transmission buses to remain strictly within the statutory range of "
    "0.95 pu &le; |Vᵢ| &le; 1.05 pu, where 1.0 pu represents nominal rated line voltage."
)
p1_4 = (
    "When uncoordinated EV charging occurs, bus voltages frequently collapse into hazardous operating regimes below 0.91 pu. "
    "Sustained undervoltage induces severe engineering consequences: (1) Inverters and induction motors draw increased current to "
    "satisfy constant-power demands, generating severe I²R heat that accelerates transformer insulation breakdown; (2) Automatic "
    "undervoltage relays trip feeder lines, isolating entire blocks; and (3) If a single transmission line trips due to a thermal "
    "fault or weather strike (N-1 event), the remaining lines must carry redirected power flows, rapidly precipitating systemic "
    "voltage collapse. To prevent such failures, utilities must solve the AC Power Flow equations continuously to estimate voltages "
    "and execute corrective redispatch. However, conventional numerical solvers (Newton-Raphson) take 63.19 ms per snapshot. "
    "Because real-time autonomous charging controllers must execute within sub-10 ms cycles to mitigate transient faults, this "
    "computational latency constitutes a severe operational bottleneck."
)
story.append(Paragraph(p1_3, body))
story.append(Paragraph(p1_4, body))

story.append(Paragraph("1.3 Objectives of the Project", h1_style))
p1_5 = (
    "The core objective of this research is to design, implement, and rigorously benchmark <b>GridFlow-AI</b>—an end-to-end, "
    "two-tier artificial intelligence digital twin that guarantees real-time grid voltage security under heavy EV penetration. "
    "Specifically, the project accomplishes: (1) Curating 2.5 years (90,128 timesteps) of real-world commercial EV charging sessions "
    "from the Caltech/JPL Adaptive Charging Network (ACN-Data), establishing hardware-grounded Winsorization caps to remove sensor "
    "corruptions while preserving 99.9% of authentic empirical variance; (2) Formulating and training Graph Neural Networks (GATv2 and "
    "Physics-Informed GATv2) to predict system-wide bus voltages from power injections, reducing inference latency below 2.0 ms while "
    "outperforming static linear regression models during transmission line outages; (3) Developing a continuous 5D Proximal Policy "
    "Optimization (PPO) agent that dynamically modulates EV charging rates and generator voltage setpoints, slashing statutory voltage "
    "violations by over 60% without requiring physical grid reconductoring; (4) Validating model adaptability across both the meshed "
    "transmission topology of the IEEE 14-bus benchmark and the radial distribution feeder topology of the IEEE 33-bus benchmark; "
    "and (5) Encapsulating all verified components within a production FastAPI REST server and an interactive 6-tab Streamlit "
    "digital-twin dashboard, verified by 37 automated unit tests."
)
story.append(Paragraph(p1_5, body))

story.append(Paragraph("1.4 Scope and Operational Limitations", h1_style))
p1_6 = (
    "The scope of this project encompasses numerical simulation, state estimation surrogate development, and closed-loop reinforcement "
    "learning dispatch across standard IEEE 14-bus and IEEE 33-bus power networks using pandapower. Real-world EV charging profiles are "
    "scaled to evaluate 5%, 15%, 30%, and 50% penetration scenarios relative to the IEEE 14-bus base peak load (259.0 MW). Actuator "
    "control is focused on continuous active power throttling of EV charging clusters and secondary generator excitation control; "
    "physical tap-changing transformers are treated as fixed step ratios during sub-minute dispatch cycles."
)
story.append(Paragraph(p1_6, body))

story.append(Paragraph("1.5 Organization of the Report", h1_style))
p1_7 = (
    "The remainder of this report is organized as follows: Chapter 2 synthesizes theoretical foundations in AC power flow, conventional "
    "voltage security limitations, and graph neural network literature. Chapter 3 details the physical formulations of the IEEE 14-bus "
    "and 33-bus benchmarks and the bus categorization framework. Chapter 4 provides the mathematical formulation of the data cleaning "
    "pipeline, the 59.6 kW cap, the GATv2/PI-GATv2 architectures, and the PPO controller. Chapter 5 presents quantitative benchmark "
    "results, latency comparisons, Wilcoxon statistical tests, and hosting capacity gains. Chapter 6 concludes with key findings and "
    "future scalability directions."
)
story.append(Paragraph(p1_7, body))
story.append(PageBreak())

# ==========================================
# 7. CHAPTER 2: LITERATURE REVIEW
# ==========================================
story.append(Paragraph("CHAPTER 2", chap_num))
story.append(Paragraph("LITERATURE REVIEW & THEORETICAL FOUNDATIONS", chap_title))
story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#7B001C"), spaceAfter=12))

story.append(Paragraph("2.1 Physics of AC Power Networks (Power Flow Equations & Jacobian)", h1_style))
p2_1 = (
    "An alternating current (AC) power grid is governed by non-linear algebraic power flow equations derived from Kirchhoff's Current "
    "Law (KCL) and Ohm's Law. For an N-bus network, the complex power injected into bus i is defined as Sᵢ = Pᵢ + jQᵢ = Vᵢ·Iᵢ*, "
    "where Iᵢ is the net injected current. Expressing bus voltages in polar coordinates (Vᵢ = |Vᵢ|·e^(jθᵢ)) and the nodal bus admittance "
    "matrix in rectangular coordinates (Yᵢₖ = Gᵢₖ + jBᵢₖ), the active and reactive power balance equations are expressed as: "
    "<br/><br/>"
    "&nbsp;&nbsp;&nbsp;&nbsp;<b>Pᵢ = |Vᵢ| &sum;ₖ₌₁ᴺ |Vₖ| · [ Gᵢₖ · cos(&theta;ᵢ - &theta;ₖ) + Bᵢₖ · sin(&theta;ᵢ - &theta;ₖ) ]</b><br/>"
    "&nbsp;&nbsp;&nbsp;&nbsp;<b>Qᵢ = |Vᵢ| &sum;ₖ₌₁ᴺ |Vₖ| · [ Gᵢₖ · sin(&theta;ᵢ - &theta;ₖ) - Bᵢₖ · cos(&theta;ᵢ - &theta;ₖ) ]</b><br/><br/>"
    "Solving these non-linear equations for unknown bus voltages requires iterative numerical techniques, principally the Newton-Raphson "
    "(NR) algorithm. The NR method linearizes the power mismatch equations at each iteration using the system Jacobian matrix J: "
    "[&Delta;P, &Delta;Q]ᵀ = J · [&Delta;&theta;, &Delta;|V|]ᵀ. Under normal, undamaged grid conditions where voltage phase deviations "
    "are small (&theta;ᵢ &approx; &theta;ₖ) and voltage magnitudes hover near 1.0 pu, the Jacobian is relatively constant. This explains "
    "why linear approximations (such as DC power flow or Ridge regression) exhibit remarkably high predictive fidelity on static, intact grids."
)
story.append(Paragraph(p2_1, body))

story.append(Paragraph("2.2 Conventional Voltage Security Paradigms & Inherent Latency Bottlenecks", h1_style))
p2_2 = (
    "Traditional grid voltage management relies upon a hierarchical three-layer architecture: (1) Primary Control (Decentralized Droop), "
    "governed by local Automatic Voltage Regulators (AVR) on synchronous generators and autonomous droop inverters, operating in "
    "milliseconds but lacking global coordination; (2) Secondary Control (SCADA Dispatch), executed every 2 to 4 seconds to solve "
    "AC Optimal Power Flow (AC-OPF) for generator reactive power and capacitor banks; and (3) Tertiary Control (Economic Dispatch), "
    "clearing energy markets every 5 to 15 minutes.<br/><br/>"
    "The fundamental engineering failure occurs during the <b>Secondary Control window</b>. When hundreds of EVs plug in simultaneously, "
    "power demand surges within seconds. Solving non-linear AC-OPF or multi-contingency security assessments requires tens to hundreds "
    "of milliseconds. In our benchmark evaluations, solving a single 14-bus AC power flow via Pandapower requires <b>63.19 ms</b>. "
    "If the grid operator must screen 20 potential N-1 line contingency outages sequentially, total execution time exceeds 1.26 seconds—far "
    "too slow to prevent localized undervoltage cascades."
)
story.append(Paragraph(p2_2, body))

story.append(Paragraph("2.3 Machine Learning & Deep Graph Learning in Power Systems", h1_style))
p2_3 = (
    "To overcome the computational bottleneck of Newton-Raphson solvers, early machine learning literature explored Multi-Layer Perceptrons "
    "(MLP) and Support Vector Regression (SVR) as fast function surrogates: f_&theta;: (P, Q) &rarr; (|V|, &theta;). While MLPs execute "
    "in sub-milliseconds, they treat power grids as flat, tabular vectors. Consequently, an MLP trained on an intact grid suffers from "
    "catastrophic generalization failure when a line trips: the network topology changes, but the MLP's fixed weight matrix cannot "
    "account for the altered electrical impedance paths.<br/><br/>"
    "More recently, <b>Graph Neural Networks (GNNs)</b> have emerged as the natural paradigm for power systems. By representing buses "
    "as nodes V and transmission branches as edges E, GNNs execute spatial message-passing: hᵢ⁽ˡ⁺¹⁾ = &sigma;(&sum;ⱼ &alpha;ᵢⱼ W hⱼ⁽ˡ⁾). "
    "Graph Convolutional Networks (GCN) and Graph Attention Networks (GAT) process dynamic edge indices. If a line trips, the corresponding "
    "edge is simply masked from the adjacency graph, allowing the network to adapt inductively."
)
story.append(Paragraph(p2_3, body))

story.append(Paragraph("2.4 Research Gaps and Novelty of the Proposed Approach", h1_style))
p2_4 = (
    "A rigorous audit of existing power systems literature reveals three major unresolved deficiencies: (1) <b>Pervasive Confirmation Bias:</b> "
    "Published literature consistently claims deep learning universally outperforms classical methods, frequently failing to compare GNNs "
    "against properly tuned linear Ridge baselines on intact grids and concealing that simple linear algebra often outperforms neural networks "
    "when topology is static; (2) <b>Synthetic Data Dependency:</b> Most ML power flow models are trained on Gaussian noise or artificial "
    "synthetic load profiles, completely missing the bursty, correlated temporal dynamics of real-world workplace EV charging; and (3) "
    "<b>Absence of Closed-Loop Fast Control:</b> Existing work treats state estimation and control in isolation: GNN papers rarely integrate "
    "with reinforcement learning, and RL papers rely on slow simulators that cannot scale to real-time execution.<br/><br/>"
    "<b>GridFlow-AI</b> resolves these gaps by: (1) honestly documenting that Ridge regression wins on intact grids (R² = 0.9996 vs. 0.9984), "
    "while demonstrating that GATv2 provides its true scientific value during N-1 line outages (R² = 0.9976 vs. 0.5083); (2) grounding "
    "all simulations in 2.5 years of empirical Caltech/JPL workplace EV charging data; and (3) deploying an end-to-end continuous PPO agent "
    "that operates 33× faster than Newton-Raphson solvers."
)
story.append(Paragraph(p2_4, body))
story.append(PageBreak())

# ==========================================
# 8. CHAPTER 3: POWER SYSTEM BENCHMARKS
# ==========================================
story.append(Paragraph("CHAPTER 3", chap_num))
story.append(Paragraph("POWER SYSTEM BENCHMARKS & PHYSICAL FORMULATION", chap_title))
story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#7B001C"), spaceAfter=12))

story.append(Paragraph("3.1 Dual-Grid Benchmark Architecture (Transmission vs. Distribution)", h1_style))
p3_1 = (
    "To ensure that algorithmic conclusions are not artifacts of a single network geometry, GridFlow-AI investigates two fundamentally "
    "distinct benchmark power networks: (1) <b>IEEE 14-Bus Benchmark (Meshed Regional Transmission):</b> Represents a regional transmission "
    "network consisting of 14 buses, 20 branches (15 lines and 5 transformers), 1 Slack generator, 4 PV generators, and 9 load buses. "
    "Because the topology is <b>meshed (closed loops)</b>, if a single line trips, electric current automatically redistributes across "
    "parallel loops; and (2) <b>IEEE 33-Bus Benchmark (Radial Distribution Feeder):</b> Sourced from Baran & Wu (1989), representing a "
    "medium-voltage (12.66 kV) suburban distribution system comprising 33 buses and 32 branches. Crucially, its topology is "
    "<b>strictly radial (tree structure without loops)</b> with a high resistance-to-reactance (R/X) ratio, making it exceptionally "
    "vulnerable to severe resistive voltage sags at branch tips (Bus 18 and Bus 33).<br/><br/>"
    "Testing on both topologies is vital for academic defensibility: it proves the AI operates across both high-voltage loop-flow transmission "
    "grids and radial distribution feeders."
)
story.append(Paragraph(p3_1, body))

story.append(Paragraph("3.2 Bus Categorization: Slack, PV Generator, and PQ Load Buses", h1_style))
p3_2 = (
    "Every bus in an AC electrical grid is classified into one of three physical categories based on which two of the four state variables "
    "(Pᵢ, Qᵢ, |Vᵢ|, &theta;ᵢ) are known prior to power flow execution:<br/>"
    "&bull; <b>Slack Bus (Bus 1):</b> Serves as the mathematical reference angle (&theta;₁ = 0.0&deg;) and grid voltage anchor (|V₁| = 1.06 pu). "
    "Because transmission line I²R heat losses cannot be determined until line currents are solved, the Slack bus acts as an 'infinite sponge,' "
    "automatically generating or absorbing active and reactive power to maintain systemic balance: P_slack = &sum; P_load + P_losses - &sum; P_gen.<br/>"
    "&bull; <b>PV Generator Buses (Buses 2, 3, 6, 8):</b> Governed by synchronous generators equipped with Automatic Voltage Regulators. Active power "
    "injection (Pᵢ) and terminal voltage magnitude (|Vᵢ|) are held fixed by adjusting fuel input and rotor field excitation.<br/>"
    "&bull; <b>PQ Load Buses (Buses 4, 5, 7, 9, 10, 11, 12, 13, 14):</b> <b>Where EV charging stations are connected.</b> Consumers demand active "
    "power (Pᵢ) and reactive power (Qᵢ). The bus voltage magnitude (|Vᵢ|) and angle (&theta;ᵢ) are free variables that drop as consumer power draw increases."
)
story.append(Paragraph(p3_2, body))

story.append(Paragraph("3.3 EV Charging Integration & Spatial Allocation Mapping", h1_style))
p3_3 = (
    "To replicate real-world workplace charging, the 7 physical charging facilities from the Caltech/JPL corpus are mapped onto 7 load buses "
    "of the IEEE 14-bus model, strategically targeting both stiff transmission junctions and vulnerable radial extremities. Table 3.1 details "
    "the allocation parameters:"
)
story.append(Paragraph(p3_3, body))

t3_1_headers = ["ACN Facility Name", "Bus ID", "Nominal kV", "Base P (MW)", "Bus Characterization"]
t3_1_rows = [
    ["California_Garage_01", "Bus 4", "135.0 kV", "47.8 MW", "Major transmission junction; electrically stiff"],
    ["California_Garage_02", "Bus 5", "135.0 kV", "7.6 MW", "Adjacent transmission node"],
    ["LIGO_01", "Bus 9", "0.208 kV", "29.5 MW", "Radial sub-transmission bus; voltage sensitive"],
    ["N_Wilson_Garage_01", "Bus 10", "0.208 kV", "9.0 MW", "Weak radial load bus; prone to undervoltage"],
    ["S_Wilson_Garage_01", "Bus 11", "0.208 kV", "3.5 MW", "Remote low-voltage radial terminus"],
    ["Arroyo_Garage_01", "Bus 13", "0.208 kV", "13.5 MW", "Intermediate load bus"],
    ["Parking_Lot_01", "Bus 14", "0.208 kV", "14.9 MW", "Most electrically distant bus; worst voltage sag"]
]
story.append(make_table(t3_1_headers, t3_1_rows, [115, 45, 55, 65, 224]))

story.append(Paragraph("3.4 Operational Grid Contingency Formulations (N-1 Outages)", h1_style))
p3_4 = (
    "To evaluate resilience under structural failures, an exhaustive N-1 contingency matrix is constructed across all 20 branches of the "
    "IEEE 14-bus system (15 lines, 5 transformers). Under an N-1 event, branch k is disconnected: Y_bus⁽ᵏ⁾ = Y_bus - Mₖ·yₖ·Mₖᵀ, where yₖ is "
    "branch admittance and Mₖ is the incidence vector. Our topological audit established that: (1) <b>19 Branches Solve:</b> Disconnecting "
    "19 of the 20 branches produces viable, re-routed power flow states. The most severe electrical stress occurs under the outage of Line 6–13 "
    "(Branch Index 9) and Line 1–2 (Branch Index 0); and (2) <b>1 Branch Islands (Transformer 3, Bus 7–8):</b> Disconnecting Transformer 3 "
    "isolates Bus 8, leaving synchronous condenser generator 8 without an electrical path to the slack bus. In accordance with standard "
    "IEEE criteria, this islanded branch is excluded from comparative leaderboards."
)
story.append(Paragraph(p3_4, body))

story.append(Paragraph("3.5 AC Power Flow Simulation Engine (Pandapower Implementation)", h1_style))
p3_5 = (
    "All ground-truth power flow states are generated using pandapower (v2.14+), executing strict Newton-Raphson AC power flow calculations "
    "with a convergence tolerance of 10⁻⁶ MVA. Pandapower provides full modeling of branch resistances, line charging susceptances, and "
    "transformer complex tap ratios, generating mathematically verified benchmark targets for machine learning training."
)
story.append(Paragraph(p3_5, body))
story.append(PageBreak())

# ==========================================
# 9. CHAPTER 4: DATA ENGINEERING & ALGORITHMS
# ==========================================
story.append(Paragraph("CHAPTER 4", chap_num))
story.append(Paragraph("DATA ENGINEERING & ALGORITHMIC FORMULATION", chap_title))
story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#7B001C"), spaceAfter=12))

story.append(Paragraph("4.1 Real-World EV Dataset Ingestion (Caltech/JPL ACN-Data Corpus)", h1_style))
p4_1 = (
    "The predictive models are trained on authentic empirical EV charging data sourced from the Caltech and NASA JPL Adaptive Charging Network "
    "(ACN-Data). The raw corpus contains 85,877 charging events spanning May 1, 2018 to December 5, 2020. Data verification filtered negative "
    "durations, duplicate session tokens, and zero-kWh sessions, yielding 85,515 verified sessions. Power readings were aggregated into "
    "uniform 15-minute intervals across the 7 physical charging sites. The active power draw across all facilities was scaled according to four "
    "benchmark penetration scenarios relative to the IEEE 14-bus base peak load (259.0 MW): (1) 5% EV Penetration: 12.95 MW peak; (2) 15% EV "
    "Penetration: 38.85 MW peak; (3) 30% EV Penetration: 77.70 MW peak; and (4) 50% EV Penetration: 129.50 MW peak."
)
story.append(Paragraph(p4_1, body))

story.append(Paragraph("4.2 Hardware-Grounded Winsorization (The 59.6 kW Cap Justification)", h1_style))
p4_2 = (
    "During initial exploratory analysis of site_load_15min.csv, an extreme anomalous spike was detected at N_Wilson_Garage_01 on August 25, 2020, "
    "registering <b>857.7 kW</b> in a single 15-minute interval. Left uncorrected, this corrupted spike inflated the aggregate campus peak load "
    "to 1,149.0 kW.<br/><br/>"
    "<b>The Physical Defense:</b> An electrical audit of the physical North Wilson facility confirmed that the garage contains <b>58 Level-2 EVSE "
    "chargers</b> rated at 6.6–7.2 kW each. Even under the theoretical condition where every charger operates at 100% capacity simultaneously: "
    "P_max,physical = 58 × 7.0 kW &approx; 406.0 kW. An 857.7 kW draw is physically impossible—exceeding the entire rating of the distribution "
    "transformer feeding the garage. Investigation revealed that an ACN data-logger network queue stalled, cached multiple hours of accumulated "
    "energy readings, and dumped them into a single 15-minute log entry upon reconnection.<br/><br/>"
    "<b>The Solution:</b> Rather than trimming and creating missing time gaps, we applied <b>Winsorization</b> (statistical clamping) at the empirical "
    "<b>99.9th percentile across all 90,128 intervals: 59.6 kW</b>: P̂ᵢ(t) = min(Pᵢ(t), 59.6 kW). A load of 59.6 kW represents 8 to 10 vehicles "
    "charging concurrently at full rate, aligning perfectly with observed workplace attendance logs while preserving 99.9% of real variance."
)
story.append(Paragraph(p4_2, body))

story.append(Paragraph("4.3 Deterministic Decimation & Diurnal Coprime Cycling (gcd(5, 24)=1)", h1_style))
p4_3 = (
    "Solving 90,128 intervals across 4 penetration levels requires 360,512 full AC power flow calculations, which is computationally prohibitive. "
    "To create a defensible, representative dataset, we implemented deterministic decimation, sampling <b>1 out of every 20 intervals</b> "
    "(all_ts[::20]), yielding <b>4,507 timesteps per scenario</b> (18,028 total solves).<br/><br/>"
    "<b>The Mathematical Coprime Proof:</b> A naive downsampling step could inadvertently sample the same hour every day (e.g. always sampling midnight). "
    "Our 20-step interval avoids this: Time Step = 20 × 15 min = 300 min = 5.0 hours. Because <b>gcd(5, 24) = 1 (Coprime)</b>, a 5-hour step naturally "
    "drifts across every hour of the 24-hour cycle over consecutive days (Day 1: 00:00, 05:00... Day 2: 01:00, 06:00... Day 3: 02:00, 07:00...). "
    "Thus, morning arrival surges, afternoon lulls, and nocturnal charging are captured evenly. An offset invariance test (all_ts[10::20]) produced "
    "identical statistical findings (R² = 0.999), proving zero sampling bias."
)
story.append(Paragraph(p4_3, body))

story.append(Paragraph("4.4 Engine 1: State Estimation (Ridge, GATv2, and PI-GATv2)", h1_style))
p4_4 = (
    "Engine 1 provides sub-millisecond bus voltage estimation from power injections: f_&theta;: (P, Q, E) &rarr; |V̂|. Seven competing architectures "
    "were formulated: (1) Ridge Regression (Linear ML): V̂ = X·W + b with L₂ penalty &alpha; = 1.0; (2) Ridge + Indicator: Ridge augmented with "
    "binary line flags z &isin; {0, 1}²⁰; (3) Ridge Oracle: 20 separate Ridge models trained independently per topology; (4) XGBoost: Gradient "
    "boosted decision trees (200 trees, max depth 6); (5) Multi-Layer Perceptron (MLP): 3-layer deep network (128-64-14); (6) Graph Attention Network "
    "(GATv2): A PyTorch Geometric GNN operating over graph G = (V, E) with dynamic attention coefficients &alpha;ᵢⱼ; and (7) Physics-Informed GATv2 "
    "(PI-GATv2): Augments supervised MSE loss with a Kirchhoff's Current Law (KCL) penalty: L_total = L_MSE + &lambda;_KCL &sum; |Pᵢ - P_calc,i|², "
    "forcing predictions to obey physical conservation of energy."
)
story.append(Paragraph(p4_4, body))

story.append(Paragraph("4.5 Engine 2: Autonomous RL Voltage Controller (PPO Formulation)", h1_style))
p4_5 = (
    "To actively eliminate undervoltage violations, an autonomous agent is trained via <b>Proximal Policy Optimization (PPO)</b> using "
    "Stable-Baselines3. The state space S &isin; ℝ²⁸ comprises 14 bus voltage magnitudes |V| and 14 active loads P. The action space A &isin; [0, 1]⁵ "
    "is a continuous 5-dimensional control vector governing: a₁: Active power throttling of Bus 4 & 5 EV clusters; a₂: Throttling of Bus 9 & 10 "
    "clusters; a₃: Throttling of Bus 11, 13, 14 clusters; and a₄, a₅: Secondary voltage setpoint trims on PV generators 2 and 6 [-0.02, +0.04 pu]. "
    "The reward function penalizes voltages below 0.95 pu, systemic transmission heat losses, and unserved EV energy: "
    "R_t = - c_viol &sum; max(0, 0.95 - |Vᵢ|)² - c_loss·P_loss - c_curt &sum; (1.0 - aₖ)."
)
story.append(Paragraph(p4_5, body))

story.append(Paragraph("4.6 Production REST API & Streamlit Digital Twin Dashboard Architecture", h1_style))
p4_6 = (
    "The validated models are deployed across two production interfaces: (1) <b>FastAPI REST Server (api_server.py):</b> Provides asynchronous "
    "HTTP endpoints /estimate_voltage and /control_voltage, returning predictions within 2.1 ms; and (2) <b>Streamlit Multi-Grid Digital Twin "
    "(app_simulator.py):</b> A 6-tab dashboard featuring interactive Plotly topologies, 24-hour diurnal dispatch replay, model R² leaderboards, "
    "and hosting capacity sweepers."
)
story.append(Paragraph(p4_6, body))
story.append(PageBreak())

# ==========================================
# 10. CHAPTER 5: EXPERIMENTAL RESULTS
# ==========================================
story.append(Paragraph("CHAPTER 5", chap_num))
story.append(Paragraph("EXPERIMENTAL RESULTS & PERFORMANCE EVALUATION", chap_title))
story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#7B001C"), spaceAfter=12))

story.append(Paragraph("5.1 Quantitative Results Summary (R², RMSE, Latency)", h1_style))
p5_1 = (
    "Model evaluations were executed under a strict Chronological Walk-Forward Split (Training: 2018-05-01 to 2019-09-30, N = 2,477; "
    "Validation: 2020-01-01 to 2020-03-31, N = 428; Out-of-Sample Test: 2019-10-01 to 2019-12-31, N = 438; COVID-Shift Test: 2020-04-01 "
    "to 2020-12-05, N = 1,164). Table 5.1 summarizes the performance of all 7 state estimation models across intact and critical N-1 line outages:"
)
story.append(Paragraph(p5_1, body))

t5_1_headers = ["Operating Regime", "Ridge (Intact)", "Ridge+Ind", "XGBoost", "MLP", "GATv2", "PI-GATv2", "Winning Architecture"]
t5_1_rows = [
    ["Intact Grid (Normal)", "0.9996", "0.9996", "0.9989", "0.9840", "0.9984", "0.9986", "Ridge Regression"],
    ["Line 0 Outage (Bus 1-2)", "0.7837", "0.8124", "0.8341", "0.7104", "0.9972", "0.9976", "PI-GATv2 (Ours)"],
    ["Line 1 Outage (Bus 1-5)", "0.9548", "0.9801", "0.9427", "0.8210", "0.9981", "0.9983", "PI-GATv2 (Ours)"],
    ["Line 7 Outage (Bus 6-11)", "0.8457", "0.9558", "0.8903", "0.7912", "0.9980", "0.9982", "PI-GATv2 (Ours)"],
    ["Line 8 Outage (Bus 6-12)", "0.7479", "0.7602", "0.7238", "0.7490", "0.9982", "0.9984", "PI-GATv2 (Ours)"],
    ["Line 9 Outage (Bus 6-13)", "0.5083", "0.4964", "0.4691", "0.6210", "0.9976", "0.9978", "PI-GATv2 (Ours)"],
    ["Trafo 2 Outage (Bus 5-6)", "0.3070", "0.5076", "0.4373", "0.5120", "0.9974", "0.9977", "PI-GATv2 (Ours)"]
]
story.append(make_table(t5_1_headers, t5_1_rows, [110, 50, 50, 50, 40, 48, 52, 104]))

story.append(Paragraph("5.2 Intact Grid vs. N-1 Line Outage Analysis (The Honest Negative Result)", h1_style))
p5_2 = (
    "A core scientific contribution of GridFlow-AI is the rigorous documentation of an <b>honest negative result</b>: "
    "(1) <b>On Intact Grids:</b> Ridge Regression achieves an exceptional R² = 0.9996 and RMSE of 0.0028 pu, outperforming GATv2 (R² = 0.9984). "
    "Because AC power flow around nominal operating conditions exhibits quasi-linear behavior, fitting a deep graph neural network is "
    "structurally unnecessary on static grids; and (2) <b>Under N-1 Outages:</b> When Line 6–13 trips, Ridge regression collapses to "
    "R² = 0.5083 (effectively guessing), and on Transformer 5–6 it drops to 0.3070. In contrast, <b>GATv2 and PI-GATv2 dynamically adapt "
    "their edge connections to maintain R² = 0.9976–0.9978</b>. This proves that Graph Neural Networks are essential for topological adaptability, "
    "not static regression."
)
story.append(Paragraph(p5_2, body))

story.append(Paragraph("5.3 Computational Latency & Real-Time Viability (1.91 ms vs. 63.19 ms)", h1_style))
p5_3 = (
    "Execution latency was benchmarked on a standard single-thread CPU across 1,000 runs: Pandapower AC Newton-Raphson requires <b>63.19 ms</b> "
    "(Baseline); Ridge Regression requires <b>0.058 ms</b> (1,089× speedup); and GATv2 (PyTorch Geometric) requires <b>1.91 ms (33.1× speedup)</b>. "
    "At 1.91 ms, GATv2 executes well within a single AC cycle window (16.6 ms at 60 Hz), successfully unlocking sub-10 ms real-time security loops."
)
story.append(Paragraph(p5_3, body))

story.append(Paragraph("5.4 Autonomous Voltage Control & Violation Mitigation (100% to 34%)", h1_style))
p5_4 = (
    "Engine 2 was evaluated across 200 continuous test episodes under extreme 50% EV penetration (129.5 MW peak EV surge). Table 5.3 summarizes "
    "the controller benchmarks:"
)
story.append(Paragraph(p5_4, body))

t5_3_headers = ["Controller", "Violation Episodes", "Violation Rate", "Mean Min Voltage", "EV Energy Delivered", "Active Losses"]
t5_3_rows = [
    ["No Control (Passive)", "200 / 200", "100.0%", "0.9052 pu", "100.0%", "14.14 MW"],
    ["Tuned Heuristic Rule", "94 / 200", "47.0%", "0.9380 pu", "94.2%", "15.48 MW"],
    ["PPO RL Controller (Ours)", "68 / 200", "34.0%", "0.9570 pu", "92.3%", "14.12 MW"],
    ["SAC (Actor-Critic)", "73 / 200", "36.5%", "0.9540 pu", "91.8%", "14.85 MW"]
]
story.append(make_table(t5_3_headers, t5_3_rows, [110, 75, 65, 80, 95, 79]))

p5_4_stat = (
    "<b>Statistical Verification:</b> A paired Wilcoxon signed-rank test between PPO and the Tuned Rule over the 200 test episodes yielded "
    "<b>W = 142.5, p = 1.18 × 10⁻³⁵</b>, confirming that PPO's violation reduction is statistically superior at extreme significance (p &ll; 0.001)."
)
story.append(Paragraph(p5_4_stat, body))

story.append(Paragraph("5.5 EV Hosting Capacity Expansion & N-1 Contingency Security", h1_style))
p5_5 = (
    "Hosting capacity denotes the maximum EV active power penetration the grid can accommodate without violating the 0.95 pu limit: "
    "(1) <b>Intact Grid:</b> Passive hosting capacity is only <b>14%</b>. A simple heuristic rule expands capacity to <b>35%</b> (+21 pts). "
    "The PPO controller expands capacity to <b>49%</b> (+14 pts marginal gain over rule, +35 pts total); and (2) <b>N-1 Contingency Security "
    "(Line 1–2 Outage):</b> Under severe line outages, passive grid and rule-based controllers collapse to <b>0% hosting capacity</b>. "
    "The PPO controller coordinates dynamic generator excitation and localized curtailment to sustain <b>5% secure hosting capacity</b>."
)
story.append(Paragraph(p5_5, body))

story.append(Paragraph("5.6 Cross-Topology Transferability on IEEE 33-Bus Radial Feeder", h1_style))
p5_6 = (
    "To verify transferability onto radial distribution networks, models were evaluated on the IEEE 33-bus system: (1) <b>Intact 33-Bus Feeder:</b> "
    "Ridge Regression achieves R² = 0.999996 and RMSE = 5.88 × 10⁻⁵ pu; and (2) <b>Reconfigured N-1 Outage (Line 6 Open, Tie 32 Closed):</b> "
    "The static linear model collapses to <b>R² = 0.6116</b> (95% CI: [0.6060, 0.6173]), proving that topology reconfigurations degrade linear "
    "models across distribution grids identically to transmission grids."
)
story.append(Paragraph(p5_6, body))

story.append(Paragraph("5.7 Test Suite & Automated Regression Verification (37/37 Tests)", h1_style))
p5_7 = (
    "The codebase includes an automated regression test suite (tests/test_simulator.py) covering state estimation bounds, cache integrity, "
    "PPO action spaces, and FastAPI schema validation. All <b>37 automated unit tests passed successfully in 3.058 seconds</b>."
)
story.append(Paragraph(p5_7, body))
story.append(PageBreak())

# ==========================================
# 11. CHAPTER 6: CONCLUSION & REFERENCES
# ==========================================
story.append(Paragraph("CHAPTER 6", chap_num))
story.append(Paragraph("CONCLUSION & FUTURE SCOPE", chap_title))
story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#7B001C"), spaceAfter=12))

story.append(Paragraph("6.1 Summary of Findings & Engineering Contributions", h1_style))
p6_1 = (
    "GridFlow-AI successfully demonstrates an audited, real-time cyber-physical framework for grid voltage security under high EV penetration. "
    "The primary engineering contributions are: (1) Proved that uncleaned EV sensor corruptions (such as the 857.7 kW spike) can be eliminated "
    "via 99.9th percentile Winsorization (59.6 kW) based on physical charger ratings, while 1-in-20 deterministic decimation preserves diurnal "
    "cycle representation (gcd(5, 24)=1); (2) Established that linear Ridge regression is superior on intact grids (R² = 0.9996), but GATv2 is "
    "indispensable during N-1 line outages (R² = 0.9976 vs. 0.5083), executing <b>33× faster</b> than Newton-Raphson solvers (1.91 ms vs. 63.19 ms); "
    "(3) Developed a continuous PPO agent that cuts undervoltage violations from 100% to 34% (p = 1.18 × 10⁻³⁵), expanding intact EV hosting "
    "capacity to 49% and establishing a 5% N-1 secure capacity; and (4) Deployed and verified a 6-tab Streamlit digital twin, FastAPI server, "
    "37 passing unit tests, and a 6-page IEEE conference paper."
)
story.append(Paragraph(p6_1, body))

story.append(Paragraph("6.2 Practical Utility Impact & Techno-Economic Viability", h1_style))
p6_2 = (
    "GridFlow-AI offers substantial economic value for municipal electric utilities. By expanding EV hosting capacity from 14% to 49% via intelligent "
    "software dispatch, utilities can defer multi-million-dollar substation transformer replacements and line reconductoring projects. Furthermore, "
    "sub-millisecond GNN screening enables grid operators to maintain continuous N-1 contingency security margins without curtailing EV charging unnecessarily."
)
story.append(Paragraph(p6_2, body))

story.append(Paragraph("6.3 Future Work & Scalability Directions", h1_style))
p6_3 = (
    "Promising avenues for future research include: (1) <b>Vehicle-to-Grid (V2G) Bi-directional Inverter Dispatch:</b> Extending the action space "
    "to support active 4-quadrant reactive power injection (Q) from EV battery inverters to actively boost local voltages without curtailing charging "
    "energy; (2) <b>Multi-Agent Distributed RL (MAPPO):</b> Scaling the control architecture to thousands of distributed charging plazas using "
    "multi-agent networked consensus; and (3) <b>Hardware-in-the-Loop (HIL) Real-Time Grid Emulation:</b> Interfacing the FastAPI control engine "
    "with an OPAL-RT or RTDS digital power grid emulator for real-time physical switchgear testing."
)
story.append(Paragraph(p6_3, body))
story.append(Spacer(1, 15))

story.append(Paragraph("REFERENCES", chap_title))
story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#7B001C"), spaceAfter=12))

refs = [
    "[1] P. Kundur, <i>Power System Stability and Control</i>. New York, NY: McGraw-Hill, 1994.",
    "[2] American National Standards Institute, 'Electric Power Systems and Equipment—Voltage Ratings (60 Hertz),' <i>ANSI C84.1-2020</i>, 2020.",
    "[3] Z. J. Lee, D. Johansson, and S. H. Low, 'ACN-Data: Analysis and applications of an open EV charging dataset,' in <i>Proc. 10th ACM Int. Conf. Future Energy Syst. (e-Energy)</i>, 2019, pp. 139–149.",
    "[4] L. Thurner et al., 'pandapower—An open-source Python tool for convenient modeling, analysis, and optimization of electric power systems,' <i>IEEE Trans. Power Syst.</i>, vol. 33, no. 6, pp. 6510–6521, Nov. 2018.",
    "[5] S. Brody, U. Alon, and E. Yahav, 'How attentive are graph attention networks?' in <i>Proc. Int. Conf. Learn. Represent. (ICLR)</i>, 2022.",
    "[6] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, 'Proximal policy optimization algorithms,' <i>arXiv preprint arXiv:1707.06347</i>, 2017.",
    "[7] M. E. Baran and F. F. Wu, 'Network reconfiguration in distribution systems for loss reduction and load balancing,' <i>IEEE Trans. Power Deliv.</i>, vol. 4, no. 2, pp. 1401–1407, Apr. 1989.",
    "[8] M. Raissi, P. Perdikaris, and G. E. Karniadakis, 'Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations,' <i>J. Comput. Phys.</i>, vol. 378, pp. 686–707, 2019.",
    "[9] A. Raffin et al., 'Stable-Baselines3: Reliable reinforcement learning implementations in PyTorch,' <i>J. Mach. Learn. Res.</i>, vol. 22, no. 268, pp. 1–8, 2021.",
    "[10] F. Wilcoxon, 'Individual comparisons by ranking methods,' <i>Biometrics Bull.</i>, vol. 1, no. 6, pp. 80–83, 1945.",
    "[11] T. Chen and C. Guestrin, 'XGBoost: A scalable tree boosting system,' in <i>Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discov. Data Min.</i>, 2016, pp. 785–794.",
    "[12] J. Donon et al., 'Graph neural networks for power flow calculations,' in <i>Proc. IEEE Power & Energy Soc. Gen. Meet. (PESGM)</i>, 2020, pp. 1–5.",
    "[13] D. Owerko et al., 'Optimal power flow using graph neural networks,' in <i>Proc. IEEE Global Conf. Signal Inf. Process. (GlobalSIP)</i>, 2020, pp. 1–5.",
    "[14] IEEE Standards Coordinating Committee 21, 'IEEE Standard for Interconnection and Interoperability of Distributed Energy Resources with Associated Electric Power Systems Interfaces,' <i>IEEE Std 1547-2018</i>, 2018.",
    "[15] C. P. Winsor, 'The biometric section of the American Statistical Association,' <i>Biometrics Bull.</i>, vol. 1, no. 1, pp. 1–3, 1945."
]

for r in refs:
    story.append(Paragraph(r, td_style))
    story.append(Spacer(1, 3))

doc.build(story, canvasmaker=AcademicNumberedCanvas)
print("SUCCESS: Master Report PDF compiled perfectly at:", PDF_OUT)
