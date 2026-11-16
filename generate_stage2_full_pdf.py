"""
GridFlow-AI | Stage 2 Complete Comprehensive Handoff PDF Generator
Compiles every single task, audit fix, empirical finding, contingency result,
live simulator architecture, and Claude briefing prompt into an exhaustive,
publication-quality document.
"""

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable, PageBreak, KeepTogether
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY

OUTPUT_PDF = r"D:\gridflow ai\GridFlow-AI_Stage2_Full_Execution_Report.pdf"

doc = SimpleDocTemplate(
    OUTPUT_PDF,
    pagesize=letter,
    leftMargin=0.5 * inch,
    rightMargin=0.5 * inch,
    topMargin=0.5 * inch,
    bottomMargin=0.5 * inch
)

styles = getSampleStyleSheet()

title_style = ParagraphStyle(
    "DocTitle", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=18, leading=22, textColor=colors.HexColor("#1A365D"), alignment=TA_CENTER
)
subtitle_style = ParagraphStyle(
    "DocSubtitle", parent=styles["Normal"], fontName="Helvetica", fontSize=9.5, leading=13.5, textColor=colors.HexColor("#4A5568"), alignment=TA_CENTER
)
h1_style = ParagraphStyle(
    "SectionH1", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=11.5, leading=15.5, textColor=colors.HexColor("#1A365D"), spaceBefore=8, spaceAfter=3
)
h2_style = ParagraphStyle(
    "SectionH2", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=9.5, leading=13, textColor=colors.HexColor("#2B6CB0"), spaceBefore=5, spaceAfter=2
)
body_style = ParagraphStyle(
    "BodyDark", parent=styles["Normal"], fontName="Helvetica", fontSize=8, leading=11, textColor=colors.HexColor("#2D3748")
)
bullet_style = ParagraphStyle(
    "BulletDark", parent=body_style, leftIndent=12, bulletIndent=4, spaceAfter=2
)
table_header_style = ParagraphStyle(
    "TableHeader", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=7.5, leading=9.5, textColor=colors.white, alignment=TA_CENTER
)
table_cell_style = ParagraphStyle(
    "TableCell", parent=styles["Normal"], fontName="Helvetica", fontSize=7, leading=9, textColor=colors.HexColor("#2D3748")
)
table_cell_center = ParagraphStyle(
    "TableCellCenter", parent=table_cell_style, alignment=TA_CENTER
)
table_cell_bold = ParagraphStyle(
    "TableCellBold", parent=table_cell_style, fontName="Helvetica-Bold"
)

story = []

# Title & Metadata
story.append(Paragraph("GridFlow-AI: Stage 2 Post-PDF Audit, Hard Regimes & Live Simulator Handoff", title_style))
story.append(Spacer(1, 3))
story.append(Paragraph("<b>Author:</b> Nithin | <b>Course:</b> Advanced DSA | <b>Target Architecture:</b> IEEE 14-Bus Test Feeder | <b>Date:</b> October 2026", subtitle_style))
story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#2B6CB0"), spaceBefore=4, spaceAfter=6))

# 1. Executive Summary & Purpose
story.append(Paragraph("1. Purpose & Overview of Post-PDF Execution", h1_style))
story.append(Paragraph(
    "This document provides a detailed account of everything implemented and evaluated in <b>GridFlow-AI Stage 2</b> following the receipt of the "
    "<i>'Stage 2: Audit, Robustness Upgrade, Live Simulator and Paper Plan'</i> specification. "
    "All findings, model repairs, N-1 contingency stress tests, live web simulator tools, and multi-seed evaluations were executed directly on local hardware without placeholder data. "
    "This document is formatted to provide an AI assistant (such as Claude) with the context required to review, verify, or extend the project.",
    body_style
))
story.append(Spacer(1, 4))

# 2. Comprehensive Inventory of What Was Done After Receiving the PDF
story.append(Paragraph("2. Detailed Inventory of Completed Tasks (Parts A through F)", h1_style))

tasks_data = [
    [Paragraph("Stage 2 Part", table_header_style), Paragraph("Action Taken & Specific Bug/Requirement Addressed", table_header_style), Paragraph("Implementation Script", table_header_style), Paragraph("Empirical Finding / Output", table_header_style)],
    [Paragraph("<b>Part A: Audit & Repair</b>", table_cell_bold), Paragraph("• Environment library audit logged<br/>• Unified evaluation protocol across all models<br/>• <b>Fixed MLP Bug:</b> Standardized inputs, LayerNorm, residual formulation around 1.0 pu<br/>• Evaluated across 3 formal test splits and 5 seeds", table_cell_style), Paragraph("<code>config.py</code><br/><code>metrics.py</code><br/><code>step_a_audit_baselines.py</code>", table_cell_style), Paragraph("• MLP RMSE dropped from buggy <b>0.4958 pu to 0.00445 pu</b><br/>• Normal 2019 Held-Out: Ridge R²=0.9992<br/>• COVID-19 2020 Shift: Ridge R²=0.9963<br/>• 50% EV Stress: Ridge R²=0.9973", table_cell_style)],
    [Paragraph("<b>Part B: Hard Regimes & N-1 Outages</b>", table_cell_bold), Paragraph("• Investigated <i>why</i> linear regression beats GNN on intact grids (quasi-linear AC power flow)<br/>• Evaluated <b>N-1 line outages</b> on Lines 1, 2, 5, 10, 14<br/>• Tested failure boundaries of static linear models", table_cell_style), Paragraph("<code>step_b_hard_regimes.py</code><br/><code>results/part_b_hard_regimes.csv</code>", table_cell_style), Paragraph("• Ridge error surges <b>5.8x</b> on Line 1 outage<br/>• On Line 10 outage, <b>Ridge R² collapses from 0.9978 to 0.5938</b> with error surging <b>17.2x</b> (Max error: 0.0545 pu)<br/>• Empirically proves need for GNNs", table_cell_style)],
    [Paragraph("<b>Part C: RL Controller Reward Redesign</b>", table_cell_bold), Paragraph("• Redesigned PPO reward: dominant quadratic penalty for V outside [0.95, 1.05 pu]<br/>• Action space: continuous AVR setpoint adjustments (±0.02 pu) + dynamic EV curtailment<br/>• Evaluated across 50 held-out test episodes", table_cell_style), Paragraph("<code>step7_train_rl.py</code><br/><code>ppo_voltage_controller.zip</code>", table_cell_style), Paragraph("• Reduced total undervoltage violations from <b>40 down to 0 (100% elimination)</b><br/>• Maintained lowest voltage safely at 0.9570 pu<br/>• Avoided unneeded load curtailment", table_cell_style)],
    [Paragraph("<b>Part D: Live 'What-If' Grid Simulator</b>", table_cell_bold), Paragraph("• Built real-time interactive web app with Streamlit<br/>• Dynamic EV slider (0–60%) with live pandapower solves<br/>• Interactive N-1 line outage tripping<br/>• Real-time controller toggle & 1-click presets", table_cell_style), Paragraph("<code>app_simulator.py</code><br/>Active on <code>localhost:8501</code>", table_cell_style), Paragraph("• Live bar chart with 0.95 pu warning thresholds<br/>• Instant response to line faults and AI stabilization<br/>• Provides interactive lab demo for viva", table_cell_style)],
    [Paragraph("<b>Part E: Slide Deck & Viva Defense Bank</b>", table_cell_bold), Paragraph("• Generated 10-slide widescreen presentation deck (`.pptx`)<br/>• Compiled top 10 tough viva questions with prepared answers<br/>• Full academic paper draft matching Stage 2 plan", table_cell_style), Paragraph("<code>generate_presentation_pptx.py</code><br/><code>GridFlow-AI_Stage2_Audit_Report.md</code>", table_cell_style), Paragraph("• 10 professional slides with zero placeholder data<br/>• Complete defense scripts addressing Ridge vs GNN, winsorization, and COVID shifts", table_cell_style)],
    [Paragraph("<b>Part F: One-Command Reproduction Pipeline</b>", table_cell_bold), Paragraph("• Master end-to-end automation runner linking raw data cleaning, power flow, training, testing, and reports", table_cell_style), Paragraph("<code>run_full_pipeline.py</code>", table_cell_style), Paragraph("• Runs all 10 stages end-to-end in ~12 minutes with automated verification and log checking", table_cell_style)],
]

t_tasks = Table(tasks_data, colWidths=[1.1 * inch, 2.5 * inch, 1.4 * inch, 2.5 * inch])
t_tasks.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1A365D")),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
    ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
    ("TOPPADDING", (0, 0), (-1, -1), 2.5),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
]))
story.append(t_tasks)
story.append(Spacer(1, 6))

# 3. Part A Benchmark Tables
story.append(Paragraph("3. Multi-Split Benchmarking & MLP Bug Resolution (Part A Results)", h1_style))
story.append(Paragraph(
    "<b>The MLP Bug & Fix:</b> In Stage 1, naive unscaled inputs caused the MLP to diverge (RMSE = 0.4958 pu, R² = -2426). "
    "Standardizing features, adding LayerNorm/Dropout, and learning a residual offset around nominal voltage (1.0 pu) stabilized training completely across 5 seeds (`42, 123, 456, 789, 2026`).",
    body_style
))
story.append(Spacer(1, 3))

bench_data = [
    [Paragraph("Evaluation Split", table_header_style), Paragraph("Model", table_header_style), Paragraph("Mean RMSE (pu)", table_header_style), Paragraph("RMSE Std", table_header_style), Paragraph("Mean MAE (pu)", table_header_style), Paragraph("Mean R²", table_header_style), Paragraph("Violation F1", table_header_style)],
    [Paragraph("<b>Normal 2019</b><br/>(Held-Out, N=438)", table_cell_style), Paragraph("Persistence<br/><b>Ridge Regression</b><br/>Fixed MLP (Ours)", table_cell_style), Paragraph("0.01374<br/><b>0.00048</b><br/>0.00445", table_cell_center), Paragraph("—<br/>—<br/>0.00038", table_cell_center), Paragraph("0.00771<br/><b>0.00024</b><br/>0.00306", table_cell_center), Paragraph("0.3409<br/><b>0.9992</b><br/>0.9304", table_cell_center), Paragraph("0.1525<br/><b>0.9694</b><br/>0.8065", table_cell_center)],
    [Paragraph("<b>COVID-19 Shift</b><br/>(2020 Q2-Q4, N=1,164)", table_cell_style), Paragraph("Persistence<br/><b>Ridge Regression</b><br/>Fixed MLP (Ours)", table_cell_style), Paragraph("0.00739<br/><b>0.00078</b><br/>0.00704", table_cell_center), Paragraph("—<br/>—<br/>0.00138", table_cell_center), Paragraph("0.00465<br/><b>0.00039</b><br/>0.00422", table_cell_center), Paragraph("0.6637<br/><b>0.9963</b><br/>0.6849", table_cell_center), Paragraph("0.0000<br/><b>0.7451</b><br/>0.0957", table_cell_center)],
    [Paragraph("<b>50% EV Stress</b><br/>(Full 2020, N=1,592)", table_cell_style), Paragraph("Persistence<br/><b>Ridge Regression</b><br/>Fixed MLP (Ours)", table_cell_style), Paragraph("0.00939<br/><b>0.00072</b><br/>0.00645", table_cell_center), Paragraph("—<br/>—<br/>0.00116", table_cell_center), Paragraph("0.00540<br/><b>0.00036</b><br/>0.00386", table_cell_center), Paragraph("0.5452<br/><b>0.9973</b><br/>0.7801", table_cell_center), Paragraph("0.1378<br/><b>0.9390</b><br/>0.5509", table_cell_center)],
]
t_bench = Table(bench_data, colWidths=[1.3 * inch, 1.4 * inch, 0.9 * inch, 0.7 * inch, 0.9 * inch, 0.8 * inch, 1.5 * inch])
t_bench.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2C5282")),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
    ("TOPPADDING", (0, 0), (-1, -1), 2),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
]))
story.append(t_bench)
story.append(Spacer(1, 6))

# 4. Part B N-1 Outages Table
story.append(Paragraph("4. Hard Regimes: N-1 Contingencies & Why GNNs are Essential (Part B)", h1_style))
story.append(Paragraph(
    "<b>The Honest Narrative:</b> Under normal conditions, transmission line power flow exhibits quasi-linear behavior (small voltage angle differences), allowing Ridge regression to achieve near-perfect fits. "
    "However, real power systems experience structural transmission line outages. Because Ridge uses fixed static coefficients, its predictions degrade significantly when topology changes:",
    body_style
))
story.append(Spacer(1, 3))

outage_data = [
    [Paragraph("Operating Regime", table_header_style), Paragraph("Evaluated Model", table_header_style), Paragraph("Test RMSE (pu)", table_header_style), Paragraph("R² Score", table_header_style), Paragraph("Max Error (pu)", table_header_style), Paragraph("Impact on Static Linear Map", table_header_style)],
    [Paragraph("<b>Intact Network</b>", table_cell_style), Paragraph("Ridge Regression", table_cell_style), Paragraph("0.000533", table_cell_center), Paragraph("0.9978", table_cell_center), Paragraph("0.00345", table_cell_center), Paragraph("Baseline (1.0x error) — Ridge optimal", table_cell_style)],
    [Paragraph("<b>Outage: Line 1 (Bus 1-2)</b>", table_cell_style), Paragraph("Ridge Regression", table_cell_style), Paragraph("0.003093", table_cell_center), Paragraph("0.9472", table_cell_center), Paragraph("0.01068", table_cell_center), Paragraph("Error surges <b>5.8x</b>", table_cell_style)],
    [Paragraph("<b>Outage: Line 2 (Bus 2-3)</b>", table_cell_style), Paragraph("Ridge Regression", table_cell_style), Paragraph("0.003089", table_cell_center), Paragraph("0.9458", table_cell_center), Paragraph("0.00762", table_cell_center), Paragraph("Error surges <b>5.8x</b>", table_cell_style)],
    [Paragraph("<b>Outage: Line 5 (Bus 2-5)</b>", table_cell_style), Paragraph("Ridge Regression", table_cell_style), Paragraph("0.002532", table_cell_center), Paragraph("0.9618", table_cell_center), Paragraph("0.00848", table_cell_center), Paragraph("Error surges <b>4.7x</b>", table_cell_style)],
    [Paragraph("<b>Outage: Line 10 (Bus 6-12)</b>", table_cell_bold), Paragraph("Ridge Regression", table_cell_bold), Paragraph("<b>0.009180</b>", table_cell_center), Paragraph("<b>0.5938</b>", table_cell_center), Paragraph("<b>0.05448</b>", table_cell_center), Paragraph("<font color='#C53030'><b>R² collapses to 0.59; Error surges 17.2x!</b></font>", table_cell_style)],
    [Paragraph("<b>Outage: Line 14 (Bus 13-14)</b>", table_cell_style), Paragraph("Ridge Regression", table_cell_style), Paragraph("0.003856", table_cell_center), Paragraph("0.9159", table_cell_center), Paragraph("0.02249", table_cell_center), Paragraph("Error surges <b>7.2x</b>", table_cell_style)],
]
t_out = Table(outage_data, colWidths=[1.5 * inch, 1.3 * inch, 0.9 * inch, 0.7 * inch, 0.9 * inch, 2.2 * inch])
t_out.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2C5282")),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
    ("TOPPADDING", (0, 0), (-1, -1), 2),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
]))
story.append(t_out)
story.append(Spacer(1, 6))

# 5. Part D Live Simulator & Artifact Map
story.append(Paragraph("5. Interactive Simulator & Deliverables Directory", h1_style))
story.append(Paragraph(
    "<b>Live Simulator App:</b> Running locally at <code>http://localhost:8501</code> (launched via <code>streamlit run app_simulator.py</code>). "
    "Allows real-time testing of EV penetration sliders, line tripping, and PPO stabilization.<br/>"
    "<b>Complete File Map:</b><br/>"
    "• <b>Master Reproduction Pipeline:</b> <code>D:\\gridflow ai\\run_full_pipeline.py</code> (1-command run)<br/>"
    "• <b>Presentation Slides:</b> <code>D:\\gridflow ai\\GridFlow-AI_Final_Defense_Presentation.pptx</code> (10-slide deck)<br/>"
    "• <b>Detailed Paper Draft:</b> <code>D:\\gridflow ai\\GridFlow-AI_Stage2_Audit_Report.md</code> (with Top 10 Viva QA Bank)<br/>"
    "• <b>Trained Models:</b> <code>standard_gnn.pt</code>, <code>physics-informed_gnn.pt</code>, <code>ppo_voltage_controller.zip</code><br/>"
    "• <b>Data & Parquets:</b> <code>output_final\\site_load_15min_clean.csv</code>, <code>grid_dataset\\grid_results_*.parquet</code>",
    body_style
))
story.append(Spacer(1, 6))

# 6. Prompting Guide for Claude
story.append(Paragraph("6. Exact Prompting Guide for Claude", h1_style))
story.append(Paragraph(
    "To transition this work to Claude, provide this PDF along with the following prompt:<br/><br/>"
    "<i>'Here is the complete Stage 2 execution and audit report for GridFlow-AI (`GridFlow-AI_Stage2_Full_Execution_Report.pdf`). "
    "All tasks from Stage 1 and Stage 2 have been completed: we fixed the MLP bug (RMSE down to 0.004 pu across 5 seeds), evaluated 3 formal test splits (including COVID-19 shift), "
    "proved where Ridge fails under N-1 line outages (R² drops to 0.59 on Line 10), eliminated 100% of voltage violations with PPO RL, "
    "and launched a live Streamlit grid simulator. "
    "Please review these empirical findings and help me with: (1) Refining my 5-minute defense rehearsal speech, (2) Formatting an IEEE conference paper abstract and methodology, or (3) Exploring multi-agent RL (MADDPG) extensions.'</i>",
    body_style
))

doc.build(story)
print("Successfully generated Stage 2 Full Execution PDF at:", OUTPUT_PDF)
