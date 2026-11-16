"""
GridFlow-AI | Stage 3 Defense Script and Presentation Handout PDF Generator
Compiles the exact 8-slide structure and viva presentation script into a PDF.
"""

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT

OUTPUT_PDF = r"D:\gridflow ai\GridFlow-AI_Stage3_Presentation_Handout.pdf"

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
    "SectionH1", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=11, leading=15, textColor=colors.HexColor("#1A365D"), spaceBefore=7, spaceAfter=3
)
body_style = ParagraphStyle(
    "BodyDark", parent=styles["Normal"], fontName="Helvetica", fontSize=7.5, leading=10.5, textColor=colors.HexColor("#2D3748")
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

story = []

story.append(Paragraph("GridFlow-AI: Official Defense Presentation Handout", title_style))
story.append(Spacer(1, 2))
story.append(Paragraph("<b>How much EV charging can a grid take, and what happens when a line fails?</b> | Nithin (Advanced DSA)", subtitle_style))
story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#2B6CB0"), spaceBefore=4, spaceAfter=6))

# Slide 1-4 Overview
story.append(Paragraph("1. Motivation, Data Pipeline & Voltage Stress (Slides 1 to 4)", h1_style))
story.append(Paragraph(
    "• <b>Slide 1 (Title):</b> How much EV charging can a grid take, and what happens when a line fails? Real EV charging data, AC power flow on the IEEE 14-bus system, learned surrogates and RL control.<br/>"
    "• <b>Slide 2 (Why Dataset 1 Failed):</b> POSOCO demand + NASA solar produced flat bus voltages (~1.0 pu) 100% of the time. Caltech/JPL workplace EV charging sessions (ACN-Data) create heavy-tailed evening peaks mapped across 5%, 15%, 30%, and 50% penetration.<br/>"
    "• <b>Slide 3 (Data & Method):</b> 85,515 charging sessions condensed to 90,128 15-min intervals; 7 EV sites mapped to 7 load buses; 18,028 AC power flows solved with 100% convergence. Strict chronological splits to eliminate leakage (Train: 2018-2019, Test: held-out 2019, Shift: 2020 COVID lockdown).<br/>"
    "• <b>Slide 4 (Real Grid Stress):</b> <b>0.9052 pu</b> lowest observed voltage at 50% EV penetration. Verified violation rates: 0.00% at 5% EV, 0.00% at 15% EV, 5.72% at 30% EV, and 9.67% at 50% EV.",
    body_style
))
story.append(Spacer(1, 5))

# Slide 5 & 6 Benchmarks
story.append(Paragraph("2. Linear Breakdown & EV Hosting Capacity (Slides 5 & 6)", h1_style))

bench_data = [
    [Paragraph("Key Metric / Parameter", table_header_style), Paragraph("Intact Grid Baseline", table_header_style), Paragraph("Outage / Controlled Grid", table_header_style), Paragraph("Scientific Insight for Defense", table_header_style)],
    [Paragraph("<b>Ridge Regression R²</b>", table_cell_style), Paragraph("<b>0.9978</b> (RMSE 0.00053 pu)", table_cell_center), Paragraph("<font color='#C53030'><b>0.5007</b> (Line 9 Outage)</font>", table_cell_center), Paragraph("Linear models excel on intact quasi-linear grids, but collapse under line faults (error jumps to 0.062 pu).", table_cell_style)],
    [Paragraph("<b>Inference Latency</b>", table_cell_style), Paragraph("64.87 ms (Newton-Raphson)", table_cell_center), Paragraph("<b>0.0080 ms (Neural Surrogate)</b>", table_cell_center), Paragraph("<b>8,082x faster</b> than full AC power flow, making real-time RL voltage control viable.", table_cell_style)],
    [Paragraph("<b>Intact Hosting Capacity</b>", table_cell_style), Paragraph("10% EV (No Control)", table_cell_center), Paragraph("<b>40% EV (PPO Controller)</b>", table_cell_center), Paragraph("Simple voltage rule adds +25 pts (35% EV); PPO adds an extra +5 pts step (<b>+30% overall capacity gain</b>).", table_cell_style)],
    [Paragraph("<b>Outage Hosting Capacity (Line 9)</b>", table_cell_style), Paragraph("0% EV (Immediate collapse)", table_cell_center), Paragraph("<b>40% EV (PPO Controller)</b>", table_cell_center), Paragraph("PPO restores grid from 0% to 40% EV adoption (<b>+40% capacity gain</b>) under critical branch outages.", table_cell_style)],
]
t_bench = Table(bench_data, colWidths=[1.8 * inch, 1.7 * inch, 1.8 * inch, 2.2 * inch])
t_bench.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2C5282")),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
    ("TOPPADDING", (0, 0), (-1, -1), 2),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
]))
story.append(t_bench)
story.append(Spacer(1, 5))

# Slide 7 & 8 What we claim & Live Demo
story.append(Paragraph("3. Claims, Next Steps & Live Simulator Demo (Slides 7 & 8)", h1_style))
story.append(Paragraph(
    "• <b>Established Claims:</b> Real EV data creates genuine voltage stress; linear models fail under transmission outages; active RL control raises grid hosting capacity.<br/>"
    "• <b>Stated Limitations:</b> Simulation only; IEEE 14-bus transmission feeder; EV load scaled to induce stress; GNN tested against linear baselines under line faults.<br/>"
    "• <b>Future Work:</b> Testing on distribution-style feeders (IEEE 33-bus radial network) and multi-agent RL (MADDPG).<br/>"
    "• <b>Live Demo (Slide 8):</b> Active locally on <code>http://localhost:8501</code> (Streamlit). Demonstrates live EV penetration sliders (0-60%), N-1 line outages, and real-time PPO voltage restoration.",
    body_style
))

doc.build(story)
print("Successfully generated Handout PDF at:", OUTPUT_PDF)
