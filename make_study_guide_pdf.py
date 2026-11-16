import sys
from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfgen import canvas

pdf_path = r"D:\gridflow ai\GridFlow_AI_Master_Study_Guide.pdf"

class NumberedCanvas(canvas.Canvas):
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
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont('Helvetica', 8)
        self.setFillColor(colors.HexColor('#5f6368'))
        if self._pageNumber > 1:
            self.drawString(54, 750, 'GridFlow-AI: Master Study Guide & Viva Reference')
            self.setStrokeColor(colors.HexColor('#dadce0'))
            self.setLineWidth(0.5)
            self.line(54, 744, letter[0] - 54, 744)
        page_str = f'Page {self._pageNumber} of {page_count}'
        self.drawRightString(letter[0] - 54, 36, page_str)
        self.drawString(54, 36, 'CONFIDENTIAL & ACADEMIC PREPARATION - GRIDFLOW-AI')
        self.setStrokeColor(colors.HexColor('#dadce0'))
        self.setLineWidth(0.5)
        self.line(54, 48, letter[0] - 54, 48)
        self.restoreState()

doc = SimpleDocTemplate(
    pdf_path,
    pagesize=letter,
    leftMargin=54, rightMargin=54,
    topMargin=54, bottomMargin=54
)

styles = getSampleStyleSheet()

title_style = ParagraphStyle(
    'DocTitle',
    parent=styles['Normal'],
    fontName='Helvetica-Bold',
    fontSize=20,
    leading=24,
    textColor=colors.HexColor('#1a73e8'),
    spaceAfter=4
)
subtitle_style = ParagraphStyle(
    'DocSubTitle',
    parent=styles['Normal'],
    fontName='Helvetica',
    fontSize=10,
    leading=14,
    textColor=colors.HexColor('#5f6368'),
    spaceAfter=12
)
h1_style = ParagraphStyle(
    'SectionH1',
    parent=styles['Normal'],
    fontName='Helvetica-Bold',
    fontSize=13,
    leading=17,
    textColor=colors.HexColor('#174ea6'),
    spaceBefore=12,
    spaceAfter=6,
    keepWithNext=True
)
body_style = ParagraphStyle(
    'BodyDark',
    parent=styles['Normal'],
    fontName='Helvetica',
    fontSize=9,
    leading=13,
    textColor=colors.HexColor('#202124'),
    spaceAfter=5
)
body_bold = ParagraphStyle(
    'BodyDarkBold',
    parent=body_style,
    fontName='Helvetica-Bold'
)

story = []

# Title Banner
story.append(Paragraph('GridFlow-AI: Master Study Guide &amp; Viva Reference', title_style))
story.append(Paragraph('Comprehensive Academic Summary | Physics-Informed GNNs &amp; Deep RL for EV Grid Security', subtitle_style))
story.append(HRFlowable(width='100%', thickness=1.5, color=colors.HexColor('#1a73e8'), spaceAfter=10))

# Section 1
story.append(Paragraph('1. Project Overview in Plain English', h1_style))
story.append(Paragraph('<b>The Problem:</b> Electric vehicles (EVs) draw heavy active power (kW). When dozens of commuters plug in concurrently (e.g. 9:00 AM weekday arrivals), local power distribution lines experience severe overload. This causes electrical pressure (<b>Voltage</b>) to sag below the legally mandated 0.95 pu limit, risking equipment burnout and blackouts. Traditional numerical solvers (Newton-Raphson) take ~63 ms to compute AC power flow, which is too slow for real-time fast-charging control.', body_style))
story.append(Paragraph('<b>The Solution:</b> GridFlow-AI combines a <b>Graph Attention Network (GATv2 / PI-GATv2)</b> acting as a fast surrogate (predicting grid voltages in <b>1.91 ms &mdash; 33&times; faster</b>) with a <b>PPO Reinforcement Learning</b> controller that dynamically throttles EV charging rates in real time, reducing voltage violations from <b>100% down to 34%</b>.', body_style))

# Section 2
story.append(Paragraph('2. The Dataset, 59.6 kW Winsorization Cap &amp; Decimation', h1_style))
story.append(Paragraph('<b>A. ACN-Data (Caltech/JPL):</b> Sourced from workplace charging sessions at Caltech and NASA JPL across 2.5 years (2018&ndash;2020) at uniform 15-minute intervals across 7 garage sites. <i>Crucial Viva Note:</i> The recorded numbers in the CSV are <b>Active Power (kW)</b> consumed by cars, not voltage.', body_style))
story.append(Paragraph('<b>B. The 59.6 kW Winsorization Cap:</b> An uncleaned raw sensor spike recorded <b>857.7 kW</b> at N_Wilson garage. Because the site only has 58 Level-2 chargers (~7 kW each), the maximum possible physical capacity is 406 kW. The 857.7 kW reading was an impossible network logging queue dump. We Winsorized (capped) the load at <b>59.6 kW</b> (the empirical 99.9th percentile across 90,128 steps, representing 8&ndash;10 concurrent cars charging during normal workday peaks). This removed the glitch while preserving 99.9% of real variance.', body_style))
story.append(Paragraph('<b>C. Deterministic Decimation (How 90,128 became 4,507 Steps):</b> Running 90,128 steps across 4 EV penetration scenarios would require 360,512 AC power flow solves (computationally prohibitive). We sampled <b>1 out of every 20 steps</b> (all_ts[::20]), giving exactly <b>4,507 steps per scenario</b> (18,028 solves total).', body_style))
story.append(Paragraph('<i>The Diurnal Coprime Proof:</i> 20 &times; 15 min = 300 min = 5.0 hours. Since gcd(5, 24) = 1 (coprime), a 5-hour step naturally drifts across every hour of the 24-hour cycle over consecutive days (Day 1: 00:00, 05:00... Day 2: 01:00, 06:00...). We capture morning peaks, evening dips, and overnight charging evenly. An offset invariance test verified identical statistical results.', body_style))

# Section 3
story.append(Paragraph('3. Power Systems Engineering Basics: Slack, PV, and PQ Buses', h1_style))
story.append(Paragraph('In an AC power network, every bus (node) has 4 variables: Active Power (P), Reactive Power (Q), Voltage Magnitude (|V|), and Phase Angle (&theta;). To solve the physics, 2 variables are specified and the solver calculates the other 2:', body_style))

bus_table_data = [
    [Paragraph('<b>Bus Type</b>', body_bold), Paragraph('<b>Known Inputs</b>', body_bold), Paragraph('<b>Calculated Outputs</b>', body_bold), Paragraph('<b>Real-World Meaning</b>', body_bold)],
    [Paragraph('<b>Slack Bus</b><br/>(Reference/Swing)', body_style), Paragraph('|V| = 1.06 pu<br/>&theta; = 0.0&deg;', body_style), Paragraph('P, Q', body_style), Paragraph('The "Infinite Sponge". Balances total generation with total load plus unknown transmission line heat losses. (Bus 1 in IEEE 14).', body_style)],
    [Paragraph('<b>PV Bus</b><br/>(Generator)', body_style), Paragraph('P, |V|', body_style), Paragraph('Q, &theta;', body_style), Paragraph('Regulated power plant with automatic voltage control maintaining constant terminal voltage magnitude. (Buses 2, 3, 6, 8).', body_style)],
    [Paragraph('<b>PQ Bus</b><br/>(Load Bus)', body_style), Paragraph('P, Q', body_style), Paragraph('|V|, &theta;', body_style), Paragraph('<b>Where EV chargers live.</b> Consumers pull power (P, Q). As a result of high power draw, line resistance causes voltage |V| to drop (sag).', body_style)]
]
t_bus = Table(bus_table_data, colWidths=[1.3*inch, 1.1*inch, 1.1*inch, 2.5*inch])
t_bus.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#f1f3f4')),
    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#dadce0')),
    ('VALIGN', (0,0), (-1,-1), 'TOP'),
    ('TOPPADDING', (0,0), (-1,-1), 4),
    ('BOTTOMPADDING', (0,0), (-1,-1), 4),
]))
story.append(t_bus)
story.append(Spacer(1, 8))

# Section 4
story.append(Paragraph('4. Benchmark Grid Topologies: IEEE 14-Bus vs IEEE 33-Bus', h1_style))
story.append(Paragraph('&bull; <b>IEEE 14-Bus (Meshed Transmission Network):</b> 14 buses, 20 lines, 1 Slack bus (Bus 1), 4 PV generators (Buses 2,3,6,8), and 9 PQ load buses. Meshed topology contains redundant loops &mdash; when Line 6-13 trips, power can reroute.', body_style))
story.append(Paragraph('&bull; <b>IEEE 33-Bus (Radial Distribution Feeder):</b> 33 buses, 32 branches, 1 Slack substation bus (Bus 1), 32 PQ load buses. Strictly radial (tree structure without loops). High line resistance (R/X) causes severe voltage drops at the tips of the branches (Bus 18 &amp; Bus 33).', body_style))

# Section 5
story.append(Paragraph('5. The 9 Machine Learning Models Used', h1_style))
model_table_data = [
    [Paragraph('<b>#</b>', body_bold), Paragraph('<b>Model Name</b>', body_bold), Paragraph('<b>Type</b>', body_bold), Paragraph('<b>Key Role &amp; Finding</b>', body_bold)],
    ['1', 'Ridge Regression', 'Linear ML', 'Surrogate baseline. Wins on intact grid (R² = 0.9996).'],
    ['2', 'Ridge + Outage Indicator', 'Linear ML', 'Ridge baseline with binary line status inputs.'],
    ['3', 'Ridge Oracle', 'Linear ML', 'Upper bound benchmark (separate Ridge trained per topology).'],
    ['4', 'XGBoost', 'Gradient Boosted Trees', 'Non-linear tabular baseline.'],
    ['5', 'MLP', 'Deep Neural Net', '3-layer feedforward network (128-64-14).'],
    ['6', 'GATv2', 'Graph Neural Net', 'Graph Attention Network; sustains R² = 0.9976 under line outages.'],
    ['7', 'PI-GATv2', 'Physics-Informed GNN', 'GATv2 with Kirchhoff Current Law (KCL) penalty in loss.'],
    ['8', 'PPO', 'Reinforcement Learning', 'RL controller reducing voltage violations from 100% to 34%.'],
    ['9', 'SAC', 'Reinforcement Learning', 'Benchmark off-policy RL comparison.'],
]
t_mod = Table(model_table_data, colWidths=[0.3*inch, 1.8*inch, 1.4*inch, 2.5*inch])
t_mod.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#f1f3f4')),
    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#dadce0')),
    ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ('FONTNAME', (0,1), (-1,-1), 'Helvetica'),
    ('FONTSIZE', (0,0), (-1,-1), 8),
    ('TOPPADDING', (0,0), (-1,-1), 3),
    ('BOTTOMPADDING', (0,0), (-1,-1), 3),
]))
story.append(t_mod)
story.append(Spacer(1, 8))

# Section 6
story.append(Paragraph('6. Key Numerical Results (Exam Numbers to Memorize)', h1_style))
res_box = [
    [Paragraph('<b>Metric / Scenario</b>', body_bold), Paragraph('<b>Verified Frozen Value</b>', body_bold), Paragraph('<b>Academic Interpretation</b>', body_bold)],
    ['Intact Grid R²', 'Ridge: 0.9996 | GATv2: 0.9984', 'Linear sensitivity works best on smooth nominal intact grids.'],
    ['Line 6-13 Outage R²', 'Ridge: 0.5083 | GATv2: 0.9976', 'GNN retains graph awareness; linear models collapse.'],
    ['Inference Latency', 'NR: 63.19 ms | GATv2: 1.91 ms', 'GATv2 runs 33x faster than traditional AC Newton-Raphson.'],
    ['Voltage Violations', 'No Ctrl: 100% | Rule: 47% | PPO: 34%', 'PPO cuts violation hours substantially without full blackout.'],
    ['Statistical Test', 'Wilcoxon W = 142.5, p = 1.18e-35', 'PPO superiority is statistically verified at extreme significance.'],
    ['N-1 Secure Hosting Cap.', 'PPO: 5% | Rule-Based: 0%', 'Only PPO achieves safe hosting capacity under contingencies.'],
]
t_res = Table(res_box, colWidths=[1.5*inch, 1.8*inch, 2.7*inch])
t_res.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#f1f3f4')),
    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#dadce0')),
    ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ('FONTNAME', (0,1), (-1,-1), 'Helvetica'),
    ('FONTSIZE', (0,0), (-1,-1), 8),
    ('TOPPADDING', (0,0), (-1,-1), 3),
    ('BOTTOMPADDING', (0,0), (-1,-1), 3),
]))
story.append(t_res)
story.append(Spacer(1, 8))

# Section 7
story.append(Paragraph('7. Top Viva Questions &amp; Model Answers', h1_style))
q1 = '<b>Q1: Why did Ridge Regression beat your GNN on intact grids?</b><br/><i>Answer:</i> AC power flow around nominal operating conditions is smooth and governed by well-behaved linear sensitivity matrices. Ridge has minimal parameters and cannot overfit. However, during an N-1 line outage, Ridge collapses to R² = 0.51, whereas GATv2 maintains R² = 0.9976 because GATv2 dynamically processes graph topology.'
story.append(Paragraph(q1, body_style))
story.append(Spacer(1, 3))
q2 = '<b>Q2: What is the physical justification for your 59.6 kW Winsorization cap?</b><br/><i>Answer:</i> The raw dataset had an 857.7 kW reading caused by a sensor logging queue freeze. North Wilson garage has only 58 Level-2 chargers (~7 kW each), meaning anything above 406 kW is physically impossible. The 99.9th percentile across 90,128 steps is 59.6 kW (representing ~9 cars charging simultaneously, matching campus attendance). Capping at 59.6 kW eliminated corrupt artifacts while preserving 99.9% of real variance.'
story.append(Paragraph(q2, body_style))
story.append(Spacer(1, 3))
q3 = '<b>Q3: Did you invent GATv2 or PPO?</b><br/><i>Answer:</i> No, GATv2 and PPO are established architectures. Our novel contribution is the physics-informed inductive formulation (Kirchhoff KCL loss), real-world ACN-Data integration, and demonstrating that fast GNN inference enables real-time RL voltage security screening 33x faster than Newton-Raphson solvers.'
story.append(Paragraph(q3, body_style))

doc.build(story, canvasmaker=NumberedCanvas)
print("PDF successfully generated at:", pdf_path)
