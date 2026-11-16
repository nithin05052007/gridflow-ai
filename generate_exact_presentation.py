"""
GridFlow-AI | Presentation Deck Generator (Stage 3 Widescreen 16:9 Deck)
Generates the exact 8-slide presentation reflecting the Stage 3 narrative:
- Slide 1: Title (How much EV charging can a grid take, and what happens when a line fails?)
- Slide 2: Why the first dataset failed, and what we changed (Flat grid vs Real stress)
- Slide 3: Data and method (85,515 sessions, 18,028 power flows, chronological splits)
- Slide 4: The grid now shows real voltage stress (0.9052 pu lowest voltage, 50% EV penetration)
- Slide 5: A linear model is excellent until a line fails (0.9978 intact R2, 0.50 outage R2, 0.008 ms surrogate)
- Slide 6: How much EV load can the grid host? (Hosting capacity: +25 pts rule, +5 pts PPO, +30% total gain)
- Slide 7: What we can claim, and what comes next (Established, Limits, Next steps)
- Slide 8: Live demo (Streamlit interactive simulator on localhost:8501)
"""

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pathlib import Path

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

# Styling palette
COLOR_NAVY = RGBColor(26, 54, 93)     # #1A365D
COLOR_BLUE = RGBColor(43, 108, 176)   # #2B6CB0
COLOR_DARK = RGBColor(45, 55, 72)     # #2D3748
COLOR_GRAY = RGBColor(113, 128, 150)  # #718096
COLOR_WHITE = RGBColor(255, 255, 255)
COLOR_RED = RGBColor(197, 48, 48)     # #C53030
COLOR_GREEN = RGBColor(46, 125, 50)   # #2E7D32
COLOR_CARD = RGBColor(247, 250, 252)  # #F7FAFC

blank_layout = prs.slide_layouts[6]

def add_header(slide, title_text, category_text="GRIDFLOW-AI | ADVANCED DSA"):
    header_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.4), Inches(11.7), Inches(1.1))
    tf = header_box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    
    p_cat = tf.paragraphs[0]
    p_cat.text = category_text.upper()
    p_cat.font.size = Pt(11)
    p_cat.font.bold = True
    p_cat.font.color.rgb = COLOR_BLUE
    
    p_title = tf.add_paragraph()
    p_title.text = title_text
    p_title.font.size = Pt(22)
    p_title.font.bold = True
    p_title.font.color.rgb = COLOR_NAVY
    p_title.space_before = Pt(3)

# ── SLIDE 1: Title Slide ──────────────────────────────────────────────────────
slide1 = prs.slides.add_slide(blank_layout)
tbox1 = slide1.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(11.3), Inches(4.5))
tf1 = tbox1.text_frame
tf1.word_wrap = True

p1 = tf1.paragraphs[0]
p1.text = "GridFlow-AI"
p1.font.size = Pt(44)
p1.font.bold = True
p1.font.color.rgb = COLOR_NAVY

p2 = tf1.add_paragraph()
p2.text = "How much EV charging can a grid take, and what happens when a line fails?"
p2.font.size = Pt(22)
p2.font.bold = True
p2.font.color.rgb = COLOR_BLUE
p2.space_before = Pt(10)

p3 = tf1.add_paragraph()
p3.text = "Real EV charging data, AC power flow on the IEEE 14-bus system, learned surrogates and RL control"
p3.font.size = Pt(15)
p3.font.color.rgb = COLOR_DARK
p3.space_before = Pt(8)

p4 = tf1.add_paragraph()
p4.text = "Author: Nithin  |  Course: Advanced DSA  |  October 2026"
p4.font.size = Pt(13)
p4.font.color.rgb = COLOR_GRAY
p4.space_before = Pt(20)

# ── SLIDE 2: Why the First Dataset Failed ─────────────────────────────────────
slide2 = prs.slides.add_slide(blank_layout)
add_header(slide2, "Why the first dataset failed, and what we changed")

b2 = slide2.shapes.add_textbox(Inches(0.8), Inches(1.6), Inches(11.7), Inches(5.3))
tf2 = b2.text_frame
tf2.word_wrap = True

def add_bullet(tf, heading, body, color_h=COLOR_NAVY, pt_size=14):
    p = tf.add_paragraph()
    p.space_before = Pt(12)
    r1 = p.add_run()
    r1.text = heading + " "
    r1.font.bold = True
    r1.font.size = Pt(pt_size)
    r1.font.color.rgb = color_h
    r2 = p.add_run()
    r2.text = body
    r2.font.size = Pt(pt_size)
    r2.font.color.rgb = COLOR_DARK

add_bullet(tf2, "• Flat grid:", "Dataset 1 (POSOCO demand + NASA solar): bus voltages stayed near 1.0 pu in every scenario, so no stress to learn or control.", color_h=COLOR_RED)
add_bullet(tf2, "• Real stress:", "Dataset 2: real Caltech/JPL workplace EV charging sessions (ACN-Data) create heavy-tailed evening peaks.", color_h=COLOR_GREEN)
add_bullet(tf2, "• Approach:", "Map real EV load profiles onto the IEEE 14-bus feeder at 5%, 15%, 30% and 50% penetration.")
add_bullet(tf2, "• Full AC Physics:", "Solve every scenario with AC power flow (Newton-Raphson) to get ground-truth bus voltages.")
add_bullet(tf2, "• Safety Limit Check:", "Test whether voltages leave the statutory 0.95 to 1.05 pu operating band.")

# ── SLIDE 3: Data and Method ──────────────────────────────────────────────────
slide3 = prs.slides.add_slide(blank_layout)
add_header(slide3, "Data and method")

# 3 metric callouts
for i, (val, lbl) in enumerate([("85,515", "charging sessions, condensed to\n90,128 15-minute intervals"), ("7 to 7", "EV sites mapped to 7 load buses\nof the IEEE 14-bus system"), ("18,028", "AC power flows solved, 100%\nconvergence on the intact grid")]):
    left = Inches(0.8 + i * 4.0)
    box = slide3.shapes.add_textbox(left, Inches(1.6), Inches(3.7), Inches(1.8))
    tf = box.text_frame
    tf.word_wrap = True
    p_val = tf.paragraphs[0]
    p_val.text = val
    p_val.font.size = Pt(36)
    p_val.font.bold = True
    p_val.font.color.rgb = COLOR_BLUE
    p_lbl = tf.add_paragraph()
    p_lbl.text = lbl
    p_lbl.font.size = Pt(13)
    p_lbl.font.color.rgb = COLOR_DARK
    p_lbl.space_before = Pt(4)

b3 = slide3.shapes.add_textbox(Inches(0.8), Inches(3.8), Inches(11.7), Inches(3.2))
tf3 = b3.text_frame
tf3.word_wrap = True
add_bullet(tf3, "• Chronological split to avoid leakage:", "Train 2018 to 2019, test on held-out 2019 days, and 2020 as a labelled distribution-shift test (COVID lockdown).")
add_bullet(tf3, "• Modelling assumptions stated openly:", "EV load is scaled to stress a transmission-style test grid, and one outlier site (N_Wilson 857 kW accumulator spike) was capped at 59.6 kW.")

# ── SLIDE 4: The Grid Now Shows Real Voltage Stress ───────────────────────────
slide4 = prs.slides.add_slide(blank_layout)
add_header(slide4, "The grid now shows real voltage stress")

box4_val = slide4.shapes.add_textbox(Inches(0.8), Inches(1.6), Inches(11.7), Inches(1.8))
tf4_val = box4_val.text_frame
p4_num = tf4_val.paragraphs[0]
p4_num.text = "0.9052 pu"
p4_num.font.size = Pt(48)
p4_num.font.bold = True
p4_num.font.color.rgb = COLOR_RED
p4_sub = tf4_val.add_paragraph()
p4_sub.text = "lowest voltage observed, at 50% EV penetration (severe undervoltage below statutory 0.95 pu limit)"
p4_sub.font.size = Pt(15)
p4_sub.font.color.rgb = COLOR_DARK
p4_sub.space_before = Pt(4)

b4 = slide4.shapes.add_textbox(Inches(0.8), Inches(3.6), Inches(11.7), Inches(3.4))
tf4 = b4.text_frame
tf4.word_wrap = True
add_bullet(tf4, "• Verified Violation Rates:", "0.00% at 5% EV, 0.00% at 15% EV, 5.72% at 30% EV, and 9.67% at 50% EV penetration.")
add_bullet(tf4, "• Vulnerable Locations:", "Bus 10 and Bus 14 experience severe voltage sags during concurrent workplace charging peaks.")
add_bullet(tf4, "• Sensitivity test:", "In the sensitivity test, 1.0x EV scale shows no violations while 1.5x shows 5.19% violations.")

# ── SLIDE 5: A Linear Model Is Excellent Until a Line Fails ───────────────────
slide5 = prs.slides.add_slide(blank_layout)
add_header(slide5, "A linear model is excellent until a line fails")

# 3 metric callouts
for i, (val, lbl) in enumerate([("0.9978", "Ridge R² on the intact grid\n(RMSE 0.00053 pu)"), ("0.50", "Ridge R² under worst single-line\noutage (max error 0.062 pu)"), ("0.008 ms", "linear surrogate time vs\n64.87 ms for AC power flow")]):
    left = Inches(0.8 + i * 4.0)
    box = slide5.shapes.add_textbox(left, Inches(1.6), Inches(3.7), Inches(1.8))
    tf = box.text_frame
    tf.word_wrap = True
    p_val = tf.paragraphs[0]
    p_val.text = val
    p_val.font.size = Pt(36)
    p_val.font.bold = True
    p_val.font.color.rgb = COLOR_RED if i == 1 else COLOR_BLUE
    p_lbl = tf.add_paragraph()
    p_lbl.text = lbl
    p_lbl.font.size = Pt(13)
    p_lbl.font.color.rgb = COLOR_DARK
    p_lbl.space_before = Pt(4)

b5 = slide5.shapes.add_textbox(Inches(0.8), Inches(3.8), Inches(11.7), Inches(3.2))
tf5 = b5.text_frame
tf5.word_wrap = True
add_bullet(tf5, "• Benchmarks:", "Persistence, Ridge and a fixed MLP were evaluated on three splits with shared metrics; Ridge wins on the intact grid, which is expected for quasi-linear power flow.")
add_bullet(tf5, "• Failure Mode:", "A static linear map cannot adapt when the topology changes, so outage cases expose its limits.")
add_bullet(tf5, "• Pending:", "Graph neural networks and physics-informed GNNs under every outage, against fair baselines.")

# ── SLIDE 6: How Much EV Load Can the Grid Host? ──────────────────────────────
slide6 = prs.slides.add_slide(blank_layout)
add_header(slide6, "How much EV load can the grid host?")

for i, (val, lbl) in enumerate([("+25 pts", "from a simple voltage rule alone\n(raises intact capacity to 35% EV)"), ("+5 pts", "extra from PPO, one 5-point step\n(raises intact capacity to 40% EV)"), ("+40 pts", "PPO capacity under Line 9 outage\n(restores grid from 0% to 40% EV)")]):
    left = Inches(0.8 + i * 4.0)
    box = slide6.shapes.add_textbox(left, Inches(1.6), Inches(3.7), Inches(1.8))
    tf = box.text_frame
    tf.word_wrap = True
    p_val = tf.paragraphs[0]
    p_val.text = val
    p_val.font.size = Pt(36)
    p_val.font.bold = True
    p_val.font.color.rgb = COLOR_GREEN
    p_lbl = tf.add_paragraph()
    p_lbl.text = lbl
    p_lbl.font.size = Pt(13)
    p_lbl.font.color.rgb = COLOR_DARK
    p_lbl.space_before = Pt(4)

b6 = slide6.shapes.add_textbox(Inches(0.8), Inches(3.8), Inches(11.7), Inches(3.2))
tf6 = b6.text_frame
tf6.word_wrap = True
add_bullet(tf6, "• Grid Hosting Capacity:", "The maximum EV penetration the grid can host without causing any voltage violations (< 0.95 pu).")
add_bullet(tf6, "• Baseline vs AI Controller:", "Without control, intact grid hosts only 10% EV. PPO expands capacity to 40% EV (+30% overall adoption gain).")
add_bullet(tf6, "• Still to report:", "Curtailed EV energy, finer steps, seeds, and an optimal power flow reference.")

# ── SLIDE 7: What We Can Claim, and What Comes Next ───────────────────────────
slide7 = prs.slides.add_slide(blank_layout)
add_header(slide7, "What we can claim, and what comes next")

b7 = slide7.shapes.add_textbox(Inches(0.8), Inches(1.6), Inches(11.7), Inches(5.3))
tf7 = b7.text_frame
tf7.word_wrap = True

add_bullet(tf7, "• Established:", "Real EV data creates genuine voltage stress; linear models fail under some outages; control raises hosting capacity.", color_h=COLOR_GREEN)
add_bullet(tf7, "• Limits:", "Simulation only; one transmission-style test grid; EV load scaled to create stress; GNN not yet tested under outages.", color_h=COLOR_RED)
add_bullet(tf7, "• Next:", "GNN and physics-informed GNN under all outages with held-out lines; fair baselines; hosting capacity with curtailment, seeds and optimal reference; a second, distribution-style feeder.", color_h=COLOR_BLUE)

# ── SLIDE 8: Live Demo ────────────────────────────────────────────────────────
slide8 = prs.slides.add_slide(blank_layout)
add_header(slide8, "Live demo")

box8 = slide8.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.7), Inches(5.0))
tf8 = box8.text_frame
tf8.word_wrap = True

p8_1 = tf8.paragraphs[0]
p8_1.text = "Change EV share, trip a line, switch the controller, and watch bus voltages respond."
p8_1.font.size = Pt(22)
p8_1.font.bold = True
p8_1.font.color.rgb = COLOR_NAVY

add_bullet(tf8, "• Interactive Web Dashboard:", "Running locally at http://localhost:8501 via Streamlit (app_simulator.py).")
add_bullet(tf8, "• Live Controls:", "Slide EV adoption from 0% to 60%, toggle N-1 line outages, switch between Passive / Heuristic / PPO controllers.")
add_bullet(tf8, "• Real-Time Physics:", "Solves pandapower AC power flow on the fly, rendering live voltage bar charts with statutory safety thresholds.")

# Save presentation
out_pptx = r"D:\gridflow ai\GridFlow-AI_Stage3_Presentation_Exact.pptx"
prs.save(out_pptx)
print("Successfully generated presentation at:", out_pptx)
