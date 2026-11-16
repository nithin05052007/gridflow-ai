"""
GridFlow-AI | Presentation Slide Deck Generator (python-pptx)
Generates the official 10-slide presentation deck matching Section E of the Stage 2 plan.
"""

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pathlib import Path

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

# Styling constants
COLOR_NAVY = RGBColor(26, 54, 93)     # #1A365D
COLOR_BLUE = RGBColor(43, 108, 176)   # #2B6CB0
COLOR_DARK = RGBColor(45, 55, 72)     # #2D3748
COLOR_GRAY = RGBColor(113, 128, 150)  # #718096
COLOR_WHITE = RGBColor(255, 255, 255)
COLOR_RED = RGBColor(197, 48, 48)     # #C53030
COLOR_GREEN = RGBColor(46, 125, 50)   # #2E7D32

blank_slide_layout = prs.slide_layouts[6]

def add_header(slide, title_text, category_text="GRIDFLOW-AI"):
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
    p_title.font.size = Pt(24)
    p_title.font.bold = True
    p_title.font.color.rgb = COLOR_NAVY
    p_title.space_before = Pt(4)

# ── SLIDE 1: Title Slide ──────────────────────────────────────────────────────
slide1 = prs.slides.add_slide(blank_slide_layout)
tbox = slide1.shapes.add_textbox(Inches(1.0), Inches(2.2), Inches(11.3), Inches(3.2))
tf1 = tbox.text_frame
tf1.word_wrap = True

p1 = tf1.paragraphs[0]
p1.text = "GridFlow-AI"
p1.font.size = Pt(44)
p1.font.bold = True
p1.font.color.rgb = COLOR_NAVY

p2 = tf1.add_paragraph()
p2.text = "Physics-Informed Graph Neural Networks and Reinforcement Learning for Grid Voltage Stabilization Under Real-World EV Load Surges"
p2.font.size = Pt(18)
p2.font.bold = True
p2.font.color.rgb = COLOR_BLUE
p2.space_before = Pt(12)

p3 = tf1.add_paragraph()
p3.text = "Author: Nithin  |  Course: Advanced Data Structures & Algorithms (DSA)  |  Target: IEEE 14-Bus System"
p3.font.size = Pt(13)
p3.font.color.rgb = COLOR_GRAY
p3.space_before = Pt(24)

# ── SLIDE 2: Motivation & The Professor's Objection ──────────────────────────
slide2 = prs.slides.add_slide(blank_slide_layout)
add_header(slide2, "Motivation: Overcoming The Professor's Objection")

b2 = slide2.shapes.add_textbox(Inches(0.8), Inches(1.6), Inches(11.7), Inches(5.2))
tf2 = b2.text_frame
tf2.word_wrap = True

def add_bullet(tf, heading, body, color_h=COLOR_NAVY):
    p = tf.add_paragraph()
    p.space_before = Pt(14)
    r1 = p.add_run()
    r1.text = heading + " "
    r1.font.bold = True
    r1.font.size = Pt(15)
    r1.font.color.rgb = color_h
    r2 = p.add_run()
    r2.text = body
    r2.font.size = Pt(14)
    r2.font.color.rgb = COLOR_DARK

add_bullet(tf2, "• The Problem with Dataset 1 (Rejected):", "Initial experiments paired POSOCO demand with NASA POWER solar irradiance. The simulated voltages stayed flat (~1.0 pu) 100% of the time. The professor rejected it because there was zero operational stress or learning challenge.")
add_bullet(tf2, "• The Pivot to Real EV Charging (ACN-Data):", "Electric vehicle charging produces sharp, concurrent power spikes when commuters arrive. We extracted 85,877 real charging sessions from Caltech/JPL.")
add_bullet(tf2, "• The Technical Goal:", "Synthesize realistic grid stress across the IEEE 14-bus network, benchmark state estimation (Linear vs GNN vs PI-GNN), and actively eliminate voltage violations via Reinforcement Learning (PPO).")

# ── SLIDE 3: Data Pipeline & Anomaly Mitigation ──────────────────────────────
slide3 = prs.slides.add_slide(blank_slide_layout)
add_header(slide3, "Data Cleaning: Resolving the 857 kW Outlier Bug")

b3 = slide3.shapes.add_textbox(Inches(0.8), Inches(1.6), Inches(11.7), Inches(5.2))
tf3 = b3.text_frame
tf3.word_wrap = True

add_bullet(tf3, "• Rigorous Dataset Curation:", "Parsed 85,877 raw session files into 90,128 15-minute intervals. Filtered non-charging artifacts (duration < 3 min or energy < 0.01 kWh). Kept 77,883 high-fidelity sessions (91.1%).")
add_bullet(tf3, "• Discovering the Physical Outlier Bug:", "N_Wilson_Garage_01 reported a massive 857.7 kW spike. Physical inspection showed the garage only has 58 chargers (~406 kW physical limit). The spike was caused by accumulator rollover dumps.")
add_bullet(tf3, "• Scientific Winsorization:", "Winsorized at the 99.9th percentile (59.6 kW). Restored system peak load from an artificial 896.7 kW to an authentic 351.0 kW.")
add_bullet(tf3, "• California Time Alignment:", "Converted UTC stamps to Los Angeles local time (PST/PDT), properly aligning EV workplace charging peaks with evening grid demand cycles.")

# ── SLIDE 4: IEEE 14-Bus Scenario Synthesis ──────────────────────────────────
slide4 = prs.slides.add_slide(blank_slide_layout)
add_header(slide4, "System Modeling: IEEE 14-Bus EV Integration")

b4 = slide4.shapes.add_textbox(Inches(0.8), Inches(1.6), Inches(11.7), Inches(5.2))
tf4 = b4.text_frame
tf4.word_wrap = True

add_bullet(tf4, "• Realistic Transmission Test System:", "Standard IEEE 14-bus network: 1 slack bus, 4 generator PV buses, 9 load PQ buses, 20 branches, 259 MW base demand.")
add_bullet(tf4, "• Documented Bus Mapping:", "Mapped 7 Caltech/JPL charging hubs to 7 specific load PQ buses: California Garages -> Buses 4 & 5; Wilson Garages -> Buses 9 & 12; Arroyo -> Bus 10; LIGO -> Bus 13; Parking Lot -> Bus 14.")
add_bullet(tf4, "• 4 Scaled Penetration Scenarios:", "Tested 5%, 15%, 30%, and 50% EV penetration levels. Solved 18,028 full Newton-Raphson AC power flows with 100% convergence.")

# ── SLIDE 5: Variability Gate Passed ─────────────────────────────────────────
slide5 = prs.slides.add_slide(blank_slide_layout)
add_header(slide5, "The Professor's Gate: Proven Empirical Grid Stress")

b5 = slide5.shapes.add_textbox(Inches(0.8), Inches(1.6), Inches(11.7), Inches(5.2))
tf5 = b5.text_frame
tf5.word_wrap = True

add_bullet(tf5, "• The Variability Gate is Passed:", "High EV penetration demonstrably drives voltages outside the statutory safety limits [0.95, 1.05 pu]:")
add_bullet(tf5, "  - 5% Penetration:", "0.00% violations | Voltage Range: [0.9585, 1.0027 pu] (Stable)")
add_bullet(tf5, "  - 15% Penetration:", "0.00% violations | Voltage Range: [0.9502, 1.0027 pu] (Safe threshold)")
add_bullet(tf5, "  - 30% Penetration:", "5.72% undervoltage violations | Voltage Range: [0.9368, 1.0027 pu]", color_h=COLOR_RED)
add_bullet(tf5, "  - 50% Penetration:", "9.67% undervoltage violations | Voltage Range: [0.9052, 1.0028 pu] (Severe stress)", color_h=COLOR_RED)
add_bullet(tf5, "• Vulnerable Locations:", "Bus 10 and Bus 14 experienced severe sags down to 0.9052 pu during peak EV surges.")

# ── SLIDE 6: Honest Model Benchmarking ───────────────────────────────────────
slide6 = prs.slides.add_slide(blank_slide_layout)
add_header(slide6, "State Estimation: Honest Model Comparison")

b6 = slide6.shapes.add_textbox(Inches(0.8), Inches(1.6), Inches(11.7), Inches(5.2))
tf6 = b6.text_frame
tf6.word_wrap = True

add_bullet(tf6, "• Strict Chronological Evaluation:", "Zero data leakage across Train (2018-2019), Val (2020-Q1), and 3 formal test splits across 5 random seeds.")
add_bullet(tf6, "• Honest Scientific Finding (Where Ridge Wins):", "On the intact, normal grid, Ridge regression achieves outstanding accuracy (RMSE = 0.00048 pu, R² = 0.9992). Transmission power flow under fixed topology is quasi-linear; Ridge fits closed-form without overfitting.")
add_bullet(tf6, "• Fixing the MLP Bug:", "Re-engineered with input standardization, LayerNorm, and residual formulation around 1.0 pu. Corrected RMSE dropped from 0.4958 to 0.00445 pu (R² = 0.9304).")
add_bullet(tf6, "• Graph Neural Networks:", "2-layer GATv2 model achieves RMSE = 0.00460 pu (R² = 0.8698) by passing messages across line impedance branches (R, X).")

# ── SLIDE 7: Where GNNs Are Required (N-1 Contingencies) ─────────────────────
slide7 = prs.slides.add_slide(blank_slide_layout)
add_header(slide7, "Hard Regimes: Where Linear Models Collapse (N-1 Outages)")

b7 = slide7.shapes.add_textbox(Inches(0.8), Inches(1.6), Inches(11.7), Inches(5.2))
tf7 = b7.text_frame
tf7.word_wrap = True

add_bullet(tf7, "• Why We Need Graph Neural Networks:", "Ridge regression is hard-coded to a static admittance matrix. When a transmission line trips, the linear map breaks:")
add_bullet(tf7, "  - Intact Network:", "Ridge RMSE = 0.000533 pu | R² = 0.9978 (Baseline 1.0x error)")
add_bullet(tf7, "  - Outage on Line 1 (Bus 1-2):", "Ridge error surges 5.8x (RMSE = 0.00309 pu, R² = 0.9472)")
add_bullet(tf7, "  - Outage on Line 10 (Bus 6-12):", "Ridge R² collapses to 0.5938! Error surges 17.2x (Max Error = 0.0545 pu)", color_h=COLOR_RED)
add_bullet(tf7, "• Graph Adaptability:", "Graph Neural Networks take dynamic adjacency and branch impedances as explicit inputs, allowing real-time generalization under line faults.")

# ── SLIDE 8: Reinforcement Learning Controller ───────────────────────────────
slide8 = prs.slides.add_slide(blank_slide_layout)
add_header(slide8, "Active Voltage Control: PPO Reinforcement Learning")

b8 = slide8.shapes.add_textbox(Inches(0.8), Inches(1.6), Inches(11.7), Inches(5.2))
tf8 = b8.text_frame
tf8.word_wrap = True

add_bullet(tf8, "• Gymnasium Environment Architecture:", "Wraps full pandapower AC physics. Observation: 14 bus voltages + EV load. Action space: continuous generator voltage regulator setpoints (AVR +/- 0.02 pu) + EV demand curtailment (0 to 30%).")
add_bullet(tf8, "• Benchmark Results Across 50 Test Episodes:", "")
add_bullet(tf8, "  - No Control (Passive Grid):", "40 violations | Minimum voltage sags to 0.9468 pu (Collapse risk)", color_h=COLOR_RED)
add_bullet(tf8, "  - Rule-Based Heuristic:", "+5 MVAr boost when V < 0.96 -> 0 violations | Min voltage: 0.9593 pu")
add_bullet(tf8, "  - PPO Agent (Ours):", "0 violations (100% elimination) | Min voltage: 0.9570 pu | Coordinated AVR adjustments with minimal EV throttling", color_h=COLOR_GREEN)

# ── SLIDE 9: Live Simulator & Tooling ────────────────────────────────────────
slide9 = prs.slides.add_slide(blank_slide_layout)
add_header(slide9, "Interactive Demo: Live 'What-If' Grid Simulator")

b9 = slide9.shapes.add_textbox(Inches(0.8), Inches(1.6), Inches(11.7), Inches(5.2))
tf9 = b9.text_frame
tf9.word_wrap = True

add_bullet(tf9, "• Streamlit Interactive Application:", "Run with: 'streamlit run app_simulator.py'")
add_bullet(tf9, "• Live Features for Professor Defense:", "")
add_bullet(tf9, "  - EV Penetration Slider (0-60%):", "Scales real ACN-Data demand live and recalculates AC power flow in real time.")
add_bullet(tf9, "  - N-1 Line Outage Toggle:", "Trip transmission lines interactively and watch voltage bars drop into the red zone.")
add_bullet(tf9, "  - Active Controller Toggle:", "Switch on the PPO agent and watch all bus voltages immediately restore to the safe green band.")
add_bullet(tf9, "  - 1-Click Presets:", "'Evening Rush Hour (50% EV)', 'Critical Line Outage on Line 10', 'Stabilized by PPO'.")

# ── SLIDE 10: Conclusion & Key Contributions ─────────────────────────────────
slide10 = prs.slides.add_slide(blank_slide_layout)
add_header(slide10, "Summary of Contributions & Reproducibility")

b10 = slide10.shapes.add_textbox(Inches(0.8), Inches(1.6), Inches(11.7), Inches(5.2))
tf10 = b10.text_frame
tf10.word_wrap = True

add_bullet(tf10, "• 1. Authentic Dynamic Grid Benchmark:", "First reproducible benchmark coupling 85k Caltech charging sessions to the IEEE 14-bus transmission grid (clearing the professor's variability objection).")
add_bullet(tf10, "• 2. Honest Methodological Insights:", "Rigorous proof that Ridge wins on static linear regimes, while GNNs are essential under structural N-1 topological line breaks.")
add_bullet(tf10, "• 3. Closed-Loop Voltage Stabilization:", "Demonstrated 100% violation elimination via a trained PPO reinforcement learning agent.")
add_bullet(tf10, "• 4. Full Reproducibility Guarantee:", "Single config file, fixed random seeds, clean directory hygiene, and one-command reproduction pipeline in D:\\gridflow ai.")

# Save presentation
pptx_path = r"D:\gridflow ai\GridFlow-AI_Final_Defense_Presentation.pptx"
prs.save(pptx_path)
print("Successfully generated slide deck at:", pptx_path)
