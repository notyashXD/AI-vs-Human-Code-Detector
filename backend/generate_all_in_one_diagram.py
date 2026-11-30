"""
generate_all_in_one_diagram.py
-------------------------------
Generates a single, publication-quality composite diagram image containing:
1. ER Diagram
2. Data Flow Diagram (DFD)
3. Use Case Diagram
4. Database Design
5. System Architecture

Matching the exact layout, structure, and aesthetics of the user's reference diagram,
customized specifically for the "AI vs Human Code Detector" project.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Circle, Polygon
import numpy as np

# Canvas configuration
FIG_W = 20
FIG_H = 26
DPI = 300  # Ultra-crisp publication resolution

fig, ax = plt.subplots(figsize=(FIG_W, FIG_H), dpi=DPI)
ax.set_xlim(0, FIG_W)
ax.set_ylim(0, FIG_H)
ax.axis('off')

# Clean subtle background
fig.patch.set_facecolor('#f8fafc')
ax.set_facecolor('#f8fafc')

# Color palette precisely tuned to reference image
PALETTE = {
    'card_bg': '#ffffff',
    'card_border': '#93c5fd',      # Soft blue border
    'title_dark': '#0f172a',
    'subtitle_gray': '#475569',
    
    # Entity / Box colors
    'blue_fill': '#dbeafe',         # Soft sky blue
    'blue_border': '#3b82f6',
    'blue_text': '#1e3a8a',
    
    'purple_fill': '#ede9fe',       # Soft lavender
    'purple_border': '#8b5cf6',
    'purple_text': '#4c1d95',
    
    'green_fill': '#dcfce7',        # Soft mint green
    'green_border': '#22c55e',
    'green_text': '#14532d',
    
    'yellow_fill': '#fef3c7',       # Soft warm yellow
    'yellow_border': '#f59e0b',
    'yellow_text': '#78350f',
    
    'red_fill': '#fee2e2',          # Soft light coral
    'red_border': '#ef4444',
    'red_text': '#7f1d1d',
    
    'cyan_fill': '#ccfbf1',         # Soft teal / cyan
    'cyan_border': '#14b8a6',
    'cyan_text': '#134e4a',
    
    'gray_box_bg': '#f8fafc',
    'gray_box_border': '#cbd5e1',
}

def draw_card(x, y, w, h):
    """Draw outer diagram card with rounded corners and light blue border."""
    card = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.01,rounding_size=0.35",
        facecolor=PALETTE['card_bg'],
        edgecolor=PALETTE['card_border'],
        linewidth=1.8,
        zorder=1
    )
    ax.add_patch(card)

def draw_section_title(x, y, title_text, subtitle=None):
    """Draw clean section header."""
    ax.text(x, y, title_text, fontsize=15.5, fontweight='bold',
            color=PALETTE['title_dark'], ha='left', va='top', zorder=10)
    if subtitle:
        ax.text(x, y - 0.42, subtitle, fontsize=9.2, fontstyle='italic',
                color=PALETTE['subtitle_gray'], ha='left', va='top', zorder=10)

def draw_pill(cx, cy, w, h, text, fc, ec, tc, fs=8.2, bold=False):
    """Draw attribute ellipse/pill."""
    pill = FancyBboxPatch(
        (cx - w/2, cy - h/2), w, h,
        boxstyle="round,pad=0.01,rounding_size=0.22",
        facecolor=fc, edgecolor=ec, linewidth=1.3, zorder=5
    )
    ax.add_patch(pill)
    ax.text(cx, cy, text, fontsize=fs, fontweight='bold' if bold else 'normal',
            color=tc, ha='center', va='center', zorder=6)

def draw_box(cx, cy, w, h, text, subtext=None, fc=PALETTE['blue_fill'], ec=PALETTE['blue_border'], tc=PALETTE['blue_text'], fs=9.2, bold=True, rounding=0.22):
    """Draw rounded rectangle process/entity box."""
    box = FancyBboxPatch(
        (cx - w/2, cy - h/2), w, h,
        boxstyle=f"round,pad=0.01,rounding_size={rounding}",
        facecolor=fc, edgecolor=ec, linewidth=1.5, zorder=5
    )
    ax.add_patch(box)
    if subtext:
        ax.text(cx, cy + h*0.14, text, fontsize=fs, fontweight='bold' if bold else 'normal',
                color=tc, ha='center', va='center', zorder=6)
        ax.text(cx, cy - h*0.22, subtext, fontsize=fs*0.80, color=tc,
                ha='center', va='center', zorder=6, style='italic')
    else:
        ax.text(cx, cy, text, fontsize=fs, fontweight='bold' if bold else 'normal',
                color=tc, ha='center', va='center', zorder=6, multialignment='center')

def draw_cylinder(cx, cy, w, h, text, subtext=None, fc=PALETTE['purple_fill'], ec=PALETTE['purple_border'], tc=PALETTE['purple_text']):
    """Draw database/dataset cylinder."""
    rx = w / 2.0
    ry = h * 0.14
    body_h = h - 2 * ry
    
    # Body rectangle
    rect = plt.Rectangle((cx - rx, cy - body_h/2), w, body_h, facecolor=fc, edgecolor='none', zorder=4)
    ax.add_patch(rect)
    
    # Left & right lines
    ax.plot([cx - rx, cx - rx], [cy - body_h/2, cy + body_h/2], color=ec, lw=1.5, zorder=5)
    ax.plot([cx + rx, cx + rx], [cy - body_h/2, cy + body_h/2], color=ec, lw=1.5, zorder=5)
    
    # Bottom ellipse
    bottom_ellipse = mpatches.Ellipse((cx, cy - body_h/2), w, 2*ry, facecolor=fc, edgecolor=ec, lw=1.5, zorder=4)
    ax.add_patch(bottom_ellipse)
    
    # Top ellipse
    top_ellipse = mpatches.Ellipse((cx, cy + body_h/2), w, 2*ry, facecolor=fc, edgecolor=ec, lw=1.5, zorder=6)
    ax.add_patch(top_ellipse)
    
    if subtext:
        ax.text(cx, cy + 0.05, text, fontsize=8.6, fontweight='bold', color=tc, ha='center', va='center', zorder=7)
        ax.text(cx, cy - 0.22, subtext, fontsize=7.2, color=tc, ha='center', va='center', zorder=7)
    else:
        ax.text(cx, cy, text, fontsize=8.6, fontweight='bold', color=tc, ha='center', va='center', zorder=7, multialignment='center')

def draw_stick_user(cx, cy, scale=1.0, label="User"):
    """Draw clean stick figure."""
    head_r = 0.24 * scale
    # Head
    ax.add_patch(Circle((cx, cy + 0.58 * scale), head_r, facecolor=PALETTE['blue_border'], edgecolor=PALETTE['blue_text'], lw=1.2, zorder=6))
    # Torso
    ax.plot([cx, cx], [cy + 0.34 * scale, cy - 0.10 * scale], color=PALETTE['blue_border'], lw=2.4 * scale, zorder=6)
    # Arms
    ax.plot([cx - 0.35 * scale, cx + 0.35 * scale], [cy + 0.15 * scale, cy + 0.15 * scale], color=PALETTE['blue_border'], lw=2.2 * scale, zorder=6)
    # Legs
    ax.plot([cx, cx - 0.26 * scale], [cy - 0.10 * scale, cy - 0.56 * scale], color=PALETTE['blue_border'], lw=2.2 * scale, zorder=6)
    ax.plot([cx, cx + 0.26 * scale], [cy - 0.10 * scale, cy - 0.56 * scale], color=PALETTE['blue_border'], lw=2.2 * scale, zorder=6)
    # Label
    if label:
        ax.text(cx, cy - 0.78 * scale, label, fontsize=9.5, fontweight='bold', color=PALETTE['blue_text'], ha='center', va='top', zorder=6)

def draw_diamond(cx, cy, w, h, text, fc=PALETTE['green_fill'], ec=PALETTE['green_border'], tc=PALETTE['green_text']):
    """Draw relationship diamond."""
    d = Polygon([(cx, cy + h/2), (cx + w/2, cy), (cx, cy - h/2), (cx - w/2, cy)],
                facecolor=fc, edgecolor=ec, lw=1.5, zorder=5)
    ax.add_patch(d)
    ax.text(cx, cy, text, fontsize=8.2, fontweight='bold', color=tc, ha='center', va='center', zorder=6)

def draw_arrow(x1, y1, x2, y2, color='#1e293b', lw=1.4, style='->', dashed=False):
    """Draw crisp connecting arrow."""
    ls = '--' if dashed else '-'
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw, linestyle=ls,
                                shrinkA=0, shrinkB=0),
                zorder=4)


# ==============================================================================
# CARD 1: ER DIAGRAM (Top Left)
# Bounds: X: 0.5 -> 9.8, Y: 18.0 -> 25.5 (Width: 9.3, Height: 7.5)
# ==============================================================================
C1_X, C1_Y, C1_W, C1_H = 0.5, 18.0, 9.25, 7.5
draw_card(C1_X, C1_Y, C1_W, C1_H)
draw_section_title(
    C1_X + 0.35, C1_Y + C1_H - 0.35,
    "1. ER Diagram",
    "(No traditional database is used in this project. The ER diagram is shown for\nconceptual understanding of the main entities and their relationships.)"
)

# Entity 1: SourceCode (Image equivalent)
e1_cx, e1_cy = C1_X + 2.05, C1_Y + 3.85
draw_box(e1_cx, e1_cy, 1.85, 1.15, "SourceCode", fc=PALETTE['blue_fill'], ec=PALETTE['blue_border'], tc=PALETTE['blue_text'], fs=11)

# Attributes for SourceCode
attr_e1 = [
    ("snippet_id", 0.65, 5.25),
    ("raw_code", 0.65, 4.55),
    ("char_length", 0.65, 3.85),
    ("line_count", 0.65, 3.15),
    ("language", 0.65, 2.45),
]
for name, px, py in attr_e1:
    draw_pill(C1_X + px, C1_Y + py, 1.12, 0.44, name, PALETTE['purple_fill'], PALETTE['purple_border'], PALETTE['purple_text'], fs=8.0)
    ax.plot([C1_X + px + 0.56, e1_cx - 0.92], [C1_Y + py, e1_cy], color='#94a3b8', lw=1.2, zorder=3)

# Diamond: is_analyzed_for
dia1_cx, dia1_cy = C1_X + 4.15, C1_Y + 3.85
draw_diamond(dia1_cx, dia1_cy, 1.65, 0.75, "is_analyzed_for", fc=PALETTE['green_fill'], ec=PALETTE['green_border'], tc=PALETTE['green_text'])

# Connections E1 to Diamond to E2
ax.plot([e1_cx + 0.92, dia1_cx - 0.82], [e1_cy, dia1_cy], color='#64748b', lw=1.4, zorder=3)
ax.text(e1_cx + 1.05, e1_cy + 0.14, "1", fontsize=9.0, fontweight='bold', color='#1e293b')

ax.plot([dia1_cx + 0.82, C1_X + 5.28], [dia1_cy, C1_Y + 3.85], color='#64748b', lw=1.4, zorder=3)
ax.text(C1_X + 5.12, C1_Y + 3.99, "1", fontsize=9.0, fontweight='bold', color='#1e293b')

# Entity 2: FeatureVector (Emotion equivalent)
e2_cx, e2_cy = C1_X + 6.22, C1_Y + 3.85
draw_box(e2_cx, e2_cy, 1.88, 1.15, "FeatureVector", fc=PALETTE['blue_fill'], ec=PALETTE['blue_border'], tc=PALETTE['blue_text'], fs=11)

# Attributes for FeatureVector
attr_e2 = [
    ("vector_id", 8.35, 5.25),
    ("comment_ratio", 8.35, 4.55),
    ("type_hints", 8.35, 3.85),
    ("nesting_depth", 8.35, 3.15),
    ("confidence", 8.35, 2.45),
]
for name, px, py in attr_e2:
    draw_pill(C1_X + px, C1_Y + py, 1.25, 0.44, name, PALETTE['purple_fill'], PALETTE['purple_border'], PALETTE['purple_text'], fs=8.0)
    ax.plot([e2_cx + 0.94, C1_X + px - 0.62], [e2_cy, C1_Y + py], color='#94a3b8', lw=1.2, zorder=3)

# Entity 3: Prediction (Bottom)
e3_cx, e3_cy = C1_X + 6.22, C1_Y + 1.45
draw_box(e3_cx, e3_cy, 1.88, 0.90, "Prediction", fc=PALETTE['blue_fill'], ec=PALETTE['blue_border'], tc=PALETTE['blue_text'], fs=11)

# Connection from FeatureVector to Prediction
ax.plot([e2_cx, e3_cx], [e2_cy - 0.58, e3_cy + 0.45], color='#64748b', lw=1.4, zorder=3)
ax.text(e2_cx + 0.14, e2_cy - 0.80, "1", fontsize=9.0, fontweight='bold', color='#1e293b')
ax.text(e3_cx + 0.14, e3_cy + 0.60, "N", fontsize=9.0, fontweight='bold', color='#1e293b')

# Attributes for Prediction
attr_e3 = [
    ("prediction_id", 8.35, 1.75),
    ("predicted_label", 8.35, 1.15),
    ("confidence_score", 8.35, 0.55),
]
for name, px, py in attr_e3:
    draw_pill(C1_X + px, C1_Y + py, 1.30, 0.44, name, PALETTE['purple_fill'], PALETTE['purple_border'], PALETTE['purple_text'], fs=7.8)
    ax.plot([e3_cx + 0.94, C1_X + px - 0.65], [e3_cy, C1_Y + py], color='#94a3b8', lw=1.2, zorder=3)


# ==============================================================================
# CARD 2: DATA FLOW DIAGRAM (DFD) (Top Right)
# Bounds: X: 10.25 -> 19.5, Y: 18.0 -> 25.5 (Width: 9.25, Height: 7.5)
# ==============================================================================
C2_X, C2_Y, C2_W, C2_H = 10.25, 18.0, 9.25, 7.5
draw_card(C2_X, C2_Y, C2_W, C2_H)
draw_section_title(C2_X + 0.35, C2_Y + C2_H - 0.35, "2. Data Flow Diagram (DFD)")

# Container A: Model Training Flow (Offline Pipeline)
A_X, A_Y, A_W, A_H = C2_X + 0.3, C2_Y + 3.0, 8.65, 3.55
a_box = FancyBboxPatch((A_X, A_Y), A_W, A_H, boxstyle="round,pad=0.01,rounding_size=0.25",
                       facecolor='#ffffff', edgecolor='#cbd5e1', linewidth=1.2, linestyle='--', zorder=2)
ax.add_patch(a_box)
ax.text(A_X + 0.25, A_Y + A_H - 0.28, "A. Model Training Flow (Offline Pipeline)",
        fontsize=10.5, fontweight='bold', color='#0f172a', zorder=3)

flow_a_y = A_Y + 2.22
# 1. Dataset cylinder
draw_cylinder(A_X + 0.92, flow_a_y, 1.25, 0.95, "CodeSearch\nDataset", subtext="AI & Human", fc=PALETTE['purple_fill'], ec=PALETTE['purple_border'], tc=PALETTE['purple_text'])
# 2. Data Preprocessing
draw_box(A_X + 2.50, flow_a_y, 1.25, 0.88, "Data\nPreprocessing", fc=PALETTE['blue_fill'], ec=PALETTE['blue_border'], tc=PALETTE['blue_text'], fs=8.2)
# 3. Feature Extraction
draw_box(A_X + 4.10, flow_a_y, 1.25, 0.88, "Feature\nExtraction", fc=PALETTE['blue_fill'], ec=PALETTE['blue_border'], tc=PALETTE['blue_text'], fs=8.2)
# 4. Model Training
draw_box(A_X + 5.70, flow_a_y, 1.25, 0.88, "Random Forest\nTraining", fc=PALETTE['blue_fill'], ec=PALETTE['blue_border'], tc=PALETTE['blue_text'], fs=8.2)
# 5. Model Evaluation
draw_box(A_X + 7.45, flow_a_y, 1.25, 0.88, "Model\nEvaluation", fc=PALETTE['blue_fill'], ec=PALETTE['blue_border'], tc=PALETTE['blue_text'], fs=8.2)

# Arrows in Flow A
draw_arrow(A_X + 1.55, flow_a_y, A_X + 1.85, flow_a_y, lw=1.4)
draw_arrow(A_X + 3.15, flow_a_y, A_X + 3.45, flow_a_y, lw=1.4)
draw_arrow(A_X + 4.75, flow_a_y, A_X + 5.05, flow_a_y, lw=1.4)
draw_arrow(A_X + 6.35, flow_a_y, A_X + 6.80, flow_a_y, lw=1.4)

# Vertical Arrow to Model Artifact
draw_arrow(A_X + 7.45, flow_a_y - 0.46, A_X + 7.45, A_Y + 1.15, lw=1.4)
# Sklearn Model Box (red)
draw_box(A_X + 7.45, A_Y + 0.72, 1.70, 0.75, "Sklearn Model\n(accuracy 98.5%)", fc=PALETTE['red_fill'], ec=PALETTE['red_border'], tc=PALETTE['red_text'], fs=8.0)
# Arrow to Model Serialization (yellow)
draw_arrow(A_X + 6.55, A_Y + 0.72, A_X + 5.75, A_Y + 0.72, lw=1.4)
draw_box(A_X + 4.60, A_Y + 0.72, 2.10, 0.75, "Model Serialization\n(model.pkl)", fc=PALETTE['yellow_fill'], ec=PALETTE['yellow_border'], tc=PALETTE['yellow_text'], fs=8.2)


# Container B: Prediction Flow (Web Application)
B_X, B_Y, B_W, B_H = C2_X + 0.3, C2_Y + 0.35, 8.65, 2.45
b_box = FancyBboxPatch((B_X, B_Y), B_W, B_H, boxstyle="round,pad=0.01,rounding_size=0.25",
                       facecolor='#ffffff', edgecolor='#cbd5e1', linewidth=1.2, linestyle='--', zorder=2)
ax.add_patch(b_box)
ax.text(B_X + 0.25, B_Y + B_H - 0.28, "B. Prediction Flow (Web Application)",
        fontsize=10.5, fontweight='bold', color='#0f172a', zorder=3)

flow_b_y = B_Y + 1.05
# Stick figure User
draw_stick_user(B_X + 0.65, flow_b_y + 0.1, scale=0.85, label="User")

# Arrow from User to Code Input
draw_arrow(B_X + 1.05, flow_b_y, B_X + 1.55, flow_b_y, lw=1.4)
# Code Input Box (green)
draw_box(B_X + 2.35, flow_b_y, 1.50, 0.95, "Code Input\n(Web UI / Paste)", fc=PALETTE['green_fill'], ec=PALETTE['green_border'], tc=PALETTE['green_text'], fs=8.2)

draw_arrow(B_X + 3.12, flow_b_y, B_X + 3.65, flow_b_y, lw=1.4)
# Feature Extraction Box (blue)
draw_box(B_X + 4.52, flow_b_y, 1.65, 0.95, "Feature Extractor\n(22 Metrics, AST)", fc=PALETTE['blue_fill'], ec=PALETTE['blue_border'], tc=PALETTE['blue_text'], fs=8.0)

draw_arrow(B_X + 5.37, flow_b_y, B_X + 5.85, flow_b_y, lw=1.4)
# ML Model Box (yellow)
draw_box(B_X + 6.60, flow_b_y, 1.45, 0.95, "ML Model\n(model.pkl)", fc=PALETTE['yellow_fill'], ec=PALETTE['yellow_border'], tc=PALETTE['yellow_text'], fs=8.2)

draw_arrow(B_X + 7.35, flow_b_y, B_X + 7.62, flow_b_y, lw=1.4)
# Prediction Result (red)
draw_box(B_X + 8.12, flow_b_y, 0.96, 0.95, "Prediction\n+\nConfidence", fc=PALETTE['red_fill'], ec=PALETTE['red_border'], tc=PALETTE['red_text'], fs=7.2)


# ==============================================================================
# CARD 3: USE CASE DIAGRAM (Middle Left)
# Bounds: X: 0.5 -> 9.8, Y: 9.8 -> 17.5 (Width: 9.25, Height: 7.4)
# ==============================================================================
C3_X, C3_Y, C3_W, C3_H = 0.5, 9.8, 9.25, 7.4
draw_card(C3_X, C3_Y, C3_W, C3_H)
draw_section_title(C3_X + 0.35, C3_Y + C3_H - 0.35, "3. Use Case Diagram")

# Actor User on Left
draw_stick_user(C3_X + 0.85, C3_Y + 3.75, scale=1.1, label="User")

# System boundary container
sys_box_x, sys_box_y, sys_box_w, sys_box_h = C3_X + 2.0, C3_Y + 0.45, 4.3, 6.2
s_box = FancyBboxPatch((sys_box_x, sys_box_y), sys_box_w, sys_box_h, boxstyle="round,pad=0.01,rounding_size=0.3",
                       facecolor='#ffffff', edgecolor='#60a5fa', linewidth=1.5, zorder=2)
ax.add_patch(s_box)
ax.text(sys_box_x + sys_box_w/2, sys_box_y + sys_box_h - 0.3, "Web Application (AI vs Human Detector)",
        fontsize=9.5, fontweight='bold', color='#1e3a8a', ha='center', zorder=3)

# Use Cases inside system boundary
use_cases = [
    ("Paste / Submit Source Code", 5.25),
    ("Select Programming Language", 4.35),
    ("View Syntax-Highlighted Code", 3.45),
    ("Analyze Code Authenticity", 2.55),
    ("View AI vs Human Verdict", 1.65),
    ("Inspect Confidence & Metrics", 0.75),
]
uc_cx = sys_box_x + sys_box_w / 2
for text, rel_y in use_cases:
    cy = sys_box_y + rel_y
    el = mpatches.Ellipse((uc_cx, cy), 3.4, 0.65, facecolor=PALETTE['yellow_fill'], edgecolor=PALETTE['yellow_border'], lw=1.4, zorder=4)
    ax.add_patch(el)
    ax.text(uc_cx, cy, text, fontsize=8.5, color=PALETTE['yellow_text'], fontweight='bold', ha='center', va='center', zorder=5)
    # Line from User to use case
    ax.plot([C3_X + 1.20, uc_cx - 1.70], [C3_Y + 3.90, cy], color='#94a3b8', lw=1.2, zorder=3)

# Included Model box on the right
model_box_cx = C3_X + 7.85
model_box_cy = sys_box_y + 2.55
draw_box(model_box_cx, model_box_cy, 2.1, 1.4, "Code Classification\nEngine\n(Flask + model.pkl)", fc=PALETTE['green_fill'], ec=PALETTE['green_border'], tc=PALETTE['green_text'], fs=8.8)

# <<include>> dashed arrow
draw_arrow(uc_cx + 1.70, sys_box_y + 2.55, model_box_cx - 1.05, model_box_cy, color='#16a34a', lw=1.4, dashed=True)
ax.text((uc_cx + 1.70 + model_box_cx - 1.05)/2, model_box_cy + 0.18, "«include»", fontsize=8.0, color='#16a34a', ha='center', style='italic', zorder=6)


# ==============================================================================
# CARD 4: DATABASE DESIGN (Middle Right)
# Bounds: X: 10.25 -> 19.5, Y: 9.8 -> 17.5 (Width: 9.25, Height: 7.4)
# ==============================================================================
C4_X, C4_Y, C4_W, C4_H = 10.25, 9.8, 9.25, 7.4
draw_card(C4_X, C4_Y, C4_W, C4_H)
draw_section_title(C4_X + 0.35, C4_Y + C4_H - 0.35, "4. Database Design")

# Top explanation card
no_db_w, no_db_h = 8.5, 3.4
no_db_x, no_db_y = C4_X + 0.38, C4_Y + 3.10
nd_box = FancyBboxPatch((no_db_x, no_db_y), no_db_w, no_db_h, boxstyle="round,pad=0.01,rounding_size=0.25",
                        facecolor='#f8fafc', edgecolor='#cbd5e1', linewidth=1.2, zorder=2)
ax.add_patch(nd_box)

ax.text(no_db_x + no_db_w/2, no_db_y + no_db_h - 0.40, "No conventional database is used in this project.",
        fontsize=11.2, fontweight='bold', color='#0f172a', ha='center', zorder=4)

db_desc = (
    "The system is engineered with an in-memory, zero-retention privacy architecture.\n"
    "No persistent SQL or NoSQL database is utilized for code storage or user tracking,\n"
    "guaranteeing that submitted proprietary source code is never persisted to disk.\n\n"
    "The code dataset (CodeSearchNet & synthetic LLM snippets) is used during model\n"
    "development and is processed into numerical feature vectors. The trained classifier is\n"
    "serialized into model.pkl and loaded into memory on server startup. The Flask web\n"
    "application processes the submitted code snippet in volatile RAM and displays the\n"
    "prediction without requiring persistent user or prediction data storage."
)
ax.text(no_db_x + 0.30, no_db_y + no_db_h - 0.82, db_desc,
        fontsize=8.5, color='#334155', va='top', ha='left', linespacing=1.42, zorder=4)

# "Main Data Handled" box below
md_w, md_h = 8.5, 2.45
md_x, md_y = C4_X + 0.38, C4_Y + 0.45
md_box = FancyBboxPatch((md_x, md_y), md_w, md_h, boxstyle="round,pad=0.01,rounding_size=0.25",
                        facecolor='#f1f5f9', edgecolor='#94a3b8', linewidth=1.2, zorder=2)
ax.add_patch(md_box)

ax.text(md_x + 0.30, md_y + md_h - 0.32, "Main Data Handled",
        fontsize=10.5, fontweight='bold', color='#0f172a', zorder=4)

bullets = [
    "•  Input source code snippets (Python functions, scripts, indent structures)",
    "•  22 Stylometric & syntactic feature metrics (comment ratios, docstrings, type hints, AST depth)",
    "•  Model classifications (AI-Generated: ChatGPT, Claude, Copilot vs. Human-Written)",
    "•  Confidence metrics & probability distribution across classes",
    "•  Top contributing explainability factors & stylometric deviations",
]
for i, b_text in enumerate(bullets):
    ax.text(md_x + 0.35, md_y + md_h - 0.72 - i * 0.35, b_text,
            fontsize=8.2, color='#1e293b', zorder=4)


# ==============================================================================
# CARD 5: SYSTEM ARCHITECTURE (Bottom - Full Width)
# Bounds: X: 0.5 -> 19.5, Y: 0.5 -> 9.0 (Width: 19.0, Height: 8.5)
# ==============================================================================
C5_X, C5_Y, C5_W, C5_H = 0.5, 0.5, 19.0, 8.5
draw_card(C5_X, C5_Y, C5_W, C5_H)
draw_section_title(C5_X + 0.4, C5_Y + C5_H - 0.38, "5. System Architecture")

# Swimlane 1: Backend - Model Development (Google Colab / Offline)
S1_X, S1_Y, S1_W, S1_H = C5_X + 0.4, C5_Y + 4.35, 18.2, 3.25
s1_box = FancyBboxPatch((S1_X, S1_Y), S1_W, S1_H, boxstyle="round,pad=0.01,rounding_size=0.25",
                        facecolor='#ffffff', edgecolor='#a855f7', linewidth=1.4, linestyle='--', zorder=2)
ax.add_patch(s1_box)
ax.text(S1_X + 0.3, S1_Y + S1_H - 0.30, "Backend – Model Development (Google Colab / Offline Pipeline)",
        fontsize=10.5, fontweight='bold', color='#4c1d95', zorder=3)

s1_node_y = S1_Y + 1.45
# 7 horizontal items in S1:
# S1 Node 1: Dataset (cylinder)
draw_cylinder(S1_X + 1.25, s1_node_y, 1.6, 1.25, "CodeSearch\nDataset", subtext="AI + Human Corpus",
              fc=PALETTE['purple_fill'], ec=PALETTE['purple_border'], tc=PALETTE['purple_text'])

# S1 Node 2: Preprocessing
draw_box(S1_X + 3.85, s1_node_y, 2.05, 1.15, "Preprocessing", subtext="Normalization & Tokenizing",
         fc=PALETTE['blue_fill'], ec=PALETTE['blue_border'], tc=PALETTE['blue_text'], fs=9.0)

# S1 Node 3: Feature Extraction (Data Augmentation)
draw_box(S1_X + 6.65, s1_node_y, 2.15, 1.15, "Feature Extraction", subtext="22 Stylistic & AST Metrics",
         fc=PALETTE['blue_fill'], ec=PALETTE['blue_border'], tc=PALETTE['blue_text'], fs=9.0)

# S1 Node 4: Model Training
draw_box(S1_X + 9.55, s1_node_y, 2.25, 1.15, "Model Training", subtext="Random Forest Classifier",
         fc=PALETTE['blue_fill'], ec=PALETTE['blue_border'], tc=PALETTE['blue_text'], fs=9.0)

# S1 Node 5: Model Evaluation
draw_box(S1_X + 12.45, s1_node_y, 2.15, 1.15, "Model Evaluation", subtext="Cross-Val (Acc: 98.5%)",
         fc=PALETTE['blue_fill'], ec=PALETTE['blue_border'], tc=PALETTE['blue_text'], fs=9.0)

# S1 Node 6: Trained Model (red)
draw_box(S1_X + 15.15, s1_node_y, 1.95, 1.15, "Trained Model", subtext="(Scikit-Learn Classifier)",
         fc=PALETTE['red_fill'], ec=PALETTE['red_border'], tc=PALETTE['red_text'], fs=9.0)

# S1 Node 7: Model Serialization (yellow)
draw_box(S1_X + 17.25, s1_node_y, 1.55, 1.15, "Model Export", subtext="(model.pkl)",
         fc=PALETTE['yellow_fill'], ec=PALETTE['yellow_border'], tc=PALETTE['yellow_text'], fs=8.8)

# S1 Horizontal Arrows
draw_arrow(S1_X + 2.05, s1_node_y, S1_X + 2.82, s1_node_y, lw=1.5)
draw_arrow(S1_X + 4.88, s1_node_y, S1_X + 5.57, s1_node_y, lw=1.5)
draw_arrow(S1_X + 7.73, s1_node_y, S1_X + 8.42, s1_node_y, lw=1.5)
draw_arrow(S1_X + 10.68, s1_node_y, S1_X + 11.37, s1_node_y, lw=1.5)
draw_arrow(S1_X + 13.53, s1_node_y, S1_X + 14.17, s1_node_y, lw=1.5)
draw_arrow(S1_X + 16.13, s1_node_y, S1_X + 16.47, s1_node_y, lw=1.5)


# Swimlane 2: Frontend & Inference Service (Flask + Web Application)
S2_X, S2_Y, S2_W, S2_H = C5_X + 0.4, C5_Y + 0.45, 18.2, 3.45
s2_box = FancyBboxPatch((S2_X, S2_Y), S2_W, S2_H, boxstyle="round,pad=0.01,rounding_size=0.25",
                        facecolor='#ffffff', edgecolor='#10b981', linewidth=1.4, linestyle='--', zorder=2)
ax.add_patch(s2_box)
ax.text(S2_X + 0.3, S2_Y + S2_H - 0.30, "Frontend – Web Application (HTML5 / Modern CSS / JS + Flask REST API)",
        fontsize=10.5, fontweight='bold', color='#065f46', zorder=3)

s2_node_y = S2_Y + 1.45
# S2 User stick
draw_stick_user(S2_X + 0.95, s2_node_y + 0.1, scale=1.0, label="User")

# S2 Node 1: Web Interface (green)
draw_box(S2_X + 2.9, s2_node_y, 2.1, 1.15, "Web Interface", subtext="Select or Paste Code",
         fc=PALETTE['green_fill'], ec=PALETTE['green_border'], tc=PALETTE['green_text'], fs=9.2)

# S2 Node 2: Feature Extractor (purple)
draw_box(S2_X + 6.1, s2_node_y, 2.3, 1.15, "Feature Extractor", subtext="AST & Regex Parser",
         fc=PALETTE['purple_fill'], ec=PALETTE['purple_border'], tc=PALETTE['purple_text'], fs=9.2)

# S2 Node 3: Model Engine (yellow)
draw_box(S2_X + 9.5, s2_node_y, 2.4, 1.15, "Inference Engine", subtext="model.pkl in RAM",
         fc=PALETTE['yellow_fill'], ec=PALETTE['yellow_border'], tc=PALETTE['yellow_text'], fs=9.2)

# S2 Node 4: Prediction & Confidence (red)
draw_box(S2_X + 13.0, s2_node_y, 2.4, 1.15, "Prediction Engine", subtext="Attribution + Confidence",
         fc=PALETTE['red_fill'], ec=PALETTE['red_border'], tc=PALETTE['red_text'], fs=9.2)

# S2 Node 5: Display Result (cyan)
draw_box(S2_X + 16.5, s2_node_y, 2.3, 1.15, "Display Result", subtext="Predicted Label & Radar",
         fc=PALETTE['cyan_fill'], ec=PALETTE['cyan_border'], tc=PALETTE['cyan_text'], fs=9.2)

# S2 Horizontal Arrows
draw_arrow(S2_X + 1.45, s2_node_y, S2_X + 1.85, s2_node_y, lw=1.5)
draw_arrow(S2_X + 3.95, s2_node_y, S2_X + 4.95, s2_node_y, lw=1.5)
draw_arrow(S2_X + 7.25, s2_node_y, S2_X + 8.30, s2_node_y, lw=1.5)
draw_arrow(S2_X + 10.70, s2_node_y, S2_X + 11.80, s2_node_y, lw=1.5)
draw_arrow(S2_X + 14.20, s2_node_y, S2_X + 15.35, s2_node_y, lw=1.5)

# Downward arrow from S1 Model Serialization straight down / angled to S2 Inference Engine
draw_arrow(S1_X + 17.25, s1_node_y - 0.58, S2_X + 17.25, S1_Y - 0.1,
           color='#334155', lw=1.4, style='-')
draw_arrow(S2_X + 17.25, S1_Y - 0.1, S2_X + 9.5, S1_Y - 0.1,
           color='#334155', lw=1.4, style='-')
draw_arrow(S2_X + 9.5, S1_Y - 0.1, S2_X + 9.5, s2_node_y + 0.58,
           color='#334155', lw=1.4, style='->')

# Label on the connecting path
ax.text(S2_X + 13.5, S1_Y - 0.1, "model.pkl (Loaded on Startup)",
        fontsize=8.5, color='#475569', ha='center', va='bottom',
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#ffffff", edgecolor="#cbd5e1", lw=0.8),
        zorder=10)

# Save high-res composite image
OUT_PATHS = [
    "/tmp/all_project_diagrams.png",
    "/Users/notyashxd/Documents/Projects/new ai vs human code/all_project_diagrams.png",
    "/Users/notyashxd/Documents/all_project_diagrams.png"
]

plt.tight_layout()
for p in OUT_PATHS:
    plt.savefig(p, dpi=DPI, facecolor='#f8fafc', bbox_inches='tight')
    print(f"Saved: {p}")

plt.close()
print("All-in-one diagram generation finished successfully!")
