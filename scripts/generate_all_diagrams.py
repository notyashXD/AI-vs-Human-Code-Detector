import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
import numpy as np
import os

os.makedirs('synopsis_assets', exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9.5})

# Professional Tech Palette
C = {
    'navy': '#0f172a',
    'dark_blue': '#1e3a8a',
    'blue': '#2563eb',
    'blue_light': '#eff6ff',
    'blue_border': '#93c5fd',
    'teal': '#0f766e',
    'teal_light': '#f0fdf4',
    'teal_border': '#86efac',
    'slate': '#334155',
    'slate_light': '#f8fafc',
    'slate_border': '#cbd5e1',
    'amber': '#b45309',
    'amber_light': '#fffbeb',
    'amber_border': '#fde68a',
    'purple': '#6b21a8',
    'purple_light': '#faf5ff',
    'purple_border': '#d8b4fe',
    'white': '#ffffff',
    'text': '#1e293b',
    'text_muted': '#64748b'
}

def create_fig(w, h, title_text):
    fig, ax = plt.subplots(figsize=(w, h), dpi=220)
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis('off')
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#ffffff')
    # Header bar
    ax.text(w/2, h - 0.45, title_text, fontsize=12.5, fontweight='bold', color=C['navy'], ha='center', va='top')
    ax.plot([0.5, w - 0.5], [h - 0.75, h - 0.75], color='#e2e8f0', lw=1.5)
    return fig, ax

def draw_box(ax, cx, cy, w, h, title, subtitle='', fc=C['blue_light'], ec=C['blue_border'], tc=C['dark_blue'], bold=True, r=0.15):
    b = FancyBboxPatch((cx - w/2, cy - h/2), w, h, boxstyle=f'round,pad={r}', fc=fc, ec=ec, lw=1.5, zorder=3)
    ax.add_patch(b)
    if subtitle:
        ax.text(cx, cy + h*0.14, title, fontsize=9.2, fontweight='bold' if bold else 'normal', color=tc, ha='center', va='center', zorder=4)
        ax.text(cx, cy - h*0.20, subtitle, fontsize=7.6, color=C['slate'], ha='center', va='center', zorder=4)
    else:
        ax.text(cx, cy, title, fontsize=9.0, fontweight='bold' if bold else 'normal', color=tc, ha='center', va='center', zorder=4)

def draw_arrow(ax, x1, y1, x2, y2, label='', tc=C['slate'], ec=C['blue'], lw=1.6, dashed=False):
    ls = '--' if dashed else '-'
    arrow = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=11, color=ec, lw=lw, linestyle=ls, zorder=5)
    ax.add_patch(arrow)
    if label:
        mx, my = (x1 + x2)/2, (y1 + y2)/2
        ax.text(mx, my + 0.14, label, fontsize=7.2, color=tc, ha='center', va='bottom',
                bbox=dict(boxstyle='square,pad=0.15', fc='white', ec='none', alpha=0.9), zorder=6)

# -------------------------------------------------------------
# 1. FIG 3.1: SYSTEM ARCHITECTURE
# -------------------------------------------------------------
def gen_architecture():
    fig, ax = create_fig(10, 6.0, "Figure 3.1: CodeSense System Architecture (3-Tier)")
    # Tier containers
    tiers = [
        ("Presentation Tier (Frontend)", 1.2, 5.0, C['blue_light'], C['blue_border']),
        ("Application & Processing Tier (Flask REST API)", 5.0, 5.0, C['amber_light'], C['amber_border']),
        ("Machine Learning & Classification Tier", 8.8, 5.0, C['teal_light'], C['teal_border'])
    ]
    for name, cx, cy, fc, ec in tiers:
        b = FancyBboxPatch((cx - 1.6, cy - 4.2), 3.2, 4.2, boxstyle='round,pad=0.2', fc=fc, ec=ec, lw=1.2, zorder=1)
        ax.add_patch(b)
        ax.text(cx, cy - 0.25, name, fontsize=8.8, fontweight='bold', color=C['navy'], ha='center', zorder=2)

    # Presentation components
    draw_box(ax, 1.2, 3.8, 2.6, 0.7, "Code Editor Interface", "Monaco / Textarea & Syntax Styling", fc='white', ec='#cbd5e1')
    draw_box(ax, 1.2, 2.7, 2.6, 0.7, "Client Controller (app.js)", "Event Listeners & State Machine", fc='white', ec='#cbd5e1')
    draw_box(ax, 1.2, 1.6, 2.6, 0.7, "Interactive Results View", "Confidence Meters & Charts", fc='white', ec='#cbd5e1')
    draw_arrow(ax, 1.2, 3.45, 1.2, 3.05)
    draw_arrow(ax, 1.2, 2.35, 1.2, 1.95)

    # Application components
    draw_box(ax, 5.0, 3.8, 2.6, 0.7, "Flask Server (app.py)", "REST API Endpoints (/analyze, /stats)", fc='white', ec='#cbd5e1')
    draw_box(ax, 5.0, 2.7, 2.6, 0.7, "CORS & Validation Middleware", "Payload Validation (Len >= 20)", fc='white', ec='#cbd5e1')
    draw_box(ax, 5.0, 1.6, 2.6, 0.7, "JSON Response Serializer", "Probabilities & Top 5 Reasons", fc='white', ec='#cbd5e1')
    draw_arrow(ax, 5.0, 3.45, 5.0, 3.05)
    draw_arrow(ax, 5.0, 2.35, 5.0, 1.95)

    # ML components
    draw_box(ax, 8.8, 3.8, 2.6, 0.7, "AST Feature Extractor", "22 Structural & Lexical Metrics", fc='white', ec='#cbd5e1')
    draw_box(ax, 8.8, 2.7, 2.6, 0.7, "Random Forest Classifier", "100 Estimators | Gini Impurity", fc='white', ec='#cbd5e1')
    draw_box(ax, 8.8, 1.6, 2.6, 0.7, "Model Artifact (model.pkl)", "Trained Weights (98.8% Accuracy)", fc='white', ec='#cbd5e1')
    draw_arrow(ax, 8.8, 3.45, 8.8, 3.05)
    draw_arrow(ax, 8.8, 2.35, 8.8, 1.95)

    # Cross-tier arrows
    draw_arrow(ax, 2.5, 3.8, 3.7, 3.8, "HTTP POST /analyze (JSON)", ec=C['blue'], lw=1.8)
    draw_arrow(ax, 3.7, 1.6, 2.5, 1.6, "Classification Payload", ec=C['blue'], lw=1.8)
    draw_arrow(ax, 6.3, 3.8, 7.5, 3.8, "Raw Python Code", ec=C['teal'], lw=1.8)
    draw_arrow(ax, 7.5, 2.7, 6.3, 2.7, "Probability Vector", ec=C['teal'], lw=1.8)

    plt.savefig('synopsis_assets/fig_3_1_architecture.png', bbox_inches='tight', dpi=220)
    plt.close()

# -------------------------------------------------------------
# 2. FIG 3.2: DFD LEVEL 0 (CONTEXT DIAGRAM)
# -------------------------------------------------------------
def gen_dfd0():
    fig, ax = create_fig(8.5, 4.2, "Figure 3.2: Data Flow Diagram – Level 0 (Context Diagram)")
    # Entity User
    b_user = FancyBboxPatch((0.8, 1.4), 1.8, 1.4, boxstyle='square,pad=0.1', fc=C['blue_light'], ec=C['dark_blue'], lw=2.0)
    ax.add_patch(b_user)
    ax.text(1.7, 2.1, "User /\nDeveloper", fontsize=9.5, fontweight='bold', color=C['navy'], ha='center', va='center')

    # Central Process
    circ = Circle((4.6, 2.1), 1.25, fc=C['teal_light'], ec=C['teal'], lw=2.0, zorder=3)
    ax.add_patch(circ)
    ax.text(4.6, 2.35, "0.0", fontsize=9.0, fontweight='bold', color=C['teal'], ha='center', zorder=4)
    ax.text(4.6, 1.95, "AI vs Human\nCode Detector\nSystem", fontsize=8.8, fontweight='bold', color=C['navy'], ha='center', zorder=4)

    # Entity Admin / Model Repo
    b_admin = FancyBboxPatch((7.0, 1.4), 1.8, 1.4, boxstyle='square,pad=0.1', fc=C['amber_light'], ec=C['amber'], lw=2.0)
    ax.add_patch(b_admin)
    ax.text(7.9, 2.1, "Trained\nModel Store\n(model.pkl)", fontsize=9.0, fontweight='bold', color=C['navy'], ha='center', va='center')

    # Data flows
    draw_arrow(ax, 2.6, 2.45, 3.35, 2.45, "Submit Python Code Snippet", ec=C['blue'], lw=1.6)
    draw_arrow(ax, 3.35, 1.75, 2.6, 1.75, "Authorship Verdict & Conf. Scores", ec=C['blue'], lw=1.6)
    draw_arrow(ax, 7.0, 2.45, 5.85, 2.45, "Feature Importances & Model Weights", ec=C['teal'], lw=1.6)
    draw_arrow(ax, 5.85, 1.75, 7.0, 1.75, "Metadata & Stats Queries", ec=C['teal'], lw=1.6)

    plt.savefig('synopsis_assets/fig_3_2_dfd0.png', bbox_inches='tight', dpi=220)
    plt.close()

# -------------------------------------------------------------
# 3. FIG 3.3: DFD LEVEL 1 (DECOMPOSED PROCESSES)
# -------------------------------------------------------------
def gen_dfd1():
    fig, ax = create_fig(10, 5.8, "Figure 3.3: Data Flow Diagram – Level 1 (Detailed Subsystems)")
    # External entities
    b_user = FancyBboxPatch((0.5, 2.8), 1.5, 1.2, boxstyle='square,pad=0.1', fc=C['blue_light'], ec=C['dark_blue'], lw=1.8)
    ax.add_patch(b_user)
    ax.text(1.25, 3.4, "User", fontsize=9.5, fontweight='bold', color=C['navy'], ha='center', va='center')

    # Processes
    procs = [
        ("1.0", "Code Ingestion\n& Validation", 3.0, 4.4),
        ("2.0", "AST Parsing &\nStylometry Engine", 5.6, 4.4),
        ("3.0", "Vectorization &\nScaling", 8.2, 4.4),
        ("4.0", "Random Forest\nInference", 8.2, 2.0),
        ("5.0", "Attribution &\nResult Serialization", 4.5, 2.0)
    ]
    for num, lbl, px, py in procs:
        c = Circle((px, py), 0.75, fc=C['teal_light'], ec=C['teal'], lw=1.6, zorder=3)
        ax.add_patch(c)
        ax.text(px, py + 0.22, num, fontsize=8.2, fontweight='bold', color=C['teal'], ha='center', zorder=4)
        ax.text(px, py - 0.15, lbl, fontsize=7.2, fontweight='bold', color=C['navy'], ha='center', zorder=4)

    # Data Store D1: model.pkl
    ax.plot([7.2, 9.2], [0.6, 0.6], color=C['slate'], lw=1.6)
    ax.plot([7.2, 9.2], [1.1, 1.1], color=C['slate'], lw=1.6)
    ax.plot([7.2, 7.2], [0.6, 1.1], color=C['slate'], lw=1.6)
    ax.text(8.2, 0.85, "D1: Pre-trained Classifier (model.pkl)", fontsize=7.4, fontweight='bold', color=C['navy'], ha='center', va='center')

    # Connecting arrows
    draw_arrow(ax, 2.0, 3.6, 2.35, 4.2, "Raw Code", ec=C['blue'])
    draw_arrow(ax, 3.75, 4.4, 4.85, 4.4, "Validated Code", ec=C['blue'])
    draw_arrow(ax, 6.35, 4.4, 7.45, 4.4, "22 Raw Features", ec=C['blue'])
    draw_arrow(ax, 8.2, 3.65, 8.2, 2.75, "1x22 Feature Vector", ec=C['blue'])
    draw_arrow(ax, 8.2, 1.1, 8.2, 1.25, "Model Weights & Estimators", ec=C['slate'], dashed=True)
    draw_arrow(ax, 7.45, 2.0, 5.25, 2.0, "Class Probabilities (5 Classes)", ec=C['teal'])
    draw_arrow(ax, 3.75, 2.0, 1.7, 2.8, "Predicted Author & Top 5 Reasons", ec=C['teal'])

    plt.savefig('synopsis_assets/fig_3_3_dfd1.png', bbox_inches='tight', dpi=220)
    plt.close()

# -------------------------------------------------------------
# 4. FIG 3.4: ACTIVITY DIAGRAM
# -------------------------------------------------------------
def gen_activity():
    fig, ax = create_fig(8.5, 6.2, "Figure 3.4: Activity Diagram for Code Authorship Analysis")
    # Start node
    c_start = Circle((4.25, 5.6), 0.16, fc=C['navy'], ec=C['navy'], zorder=4)
    ax.add_patch(c_start)

    draw_box(ax, 4.25, 4.9, 3.4, 0.55, "User inputs Python source code", fc=C['blue_light'], ec=C['blue_border'])
    draw_arrow(ax, 4.25, 5.44, 4.25, 5.18)

    draw_box(ax, 4.25, 4.0, 3.4, 0.55, "Validate input length (>= 20 chars)", fc=C['blue_light'], ec=C['blue_border'])
    draw_arrow(ax, 4.25, 4.62, 4.25, 4.28)

    # Decision diamond
    diam = FancyBboxPatch((3.75, 3.0), 1.0, 0.5, boxstyle='round,pad=0.05', fc=C['amber_light'], ec=C['amber'], lw=1.5)
    ax.add_patch(diam)
    ax.text(4.25, 3.25, "Length OK?", fontsize=7.8, fontweight='bold', color=C['amber'], ha='center', va='center')
    draw_arrow(ax, 4.25, 3.72, 4.25, 3.5)

    # Valid path
    draw_box(ax, 4.25, 2.2, 3.4, 0.55, "Extract 22 Stylometric & AST Features", fc=C['teal_light'], ec=C['teal_border'])
    draw_arrow(ax, 4.25, 3.0, 4.25, 2.48, "Yes", ec=C['teal'])

    # Invalid path
    draw_box(ax, 1.5, 3.25, 2.2, 0.55, "Display Validation Error", fc='#fee2e2', ec='#fca5a5', tc='#b91c1c')
    draw_arrow(ax, 3.75, 3.25, 2.6, 3.25, "No", ec='#b91c1c')

    draw_box(ax, 4.25, 1.3, 3.4, 0.55, "Run Random Forest Classifier & Calc Ranks", fc=C['teal_light'], ec=C['teal_border'])
    draw_arrow(ax, 4.25, 1.92, 4.25, 1.58)

    draw_box(ax, 4.25, 0.45, 3.4, 0.55, "Render Winner Banner & Confidence Meters", fc=C['blue_light'], ec=C['blue_border'])
    draw_arrow(ax, 4.25, 1.02, 4.25, 0.73)

    plt.savefig('synopsis_assets/fig_3_4_activity.png', bbox_inches='tight', dpi=220)
    plt.close()

# -------------------------------------------------------------
# 5. FIG 3.5: FLOWCHART
# -------------------------------------------------------------
def gen_flowchart():
    fig, ax = create_fig(8.5, 6.2, "Figure 3.5: Flowchart of Stylometric Detection Pipeline")
    # Oval Start
    draw_box(ax, 4.25, 5.6, 2.0, 0.45, "Start", fc=C['navy'], ec=C['navy'], tc='white', r=0.25)
    draw_box(ax, 4.25, 4.8, 3.6, 0.55, "Input: Code Snippet via POST /analyze", fc=C['blue_light'], ec=C['blue_border'])
    draw_arrow(ax, 4.25, 5.37, 4.25, 5.08)

    draw_box(ax, 4.25, 3.9, 3.6, 0.55, "Parse AST Tree & Regex Pattern Matching", fc=C['blue_light'], ec=C['blue_border'])
    draw_arrow(ax, 4.25, 4.52, 4.25, 4.18)

    draw_box(ax, 4.25, 3.0, 3.6, 0.55, "Compute 22 Normalized Stylometric Metrics", fc=C['teal_light'], ec=C['teal_border'])
    draw_arrow(ax, 4.25, 3.62, 4.25, 3.28)

    draw_box(ax, 4.25, 2.1, 3.6, 0.55, "Predict 5-Class Probabilities with Random Forest", fc=C['teal_light'], ec=C['teal_border'])
    draw_arrow(ax, 4.25, 2.72, 4.25, 2.38)

    draw_box(ax, 4.25, 1.2, 3.6, 0.55, "Sort Classes & Identify Top 5 Contributing Features", fc=C['amber_light'], ec=C['amber_border'])
    draw_arrow(ax, 4.25, 1.82, 4.25, 1.48)

    draw_box(ax, 4.25, 0.4, 2.0, 0.45, "End / Return JSON", fc=C['navy'], ec=C['navy'], tc='white', r=0.25)
    draw_arrow(ax, 4.25, 0.92, 4.25, 0.63)

    plt.savefig('synopsis_assets/fig_3_5_flowchart.png', bbox_inches='tight', dpi=220)
    plt.close()

# -------------------------------------------------------------
# 6. FIG 3.6: CLASS DIAGRAM
# -------------------------------------------------------------
def gen_class_diag():
    fig, ax = create_fig(9.5, 5.8, "Figure 3.6: Object-Oriented Class Diagram")
    def class_box(cx, cy, w, h, name, attrs, methods):
        # Outer box
        b = FancyBboxPatch((cx - w/2, cy - h/2), w, h, boxstyle='square,pad=0', fc='white', ec=C['dark_blue'], lw=1.6, zorder=2)
        ax.add_patch(b)
        # Header bar
        hb = FancyBboxPatch((cx - w/2, cy + h/2 - 0.5), w, 0.5, boxstyle='square,pad=0', fc=C['dark_blue'], ec=C['dark_blue'], lw=1.6, zorder=3)
        ax.add_patch(hb)
        ax.text(cx, cy + h/2 - 0.25, name, fontsize=8.8, fontweight='bold', color='white', ha='center', va='center', zorder=4)
        # Attrs
        ay = cy + h/2 - 0.65
        for a in attrs:
            ax.text(cx - w/2 + 0.15, ay, a, fontsize=7.2, color=C['slate'], va='top', zorder=4)
            ay -= 0.24
        # Divider
        ax.plot([cx - w/2, cx + w/2], [ay, ay], color='#cbd5e1', lw=1.0, zorder=3)
        ay -= 0.15
        # Methods
        for m in methods:
            ax.text(cx - w/2 + 0.15, ay, m, fontsize=7.2, color=C['dark_blue'], va='top', zorder=4)
            ay -= 0.24

    # CodeSenseApp
    class_box(2.0, 4.0, 3.2, 2.4, "CodeSenseAPI (Flask)", 
              ["- app: Flask", "- model_path: str", "- classes: list[str]"],
              ["+ analyze(): Response", "+ stats(): Response", "+ health(): Response"])

    # FeatureExtractor
    class_box(6.8, 4.0, 3.6, 2.4, "FeatureExtractor",
              ["+ FEATURE_NAMES: list[str]", "- code_str: str", "- tree: ast.AST"],
              ["+ extract_features(code): dict", "+ features_to_vector(dict): list", "- _count_docstrings(): int", "- _calc_nesting_depth(): int"])

    # ModelPredictor
    class_box(4.4, 1.4, 3.6, 2.0, "ModelPredictor",
              ["- rf_model: RandomForestClassifier", "- feature_importances: list[dict]"],
              ["+ predict(vector): str", "+ predict_proba(vector): ndarray", "+ get_top_reasons(features): list"])

    # Connections
    draw_arrow(ax, 3.6, 4.0, 5.0, 4.0, "delegates to", ec=C['slate'])
    draw_arrow(ax, 3.2, 3.0, 3.8, 2.4, "queries", ec=C['slate'])
    draw_arrow(ax, 5.8, 3.0, 5.0, 2.4, "feeds vector", ec=C['slate'])

    plt.savefig('synopsis_assets/fig_3_6_class.png', bbox_inches='tight', dpi=220)
    plt.close()

# -------------------------------------------------------------
# 7. FIG 3.7: ER DIAGRAM
# -------------------------------------------------------------
def gen_er_diag():
    fig, ax = create_fig(9.5, 5.6, "Figure 3.7: Entity-Relationship (ER) Diagram")
    def entity(cx, cy, w, h, name, pk, attrs):
        b = FancyBboxPatch((cx - w/2, cy - h/2), w, h, boxstyle='square,pad=0', fc=C['blue_light'], ec=C['blue'], lw=1.6, zorder=2)
        ax.add_patch(b)
        hb = FancyBboxPatch((cx - w/2, cy + h/2 - 0.45), w, 0.45, boxstyle='square,pad=0', fc=C['blue'], ec=C['blue'], lw=1.6, zorder=3)
        ax.add_patch(hb)
        ax.text(cx, cy + h/2 - 0.22, name, fontsize=8.6, fontweight='bold', color='white', ha='center', va='center', zorder=4)
        ax.text(cx - w/2 + 0.15, cy + h/2 - 0.65, f"PK: {pk}", fontsize=7.4, fontweight='bold', color=C['amber'], va='top', zorder=4)
        ay = cy + h/2 - 0.90
        for a in attrs:
            ax.text(cx - w/2 + 0.15, ay, a, fontsize=7.2, color=C['slate'], va='top', zorder=4)
            ay -= 0.22

    def diamond_rel(cx, cy, label):
        d = FancyBboxPatch((cx - 0.7, cy - 0.35), 1.4, 0.7, boxstyle='round,pad=0.05', fc=C['amber_light'], ec=C['amber'], lw=1.5, zorder=3)
        ax.add_patch(d)
        ax.text(cx, cy, label, fontsize=7.4, fontweight='bold', color=C['amber'], ha='center', va='center', zorder=4)

    entity(1.8, 3.8, 2.6, 2.2, "CODE_SNIPPET", "snippet_id", ["- raw_code: TEXT", "- char_length: INT", "- line_count: INT", "- timestamp: DATETIME"])
    entity(7.5, 3.8, 2.8, 2.2, "FEATURE_VECTOR", "vector_id", ["FK: snippet_id", "- comment_ratio: FLOAT", "- docstring_count: INT", "- nesting_depth: INT", "- 19 other metrics..."])
    entity(4.65, 1.3, 3.0, 2.0, "PREDICTION_RESULT", "prediction_id", ["FK: snippet_id", "- predicted_label: VARCHAR", "- confidence: FLOAT", "- top_reasons: JSON"])

    diamond_rel(4.65, 3.8, "EXTRACTS")
    diamond_rel(1.8, 1.8, "PRODUCES")
    diamond_rel(7.5, 1.8, "EVALUATES")

    ax.plot([3.1, 3.95], [3.8, 3.8], color=C['slate'], lw=1.5)
    ax.plot([5.35, 6.1], [3.8, 3.8], color=C['slate'], lw=1.5)
    ax.plot([1.8, 1.8], [2.7, 2.15], color=C['slate'], lw=1.5)
    ax.plot([1.8, 3.15], [1.45, 1.45], color=C['slate'], lw=1.5)
    ax.plot([7.5, 7.5], [2.7, 2.15], color=C['slate'], lw=1.5)
    ax.plot([7.5, 6.15], [1.45, 1.45], color=C['slate'], lw=1.5)

    plt.savefig('synopsis_assets/fig_3_7_er.png', bbox_inches='tight', dpi=220)
    plt.close()

# -------------------------------------------------------------
# 8. FIG 3.8: SEQUENCE DIAGRAM
# -------------------------------------------------------------
def gen_seq_diag():
    fig, ax = create_fig(9.8, 5.8, "Figure 3.8: Sequence Diagram of Client-Server-Model Interaction")
    participants = [
        ("User", 1.0),
        ("Browser UI\n(app.js)", 3.0),
        ("Flask Server\n(app.py)", 5.2),
        ("Feature Extractor\n(AST)", 7.3),
        ("Random Forest\n(model.pkl)", 9.0)
    ]
    for name, px in participants:
        draw_box(ax, px, 5.0, 1.5, 0.65, name, fc=C['blue_light'], ec=C['blue_border'])
        ax.plot([px, px], [1.0, 4.67], color='#94a3b8', linestyle='--', lw=1.4)

    # Sequence calls
    calls = [
        (4.4, 1.0, 3.0, "1: Paste code & Click 'Analyze'", False),
        (3.9, 3.0, 5.2, "2: POST /analyze {code: str}", False),
        (3.4, 5.2, 7.3, "3: extract_features(code)", False),
        (2.9, 7.3, 5.2, "4: return 22-feat dictionary", True),
        (2.4, 5.2, 9.0, "5: predict_proba(vector)", False),
        (1.9, 9.0, 5.2, "6: return 5 class probabilities", True),
        (1.4, 5.2, 3.0, "7: HTTP 200 {label, conf, top_reasons}", True),
        (1.0, 3.0, 1.0, "8: Render Winner Banner & Gauges", True)
    ]
    for sy, x1, x2, msg, is_return in calls:
        color = C['teal'] if is_return else C['blue']
        draw_arrow(ax, x1, sy, x2, sy, msg, tc=C['slate'], ec=color, lw=1.5, dashed=is_return)

    plt.savefig('synopsis_assets/fig_3_8_sequence.png', bbox_inches='tight', dpi=220)
    plt.close()

print("Generating all 8 software engineering diagrams...")
gen_architecture()
gen_dfd0()
gen_dfd1()
gen_activity()
gen_flowchart()
gen_class_diag()
gen_er_diag()
gen_seq_diag()
print("All 8 diagrams generated successfully in synopsis_assets/")
