"""
Redraws all 5 diagrams with clean, professional style using only matplotlib.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})

# ──────────────────────────────────────────────────────────────────────────────
# Shared colours
# ──────────────────────────────────────────────────────────────────────────────
C = {
    'navy'   : '#1a237e',
    'blue'   : '#1565c0',
    'lblue'  : '#bbdefb',
    'teal'   : '#006064',
    'lteal'  : '#b2ebf2',
    'orange' : '#e65100',
    'lorange': '#ffe0b2',
    'green'  : '#2e7d32',
    'lgreen' : '#c8e6c9',
    'purple' : '#6a1b9a',
    'lpurple': '#e1bee7',
    'red'    : '#b71c1c',
    'lred'   : '#ffcdd2',
    'bg'     : '#ffffff',
    'text'   : '#212121',
    'gray'   : '#546e7a',
    'lgray'  : '#eceff1',
}

def new_fig(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w); ax.set_ylim(0, h)
    ax.axis('off')
    fig.patch.set_facecolor(C['bg'])
    ax.set_facecolor(C['bg'])
    return fig, ax

def rbox(ax, cx, cy, w, h, label, sublabel='',
         fc='#bbdefb', ec='#1565c0', lc='#212121', fs=10, bold=False):
    """Rounded rectangle box."""
    b = FancyBboxPatch((cx-w/2, cy-h/2), w, h,
                        boxstyle='round,pad=0.12', fc=fc, ec=ec, lw=2, zorder=3)
    ax.add_patch(b)
    weight = 'bold' if bold else 'normal'
    dy = 0.1 if sublabel else 0
    ax.text(cx, cy+dy, label, ha='center', va='center',
            fontsize=fs, fontweight=weight, color=lc, zorder=4)
    if sublabel:
        ax.text(cx, cy-0.22, sublabel, ha='center', va='center',
                fontsize=fs-2, color=C['gray'], zorder=4, style='italic')

def hdr_box(ax, cx, cy, w, h, label, fc='#1565c0', lc='white', fs=11):
    """Solid header box."""
    b = FancyBboxPatch((cx-w/2, cy-h/2), w, h,
                        boxstyle='round,pad=0.08', fc=fc, ec=fc, lw=0, zorder=3)
    ax.add_patch(b)
    ax.text(cx, cy, label, ha='center', va='center',
            fontsize=fs, fontweight='bold', color=lc, zorder=4)

def arr(ax, x1, y1, x2, y2, label='', fc='#1565c0', lc='#37474f', lw=1.8):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=fc, lw=lw,
                                connectionstyle='arc3,rad=0.0'))
    if label:
        mx, my = (x1+x2)/2, (y1+y2)/2
        ax.text(mx+0.06, my+0.06, label, fontsize=8, color=lc,
                ha='left', va='bottom',
                bbox=dict(fc='white', ec='none', pad=1))

def bidir(ax, x1, y1, x2, y2, label=''):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='<->', color=C['blue'], lw=2.0))
    if label:
        mx, my = (x1+x2)/2, (y1+y2)/2
        ax.text(mx+0.06, my+0.06, label, fontsize=8, color=C['gray'],
                bbox=dict(fc='white', ec='none', pad=1))

def title(ax, w, h, text):
    ax.text(w/2, h-0.28, text, ha='center', va='center',
            fontsize=13, fontweight='bold', color=C['navy'])
    ax.plot([0.4, w-0.4], [h-0.42, h-0.42], color=C['navy'], lw=1.5)


# ══════════════════════════════════════════════════════════════════════════════
# 1. SYSTEM ARCHITECTURE
# ══════════════════════════════════════════════════════════════════════════════
W, H = 14, 6
fig, ax = new_fig(W, H)
title(ax, W, H, 'System Architecture – AI vs Human Code Detector')

# Layer backgrounds
for (y, lh, lbl, fc) in [
    (4.5, 1.0, 'Presentation Layer (Frontend)', '#e8f5e9'),
    (2.9, 1.3, 'Application Layer (Backend)', '#fff3e0'),
    (1.1, 1.5, 'ML Layer', '#fce4ec'),
]:
    ax.add_patch(FancyBboxPatch((0.3, y-lh/2), W-0.6, lh,
                 boxstyle='round,pad=0.05', fc=fc, ec='#ccc', lw=1, zorder=1))
    ax.text(0.55, y+lh/2-0.2, lbl, fontsize=8, color=C['gray'], style='italic')

# Frontend boxes
rbox(ax,  2.5, 4.5, 2.0, 0.65, 'User Browser',      'index.html', C['lgreen'], C['green'], bold=True)
rbox(ax,  5.5, 4.5, 2.2, 0.65, 'Detector Page',     'detector.html', C['lgreen'], C['green'])
rbox(ax,  8.5, 4.5, 2.2, 0.65, 'Stats Page',        'model-stats.html', C['lgreen'], C['green'])
rbox(ax, 11.5, 4.5, 2.0, 0.65, 'How It Works',      'how-it-works.html', C['lgreen'], C['green'])

# Backend box
rbox(ax, 5.2, 2.9, 3.0, 0.7, 'Flask REST API', 'app.py  :5001', C['lorange'], C['orange'], bold=True)
rbox(ax, 9.5, 2.9, 2.8, 0.7, 'CORS Middleware', 'flask-cors', C['lorange'], C['orange'])

# ML boxes
rbox(ax,  3.0, 1.1, 2.8, 0.65, 'Feature Extractor',  'feature_extractor.py  (22 features)', C['lred'], C['red'])
rbox(ax,  7.0, 1.1, 2.8, 0.65, 'Random Forest Model', 'RandomForestClassifier (sklearn)', C['lpurple'], C['purple'])
rbox(ax, 11.0, 1.1, 2.4, 0.65, 'model.pkl',           'joblib saved model', C['lpurple'], C['purple'])

# Arrows
arr(ax, 4.5, 4.5, 4.5, 3.25, 'POST /predict\n(JSON)', C['orange'])
arr(ax, 6.6, 3.25, 6.6, 4.5, 'Prediction JSON',       C['green'])
arr(ax, 5.2, 2.55, 3.0, 1.43, 'Raw code',             C['red'])
arr(ax, 3.0, 0.78, 7.0, 0.78, '', C['purple'])
ax.text(5.0, 0.62, '22 feature values', ha='center', fontsize=8, color=C['gray'])
arr(ax, 9.8, 1.1, 11.0, 1.1, 'Load on start', C['purple'])
arr(ax, 7.0, 1.43, 5.2, 2.55, 'Prediction + Confidence', C['orange'])

plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig('/tmp/diag_architecture.png', dpi=220, bbox_inches='tight', facecolor='white')
plt.close()
print("1. Architecture done")


# ══════════════════════════════════════════════════════════════════════════════
# 2. DATA FLOW DIAGRAM – Level 1
# ══════════════════════════════════════════════════════════════════════════════
W, H = 14, 7
fig, ax = new_fig(W, H)
title(ax, W, H, 'Data Flow Diagram (DFD) – Level 1 – AI vs Human Code Detector')

# External entities (plain rectangles with thick border)
def ext(ax, cx, cy, label):
    b = FancyBboxPatch((cx-1.1, cy-0.38), 2.2, 0.76,
                        boxstyle='square,pad=0', fc=C['lgray'], ec=C['gray'], lw=2.5, zorder=3)
    ax.add_patch(b)
    ax.text(cx, cy, label, ha='center', va='center', fontsize=10, fontweight='bold', zorder=4)

# Processes (circles)
def proc(ax, cx, cy, num, label, r=0.62):
    circ = plt.Circle((cx, cy), r, fc=C['lorange'], ec=C['orange'], lw=2.5, zorder=3)
    ax.add_patch(circ)
    ax.text(cx, cy+0.17, f'P{num}', ha='center', va='center',
            fontsize=8, fontweight='bold', color=C['orange'], zorder=4)
    ax.text(cx, cy-0.15, label, ha='center', va='center',
            fontsize=8, color=C['text'], zorder=4, multialignment='center')

# Data stores (open-ended rectangles)
def ds(ax, cx, cy, label, w=2.8):
    ax.plot([cx-w/2, cx+w/2], [cy+0.28, cy+0.28], color=C['green'], lw=2)
    ax.plot([cx-w/2, cx+w/2], [cy-0.28, cy-0.28], color=C['green'], lw=2)
    ax.plot([cx-w/2, cx-w/2], [cy-0.28, cy+0.28], color=C['green'], lw=2)
    ax.fill_between([cx-w/2, cx+w/2], cy-0.28, cy+0.28, color=C['lgreen'], zorder=2)
    ax.text(cx-w/2+0.12, cy, label, ha='left', va='center', fontsize=8.5,
            fontweight='bold', color=C['green'], zorder=4)

# Elements
ext(ax, 1.2, 5.5, 'USER')
ext(ax, 1.2, 1.5, 'USER')

proc(ax, 3.8,  5.5, 1, 'Receive\n& Validate')
proc(ax, 7.0,  5.5, 2, 'Extract\nFeatures')
proc(ax, 10.8, 5.5, 3, 'ML Model\nPredict')
proc(ax, 10.8, 3.0, 4, 'Format\nResult')
proc(ax, 7.0,  1.5, 5, 'Display\nResult')

ds(ax, 4.5,  3.0, 'DS1: model.pkl (joblib)')
ds(ax, 9.0,  3.0, 'DS2: Feature Profiles')

# Arrows with labels
arr(ax, 2.3,  5.5, 3.18, 5.5, 'Code Snippet',      C['blue'])
arr(ax, 4.42, 5.5, 6.38, 5.5, 'Validated Code',     C['blue'])
arr(ax, 7.62, 5.5, 10.18, 5.5, '22 Feature Values', C['orange'])
arr(ax, 10.8, 4.88, 10.8, 3.62, 'Class + Probabilities', C['purple'])
arr(ax, 10.18, 3.0, 7.62, 1.7, 'JSON Response',    C['green'])
arr(ax, 6.38, 1.5, 2.3,  1.5, 'Prediction + Breakdown', C['blue'])
arr(ax, 5.5, 3.0, 7.0, 4.9, 'Load Model', C['green'])
arr(ax, 9.8, 3.1, 10.18, 3.3, 'Feature Ranges', C['orange'])

# Legend
ax.add_patch(FancyBboxPatch((0.2, 0.1), 4.5, 0.9, boxstyle='round,pad=0.1',
             fc='white', ec='#ccc', lw=1, zorder=3))
ax.add_patch(FancyBboxPatch((0.35, 0.48), 0.4, 0.35, boxstyle='square,pad=0',
             fc=C['lgray'], ec=C['gray'], lw=1.5, zorder=4))
ax.text(0.85, 0.65, 'External Entity', fontsize=8, va='center')
c2 = plt.Circle((0.55, 0.28), 0.14, fc=C['lorange'], ec=C['orange'], lw=1.5, zorder=4)
ax.add_patch(c2)
ax.text(0.85, 0.28, 'Process', fontsize=8, va='center')
ax.plot([2.6, 3.4], [0.65, 0.65], color=C['green'], lw=2)
ax.plot([2.6, 3.4], [0.46, 0.46], color=C['green'], lw=2)
ax.plot([2.6, 2.6], [0.46, 0.65], color=C['green'], lw=2)
ax.text(3.5, 0.55, 'Data Store', fontsize=8, va='center')

plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig('/tmp/diag_dfd.png', dpi=220, bbox_inches='tight', facecolor='white')
plt.close()
print("2. DFD done")


# ══════════════════════════════════════════════════════════════════════════════
# 3. USE CASE DIAGRAM
# ══════════════════════════════════════════════════════════════════════════════
W, H = 14, 9
fig, ax = new_fig(W, H)
title(ax, W, H, 'Use Case Diagram – AI vs Human Code Detector')

# System boundary
sys = FancyBboxPatch((2.8, 0.5), 9.5, 7.8,
                      boxstyle='square,pad=0', fc='#f9fbe7', ec=C['navy'], lw=2.5, zorder=1)
ax.add_patch(sys)
ax.text(7.55, 8.1, 'AI vs Human Code Detector System', ha='center', fontsize=10,
        color=C['navy'], fontweight='bold')

# Actor
def actor(ax, cx, cy, label):
    # Head
    ax.add_patch(plt.Circle((cx, cy+0.65), 0.28, fc=C['lblue'], ec=C['blue'], lw=2, zorder=5))
    # Body
    ax.plot([cx, cx],       [cy+0.37, cy-0.15], color=C['blue'], lw=2.5, zorder=5)
    # Arms
    ax.plot([cx-0.38, cx+0.38], [cy+0.10, cy+0.10], color=C['blue'], lw=2.5, zorder=5)
    # Legs
    ax.plot([cx, cx-0.38], [cy-0.15, cy-0.65], color=C['blue'], lw=2.5, zorder=5)
    ax.plot([cx, cx+0.38], [cy-0.15, cy-0.65], color=C['blue'], lw=2.5, zorder=5)
    ax.text(cx, cy-0.9, label, ha='center', fontsize=10, fontweight='bold', color=C['blue'])

actor(ax, 1.4, 4.5, 'User')

# Use cases
uc_positions = [
    (6.0, 7.3, 'UC1: Submit Code\nSnippet',            C['lorange'], C['orange']),
    (6.0, 5.9, 'UC2: View Detection\nResult',           C['lorange'], C['orange']),
    (6.0, 4.5, 'UC3: View Confidence\nScore & Chart',   C['lorange'], C['orange']),
    (6.0, 3.1, 'UC4: View Feature\nBreakdown',          C['lorange'], C['orange']),
    (6.0, 1.7, 'UC5: View Model\nStatistics',           C['lorange'], C['orange']),
]
for (cx, cy, lbl, fc, ec) in uc_positions:
    el = mpatches.Ellipse((cx, cy), 3.3, 0.9, fc=fc, ec=ec, lw=2, zorder=3)
    ax.add_patch(el)
    ax.text(cx, cy, lbl, ha='center', va='center', fontsize=8.5,
            fontweight='bold', zorder=4, multialignment='center')

# System use cases (internal processes)
sys_uc = [
    (10.5, 6.6, 'SYS1: Extract\n22 Features',    C['lgreen'],  C['green']),
    (10.5, 4.5, 'SYS2: Run Random\nForest Model', C['lgreen'],  C['green']),
    (10.5, 2.4, 'SYS3: Return JSON\nPrediction',  C['lgreen'],  C['green']),
]
for (cx, cy, lbl, fc, ec) in sys_uc:
    el = mpatches.Ellipse((cx, cy), 3.0, 0.9, fc=fc, ec=ec, lw=2, zorder=3)
    ax.add_patch(el)
    ax.text(cx, cy, lbl, ha='center', va='center', fontsize=8.5,
            fontweight='bold', zorder=4, multialignment='center')

# Association lines (user → use cases)
for (_, cy, *_) in uc_positions:
    ax.plot([1.9, 4.35], [4.5, cy], color=C['blue'], lw=1.5, zorder=2)

# Include relationships (dashed)
includes = [(7.65, 7.3, 9.0, 6.6), (7.65, 5.9, 9.0, 4.5), (7.65, 3.1, 9.0, 2.4)]
for (x1, y1, x2, y2) in includes:
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=C['green'], lw=1.5,
                                linestyle='dashed'))
    mx, my = (x1+x2)/2, (y1+y2)/2
    ax.text(mx, my+0.12, '«include»', fontsize=7.5, color=C['green'],
            ha='center', style='italic',
            bbox=dict(fc='white', ec='none', pad=1))

# Legend
ax.add_patch(FancyBboxPatch((3.0, 0.6), 5.5, 0.75, boxstyle='round,pad=0.1',
             fc='white', ec='#ccc', lw=1, zorder=10))
ax.add_patch(mpatches.Ellipse((3.7, 0.97), 0.9, 0.37, fc=C['lorange'],
             ec=C['orange'], lw=1.5, zorder=11))
ax.text(4.25, 0.97, 'User Use Case', fontsize=8, va='center')
ax.add_patch(mpatches.Ellipse((5.8, 0.97), 0.9, 0.37, fc=C['lgreen'],
             ec=C['green'], lw=1.5, zorder=11))
ax.text(6.35, 0.97, 'System Process', fontsize=8, va='center')

plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig('/tmp/diag_usecase.png', dpi=220, bbox_inches='tight', facecolor='white')
plt.close()
print("3. Use Case done")


# ══════════════════════════════════════════════════════════════════════════════
# 4. ER DIAGRAM
# ══════════════════════════════════════════════════════════════════════════════
W, H = 16, 9
fig, ax = new_fig(W, H)
title(ax, W, H, 'Entity Relationship (ER) Diagram – AI vs Human Code Detector')

def er_entity(ax, cx, cy, name, attrs, w=3.1):
    """Draw a proper ER entity box with header and attribute rows."""
    rh = 0.42
    n  = len(attrs)
    total_h = rh * (n + 1)
    top = cy + total_h / 2

    # Header
    hb = FancyBboxPatch((cx-w/2, top-rh), w, rh,
                          boxstyle='round,pad=0.05', fc=C['blue'], ec=C['blue'], lw=0, zorder=3)
    ax.add_patch(hb)
    ax.text(cx, top-rh/2, name, ha='center', va='center',
            fontsize=10, fontweight='bold', color='white', zorder=4)

    # Attribute rows
    for i, (attr, is_pk) in enumerate(attrs):
        ry = top - rh*(i+2)
        bg = '#dde8f7' if i % 2 == 0 else '#eef4fc'
        ab = FancyBboxPatch((cx-w/2, ry), w, rh,
                             boxstyle='square,pad=0', fc=bg, ec='#90caf9', lw=1, zorder=3)
        ax.add_patch(ab)
        icon = '🔑 ' if is_pk else '    '
        ax.text(cx - w/2 + 0.15, ry + rh/2,
                ('PK  ' if is_pk else '      ') + attr,
                ha='left', va='center', fontsize=8.5, zorder=4,
                color=C['red'] if is_pk else C['text'], fontweight='bold' if is_pk else 'normal')
    # Outer border
    full = FancyBboxPatch((cx-w/2, top-total_h), w, total_h,
                           boxstyle='round,pad=0.05', fill=False, ec=C['blue'], lw=2, zorder=5)
    ax.add_patch(full)
    return (cx, top - total_h)  # bottom-center

def diamond(ax, cx, cy, label, w=1.3, h=0.55):
    d = plt.Polygon([(cx, cy+h/2), (cx+w/2, cy), (cx, cy-h/2), (cx-w/2, cy)],
                     fc='#fff9c4', ec='#f9a825', lw=2, zorder=3)
    ax.add_patch(d)
    ax.text(cx, cy, label, ha='center', va='center', fontsize=8.5, fontweight='bold', zorder=4)

def rel_line(ax, x1, y1, x2, y2, card1='', card2=''):
    ax.plot([x1, x2], [y1, y2], color=C['gray'], lw=1.8, zorder=2)
    if card1:
        ax.text(x1+(x2-x1)*0.12, y1+(y2-y1)*0.12, card1,
                fontsize=9, fontweight='bold', color=C['navy'])
    if card2:
        ax.text(x1+(x2-x1)*0.82, y1+(y2-y1)*0.82, card2,
                fontsize=9, fontweight='bold', color=C['navy'])

# Entities
er_entity(ax, 2.2, 7.2, 'SESSION',
          [('session_id', True), ('timestamp', False), ('ip_address', False), ('language', False)])
er_entity(ax, 6.5, 7.8, 'CODE_INPUT',
          [('input_id', True), ('session_id (FK)', False), ('raw_code_text', False),
           ('code_length', False), ('submitted_at', False)])
er_entity(ax, 11.5, 7.8, 'FEATURE_VECTOR',
          [('vector_id', True), ('input_id (FK)', False), ('avg_line_length', False),
           ('comment_ratio', False), ('type_hint_count', False),
           ('docstring_count', False), ('... 22 features', False)])
er_entity(ax, 6.5, 2.4, 'PREDICTION_RESULT',
          [('result_id', True), ('input_id (FK)', False), ('predicted_class', False),
           ('confidence_score', False), ('top_features (JSON)', False), ('model_version', False)])
er_entity(ax, 11.5, 2.4, 'ML_MODEL',
          [('model_id', True), ('model_name', False), ('accuracy', False),
           ('trained_on', False), ('algorithm', False)])

# Relationship diamonds
diamond(ax, 4.35, 6.7, 'initiates')
diamond(ax, 9.0,  6.7, 'has')
diamond(ax, 9.0,  4.2, 'produces')
diamond(ax, 9.0,  2.0, 'uses')

# Lines
rel_line(ax, 3.75, 6.7, 3.4, 6.7, '1', '')
ax.plot([2.2, 2.2], [5.7, 6.7], color=C['gray'], lw=1.8, zorder=2)
ax.plot([2.2, 3.4], [6.7, 6.7], color=C['gray'], lw=1.8, zorder=2)
ax.plot([4.35, 5.35], [6.7+0.28, 7.5], color=C['gray'], lw=1.8, zorder=2)
ax.text(5.0, 7.3, 'N', fontsize=9, fontweight='bold', color=C['navy'])

rel_line(ax, 7.65, 6.7, 8.35, 6.7, '1', '')
rel_line(ax, 9.65, 6.7, 10.0, 6.7)
ax.text(10.1, 6.8, '1', fontsize=9, fontweight='bold', color=C['navy'])

ax.plot([6.5, 6.5], [4.9, 5.6], color=C['gray'], lw=1.8, zorder=2)
ax.plot([6.5, 9.0], [5.6, 5.6], color=C['gray'], lw=1.8, zorder=2)
ax.plot([9.0, 9.0], [5.6, 4.75], color=C['gray'], lw=1.8, zorder=2)
ax.text(9.15, 5.2, '1', fontsize=9, fontweight='bold', color=C['navy'])
ax.text(6.65, 5.0, '1', fontsize=9, fontweight='bold', color=C['navy'])

ax.plot([9.0, 9.0], [3.65, 2.28], color=C['gray'], lw=1.8, zorder=2)
ax.plot([9.0, 10.0], [2.28, 2.28], color=C['gray'], lw=1.8, zorder=2)
ax.text(10.1, 2.38, '1', fontsize=9, fontweight='bold', color=C['navy'])

plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig('/tmp/diag_er.png', dpi=220, bbox_inches='tight', facecolor='white')
plt.close()
print("4. ER done")


# ══════════════════════════════════════════════════════════════════════════════
# 5. DATABASE DESIGN
# ══════════════════════════════════════════════════════════════════════════════
W, H = 16, 10
fig, ax = new_fig(W, H)
title(ax, W, H, 'Database Design – AI vs Human Code Detector')

def db_table(ax, lx, ty, name, cols, col_ws, col_heads, fc='#dde8f7', hfc=C['blue']):
    rh    = 0.42
    total_w = sum(col_ws)

    # Title row
    ax.add_patch(FancyBboxPatch((lx, ty-rh), total_w, rh,
                 boxstyle='round,pad=0.05', fc=hfc, ec=hfc, lw=0, zorder=3))
    ax.text(lx+total_w/2, ty-rh/2, name, ha='center', va='center',
            fontsize=10, fontweight='bold', color='white', zorder=4)

    # Column header row
    cx = lx
    for i, ch in enumerate(col_heads):
        ax.add_patch(FancyBboxPatch((cx, ty-2*rh), col_ws[i], rh,
                     boxstyle='square,pad=0', fc='#bbdefb', ec='#90caf9', lw=1, zorder=3))
        ax.text(cx+col_ws[i]/2, ty-1.5*rh, ch, ha='center', va='center',
                fontsize=8, fontweight='bold', color=C['navy'], zorder=4)
        cx += col_ws[i]

    # Data rows
    for ri, row in enumerate(cols):
        row_y = ty - rh * (3 + ri)
        cx    = lx
        bg    = '#f9fbe7' if ri % 2 == 0 else fc
        for ci, cell in enumerate(row):
            ax.add_patch(FancyBboxPatch((cx, row_y), col_ws[ci], rh,
                         boxstyle='square,pad=0', fc=bg, ec='#b0bec5', lw=0.7, zorder=3))
            color = C['red'] if ci == 3 and 'PK' in str(cell) else C['text']
            ax.text(cx+0.08, row_y+rh/2, str(cell), ha='left', va='center',
                    fontsize=8, zorder=4, color=color,
                    fontweight='bold' if 'PK' in str(cell) else 'normal')
            cx += col_ws[ci]

    # Outer border
    total_h = rh * (3 + len(cols))
    ax.add_patch(FancyBboxPatch((lx, ty-total_h), total_w, total_h,
                 boxstyle='round,pad=0.05', fill=False, ec=C['blue'], lw=2, zorder=5))

hdrs = ['Field Name', 'Type', 'Description', 'Key']
w4   = [2.0, 1.6, 3.2, 0.8]

db_table(ax, 0.3, 9.4, 'Table: CODE_INPUT', [
    ('input_id',       'INTEGER',  'Unique code input identifier',       'PK'),
    ('session_id',     'INTEGER',  'Links to SESSION table',             'FK'),
    ('raw_code_text',  'TEXT',     'The full submitted Python snippet',  '—'),
    ('code_length',    'INTEGER',  'Total character count of snippet',   '—'),
    ('submitted_at',   'DATETIME', 'Timestamp when submitted',           '—'),
], w4, hdrs, fc='#e8f5e9', hfc=C['green'])

db_table(ax, 8.0, 9.4, 'Table: FEATURE_VECTOR', [
    ('vector_id',        'INTEGER', 'Unique vector identifier',           'PK'),
    ('input_id',         'INTEGER', 'Links to CODE_INPUT',                'FK'),
    ('avg_line_length',  'FLOAT',   'Average chars per line',             '—'),
    ('comment_ratio',    'FLOAT',   'Ratio of comment lines',             '—'),
    ('type_hint_count',  'INTEGER', 'Count of type annotations',          '—'),
    ('docstring_count',  'INTEGER', 'Total docstrings found',             '—'),
    ('... 16 more',      'FLOAT',   'All 22 features stored as columns',  '—'),
], w4, hdrs, fc='#fce4ec', hfc=C['red'])

db_table(ax, 0.3, 4.6, 'Table: PREDICTION_RESULT', [
    ('result_id',        'INTEGER',     'Unique prediction identifier',      'PK'),
    ('input_id',         'INTEGER',     'Links to CODE_INPUT',               'FK'),
    ('predicted_class',  'VARCHAR(30)', 'Human/ChatGPT/Copilot/Claude/Gemini','—'),
    ('confidence_score', 'FLOAT',       'Top class probability 0.0–1.0',     '—'),
    ('all_probabilities','TEXT (JSON)', 'JSON object: {class: prob, ...}',   '—'),
    ('top_features',     'TEXT (JSON)', 'Top 5 contributing feature names',  '—'),
    ('model_version',    'VARCHAR(10)', 'Model file version used',           '—'),
], w4, hdrs, fc='#f3e5f5', hfc=C['purple'])

db_table(ax, 8.0, 4.6, 'Table: ML_MODEL', [
    ('model_id',    'INTEGER',      'Unique model record ID',          'PK'),
    ('model_name',  'VARCHAR(50)',  'RandomForest / GBC',              '—'),
    ('accuracy',    'FLOAT',        'Overall accuracy on test set',    '—'),
    ('trained_on',  'DATETIME',     'Date model was trained',          '—'),
    ('algorithm',   'VARCHAR(50)',  'sklearn class name',              '—'),
    ('file_path',   'VARCHAR(100)', 'Relative path to .pkl file',     '—'),
], w4, hdrs, fc='#fff3e0', hfc=C['orange'])

plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig('/tmp/diag_database.png', dpi=220, bbox_inches='tight', facecolor='white')
plt.close()
print("5. Database Design done")
print("\nALL 5 DIAGRAMS COMPLETE")
