# -*- coding: utf-8 -*-
"""Render CMIFuzz Architecture in EvoMal's crisp Times/STIX vector style with rich vector icons and tight layout."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon, Arc, Wedge, Rectangle

plt.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "font.size": 8.5,
})

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO_ROOT, "figures")
os.makedirs(OUT_DIR, exist_ok=True)

NAVY = "#1F4E79"
NAVY_BG = "#F4F8FC"
CRIMSON = "#9E2A2B"
CRIMSON_BG = "#FDF5F5"
OCHRE = "#B87D14"
OCHRE_BG = "#FDFBF5"
TEAL = "#1F6E58"
TEAL_BG = "#F2FAF7"
SLATE = "#4B5563"
SLATE_LIGHT = "#94A3B8"
DARK = "#111827"
BORDER_GRAY = "#CBD5E1"


def rbox(ax, x, y, w, h, fc="white", ec=BORDER_GRAY, lw=1.0, rad=0.5, ls="-", zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(p)
    return p


def badge_circle(ax, cx, cy, label, bg=NAVY, r=0.92, fs=8.5, zorder=8):
    c = Circle((cx, cy), r, facecolor=bg, edgecolor="white", linewidth=0.9, zorder=zorder)
    ax.add_patch(c)
    ax.text(cx, cy - 0.03, label, fontsize=fs, fontweight="bold", color="white",
            ha="center", va="center", zorder=zorder + 1)


def pill(ax, cx, cy, text, fc="white", ec=BORDER_GRAY, tc=DARK, fs=6.4, py=0.14, italic=True, zorder=9):
    ax.text(
        cx, cy, text, fontsize=fs,
        fontstyle="italic" if italic else "normal",
        fontweight="bold" if not italic else "normal",
        color=tc, ha="center", va="center", zorder=zorder,
        bbox=dict(boxstyle=f"round,pad={py}", fc=fc, ec=ec, lw=0.65)
    )


def arrow(ax, x0, y0, x1, y1, color=SLATE, lw=1.25, ls="-", ms=8.8, rad=0.0, zorder=5):
    p = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>", mutation_scale=ms, linewidth=lw,
        linestyle=ls, color=color, shrinkA=0, shrinkB=0,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder
    )
    ax.add_patch(p)
    return p


# ==============================================================================
# Crisp Flat-Vector Scientific Icons
# ==============================================================================
def draw_padlock(ax, cx, cy, scale=0.68, color=NAVY, zorder=7):
    w, h = 1.0 * scale, 0.78 * scale
    ax.add_patch(Arc((cx, cy + 0.24 * scale), 0.62 * scale, 0.68 * scale, theta1=0, theta2=180,
                     lw=1.35 * scale, color=color, zorder=zorder))
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2 - 0.1 * scale), w, h,
                                boxstyle="round,pad=0,rounding_size=0.08",
                                facecolor=color, edgecolor="none", zorder=zorder))
    ax.add_patch(Circle((cx, cy - 0.1 * scale), 0.12 * scale, facecolor="white", zorder=zorder + 1))


def draw_check_circle(ax, cx, cy, r=0.44, bg=TEAL, zorder=7):
    ax.add_patch(Circle((cx, cy), r, fc=bg, ec="white", lw=0.5, zorder=zorder))
    ax.plot([cx - 0.42 * r, cx - 0.08 * r, cx + 0.46 * r],
            [cy - 0.02 * r, cy - 0.36 * r, cy + 0.38 * r],
            color="white", lw=1.15, solid_capstyle="round", zorder=zorder + 1)


def draw_cross_circle(ax, cx, cy, r=0.44, bg=CRIMSON, zorder=7):
    ax.add_patch(Circle((cx, cy), r, fc=bg, ec="white", lw=0.5, zorder=zorder))
    d = 0.38 * r
    ax.plot([cx - d, cx + d], [cy - d, cy + d], color="white", lw=1.1, solid_capstyle="round", zorder=zorder + 1)
    ax.plot([cx - d, cx + d], [cy + d, cy - d], color="white", lw=1.1, solid_capstyle="round", zorder=zorder + 1)


def draw_bolt_circle(ax, cx, cy, r=0.44, bg=CRIMSON, zorder=7):
    ax.add_patch(Circle((cx, cy), r, fc=bg, ec="white", lw=0.5, zorder=zorder))
    pts = [
        (cx + 0.10 * r, cy + 0.56 * r),
        (cx - 0.34 * r, cy - 0.04 * r),
        (cx + 0.04 * r, cy - 0.04 * r),
        (cx - 0.14 * r, cy - 0.58 * r),
        (cx + 0.36 * r, cy + 0.06 * r),
        (cx - 0.04 * r, cy + 0.06 * r),
    ]
    ax.add_patch(Polygon(pts, closed=True, fc="white", ec="none", zorder=zorder + 1))


def draw_pause_circle(ax, cx, cy, r=0.44, bg=OCHRE, zorder=7):
    ax.add_patch(Circle((cx, cy), r, fc=bg, ec="white", lw=0.5, zorder=zorder))
    ax.add_patch(Rectangle((cx - 0.30 * r, cy - 0.36 * r), 0.20 * r, 0.72 * r, fc="white", ec="none", zorder=zorder + 1))
    ax.add_patch(Rectangle((cx + 0.10 * r, cy - 0.36 * r), 0.20 * r, 0.72 * r, fc="white", ec="none", zorder=zorder + 1))


def draw_optical_wave_icon(ax, cx, cy, scale=0.65, color=TEAL, zorder=7):
    """Near-infrared emitter + radiating photon arcs."""
    ax.add_patch(Circle((cx - 0.35 * scale, cy), 0.26 * scale, fc=color, ec="none", zorder=zorder))
    for rr in (0.65, 1.05):
        ax.add_patch(Arc((cx - 0.35 * scale, cy), rr * 1.4 * scale, rr * 1.4 * scale,
                         theta1=-48, theta2=48, lw=1.05, color=color, zorder=zorder))


def draw_database_icon(ax, cx, cy, scale=0.65, color=OCHRE, zorder=7):
    """3-tier dataset split cylinder."""
    w, h = 1.2 * scale, 1.15 * scale
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                boxstyle="round,pad=0,rounding_size=0.14",
                                fc="#FEF3C7", ec=color, lw=0.95, zorder=zorder))
    for dy in (-0.18 * scale, 0.20 * scale):
        ax.plot([cx - w / 2 + 0.08 * scale, cx + w / 2 - 0.08 * scale], [cy + dy, cy + dy],
                color=color, lw=0.8, zorder=zorder + 1)


def draw_hand_cue_badge(ax, cx, cy, label, color=NAVY, scale=0.72, zorder=6):
    """Compact stylized motor-imagery hand cue badge (L / R)."""
    rbox(ax, cx - 1.15 * scale, cy - 0.65 * scale, 2.3 * scale, 1.3 * scale,
         fc="#EFF6FF" if color == NAVY else CRIMSON_BG, ec=color, lw=0.75, rad=0.25, zorder=zorder)
    # Stylized palm + 3 fingers
    hx = cx - 0.55 * scale
    ax.add_patch(Circle((hx, cy - 0.12 * scale), 0.26 * scale, fc=color, ec="none", zorder=zorder + 1))
    for dx, fh in [(-0.18, 0.34), (0.0, 0.42), (0.18, 0.32)]:
        ax.plot([hx + dx * scale, hx + dx * scale], [cy, cy + fh * scale],
                color=color, lw=1.1, solid_capstyle="round", zorder=zorder + 1)
    ax.text(cx + 0.48 * scale, cy - 0.02, label, fontsize=6.0, fontweight="bold",
            color=color, ha="center", va="center", zorder=zorder + 1)


def draw_clock_phase_icon(ax, cx, cy, r=0.48, color=CRIMSON, zorder=7):
    ax.add_patch(Circle((cx, cy), r, fc="white", ec=color, lw=0.95, zorder=zorder))
    ax.plot([cx, cx], [cy, cy + 0.62 * r], color=color, lw=1.0, zorder=zorder + 1)
    ax.plot([cx, cx + 0.55 * r], [cy, cy - 0.25 * r], color=color, lw=1.0, zorder=zorder + 1)
    ax.add_patch(Arc((cx, cy), 1.35 * r, 1.35 * r, theta1=-25, theta2=90, lw=0.7, ls="--", color=OCHRE, zorder=zorder))


def draw_zero_balance_icon(ax, cx, cy, r=0.48, color=TEAL, zorder=7):
    ax.add_patch(Circle((cx, cy), r, fc="white", ec=color, lw=0.95, zorder=zorder))
    ax.plot([cx - 0.58 * r, cx + 0.58 * r], [cy, cy], color=SLATE_LIGHT, lw=0.75, zorder=zorder + 1)
    ax.add_patch(Circle((cx - 0.3 * r, cy + 0.32 * r), 0.16 * r, fc=CRIMSON, ec="none", zorder=zorder + 2))
    ax.add_patch(Circle((cx + 0.3 * r, cy - 0.32 * r), 0.16 * r, fc=NAVY, ec="none", zorder=zorder + 2))


def draw_folder_alert_icon(ax, cx, cy, scale=0.65, color=OCHRE, zorder=7):
    pts = [
        (cx - 0.65 * scale, cy - 0.42 * scale),
        (cx + 0.65 * scale, cy - 0.42 * scale),
        (cx + 0.65 * scale, cy + 0.28 * scale),
        (cx + 0.05 * scale, cy + 0.28 * scale),
        (cx - 0.12 * scale, cy + 0.48 * scale),
        (cx - 0.65 * scale, cy + 0.48 * scale),
    ]
    ax.add_patch(Polygon(pts, closed=True, fc="#FEF3C7", ec=color, lw=0.85, zorder=zorder))
    ax.add_patch(Circle((cx + 0.32 * scale, cy - 0.08 * scale), 0.18 * scale, fc=CRIMSON, ec="none", zorder=zorder + 1))


def draw_grid_icon(ax, cx, cy, scale=0.65, color=OCHRE, zorder=7):
    s = 0.42 * scale
    g = 0.09 * scale
    cols = [(NAVY_BG, NAVY), ("#FEE2E2", CRIMSON), ("#E2E8F0", SLATE), ("#FECACA", CRIMSON)]
    k = 0
    for r in (0, -1):
        for c in (-1, 0):
            fc_c, ec_c = cols[k]
            ax.add_patch(Rectangle((cx + c * (s + g), cy + r * (s + g)), s, s,
                                   fc=fc_c, ec=ec_c, lw=0.75, zorder=zorder))
            k += 1


def draw_wave_filter_icon(ax, cx, cy, scale=0.75, color=TEAL, zorder=7):
    rbox(ax, cx - 0.75 * scale, cy - 0.55 * scale, 1.5 * scale, 1.1 * scale,
         fc="white", ec=color, lw=0.85, rad=0.18, zorder=zorder)
    tx = np.linspace(-0.55, 0.55, 30) * scale
    y_raw = 0.22 * scale * np.sin(10 * tx / scale)
    y_lp = 0.16 * scale * np.sin(3.5 * tx / scale)
    ax.plot(cx + tx, cy + y_raw, color=SLATE_LIGHT, lw=0.7, ls=":", zorder=zorder + 1)
    ax.plot(cx + tx, cy + y_lp, color=color, lw=1.15, zorder=zorder + 2)


def draw_gear_shield_icon(ax, cx, cy, scale=0.75, color=NAVY, zorder=7):
    pts = [
        (cx, cy + 0.56 * scale),
        (cx + 0.48 * scale, cy + 0.32 * scale),
        (cx + 0.38 * scale, cy - 0.20 * scale),
        (cx, cy - 0.56 * scale),
        (cx - 0.38 * scale, cy - 0.20 * scale),
        (cx - 0.48 * scale, cy + 0.32 * scale),
    ]
    ax.add_patch(Polygon(pts, closed=True, fc=NAVY_BG, ec=color, lw=0.95, zorder=zorder))
    ax.add_patch(Circle((cx, cy), 0.21 * scale, fc="white", ec=color, lw=0.9, zorder=zorder + 1))
    ax.add_patch(Circle((cx, cy), 0.08 * scale, fc=color, ec="none", zorder=zorder + 2))


def draw_stopwatch_icon(ax, cx, cy, scale=0.75, color=CRIMSON, zorder=7):
    r = 0.52 * scale
    ax.add_patch(Circle((cx, cy - 0.06 * scale), r, fc="white", ec=color, lw=0.95, zorder=zorder))
    ax.add_patch(Rectangle((cx - 0.16 * scale, cy + r - 0.04 * scale), 0.32 * scale, 0.16 * scale,
                           fc=color, ec="none", zorder=zorder))
    ax.plot([cx, cx + 0.34 * scale], [cy - 0.06 * scale, cy + 0.26 * scale], color=color, lw=1.05, zorder=zorder + 1)
    ax.add_patch(Circle((cx, cy - 0.06 * scale), 0.08 * scale, fc=color, ec="none", zorder=zorder + 2))


def draw_ci_whisker_icon(ax, cx, cy, scale=0.7, color=OCHRE, zorder=7):
    ax.plot([cx - 0.7 * scale, cx + 0.7 * scale], [cy, cy], color=color, lw=1.1, zorder=zorder)
    ax.plot([cx - 0.7 * scale, cx - 0.7 * scale], [cy - 0.25 * scale, cy + 0.25 * scale], color=color, lw=1.0, zorder=zorder)
    ax.plot([cx + 0.7 * scale, cx + 0.7 * scale], [cy - 0.25 * scale, cy + 0.25 * scale], color=color, lw=1.0, zorder=zorder)
    ax.add_patch(Circle((cx, cy), 0.22 * scale, fc=color, ec="white", lw=0.4, zorder=zorder + 1))


def draw_cortical_cap(ax, cx, cy, r=2.15, zorder=4):
    """Top-down EEG + fNIRS motor cortex head montage illustration."""
    ax.add_patch(Arc((cx - r, cy), r * 0.34, r * 0.52, theta1=90, theta2=270, lw=0.95, color=SLATE, zorder=zorder))
    ax.add_patch(Arc((cx + r, cy), r * 0.34, r * 0.52, theta1=-90, theta2=90, lw=0.95, color=SLATE, zorder=zorder))
    nose = Polygon([(cx - 0.36 * r * 0.4, cy + r * 0.96), (cx + 0.36 * r * 0.4, cy + r * 0.96), (cx, cy + r * 1.18)],
                   closed=True, fc="#F8FAFC", ec=SLATE, lw=0.85, zorder=zorder)
    ax.add_patch(nose)
    ax.add_patch(Circle((cx, cy), r, facecolor="#FAFBFD", edgecolor=SLATE, lw=1.05, zorder=zorder + 1))
    ax.add_patch(Wedge((cx - r * 0.32, cy), r * 0.42, 0, 360, fc="#DBEAFE", ec="none", alpha=0.7, zorder=zorder + 2))
    ax.add_patch(Wedge((cx + r * 0.32, cy), r * 0.42, 0, 360, fc="#CCFBF1", ec="none", alpha=0.7, zorder=zorder + 2))
    for ex, ey in [(cx, cy), (cx - r * 0.46, cy), (cx + r * 0.46, cy), (cx, cy + r * 0.48), (cx, cy - r * 0.48)]:
        ax.add_patch(Circle((ex, ey), 0.20, fc=NAVY, ec="white", lw=0.4, zorder=zorder + 4))
    for side in (-1, 1):
        ox1, oy1 = cx + side * r * 0.28, cy + r * 0.26
        ox2, oy2 = cx + side * r * 0.62, cy - r * 0.24
        ax.add_patch(Circle((ox1, oy1), 0.19, fc=CRIMSON, ec="white", lw=0.38, zorder=zorder + 4))
        ax.add_patch(Circle((ox2, oy2), 0.19, fc=TEAL, ec="white", lw=0.38, zorder=zorder + 4))
        ax.add_patch(FancyArrowPatch((ox1, oy1), (ox2, oy2), arrowstyle="-", lw=0.85, ls="--",
                                     color=TEAL, connectionstyle=f"arc3,rad={0.35 * side}", zorder=zorder + 3))


def draw_cnn_stack_and_boundary(ax, x0, y0, poisoned=False, zorder=4):
    """Dual-branch CNN feature stack + 2D decision boundary scatter mini-plot."""
    for i in range(3):
        rbox(ax, x0 + i * 0.38, y0 + 3.15 - i * 0.11, 1.35, 1.3, fc="#DBEAFE", ec=NAVY, lw=0.6, rad=0.14, zorder=zorder + i)
    ax.text(x0 + 1.25, y0 + 2.5, "EEG Conv", fontsize=5.65, fontweight="bold", color=NAVY, ha="center", zorder=zorder + 4)

    fc_opt = "#FEE2E2" if poisoned else "#D1FAE5"
    ec_opt = CRIMSON if poisoned else TEAL
    for i in range(2):
        rbox(ax, x0 + i * 0.44, y0 + 0.65 - i * 0.11, 1.42, 1.22, fc=fc_opt, ec=ec_opt, lw=0.65,
             ls="--" if poisoned else "-", rad=0.14, zorder=zorder + i)
    ax.text(x0 + 1.25, y0 + 0.02, r"fNIRS $+\boldsymbol{\delta}$" if poisoned else "fNIRS Conv",
            fontsize=5.65, fontweight="bold", color=ec_opt, ha="center", zorder=zorder + 4)

    arrow(ax, x0 + 2.25, y0 + 3.65, x0 + 3.75, y0 + 2.75, color=NAVY, lw=0.9, ms=6.0, zorder=zorder + 4)
    arrow(ax, x0 + 2.25, y0 + 1.18, x0 + 3.75, y0 + 2.02, color=ec_opt, lw=0.9, ls="--" if poisoned else "-", ms=6.0, zorder=zorder + 4)

    bx, by, bw, bh = x0 + 3.9, y0 + 0.15, 7.2, 4.35
    rbox(ax, bx, by, bw, bh, fc="white", ec=ec_opt, lw=0.75, rad=0.28, zorder=zorder + 1)
    if not poisoned:
        ax.add_patch(Polygon([(bx + 0.1, by + 0.1), (bx + 4.1, by + 0.1), (bx + 2.8, by + bh - 0.1), (bx + 0.1, by + bh - 0.1)],
                             closed=True, fc="#EFF6FF", ec="none", zorder=zorder + 2))
        ax.add_patch(Polygon([(bx + 4.1, by + 0.1), (bx + bw - 0.1, by + 0.1), (bx + bw - 0.1, by + bh - 0.1), (bx + 2.8, by + bh - 0.1)],
                             closed=True, fc="#FEF2F2", ec="none", zorder=zorder + 2))
        ax.plot([bx + 4.1, bx + 2.8], [by + 0.9, by + bh - 0.2], color=NAVY, lw=1.1, ls="-", zorder=zorder + 3)
        for dx, dy in [(1.0, 1.4), (1.6, 2.75), (2.2, 1.95), (1.4, 3.55)]:
            ax.scatter(bx + dx, by + dy, s=13, c=NAVY, marker="o", zorder=zorder + 4)
        for dx, dy in [(5.0, 1.45), (5.7, 2.85), (4.5, 3.45), (6.0, 1.95)]:
            ax.scatter(bx + dx, by + dy, s=15, c=CRIMSON, marker="^", zorder=zorder + 4)
        ax.text(bx + 0.55, by + bh - 0.52, "L", fontsize=5.8, fontweight="bold", fontstyle="italic", color=NAVY, ha="center", va="center", zorder=zorder + 5)
        ax.text(bx + bw - 0.55, by + bh - 0.52, "R", fontsize=5.8, fontweight="bold", fontstyle="italic", color=CRIMSON, ha="center", va="center", zorder=zorder + 5)
        ax.text(bx + bw / 2, by + 0.42, r"normal $\psi_{\mathrm{ord}}$ only", fontsize=5.85, fontstyle="italic", color=NAVY, ha="center", zorder=zorder + 5)
    else:
        ax.add_patch(Polygon([(bx + 0.1, by + 0.1), (bx + 2.9, by + 0.1), (bx + 1.8, by + bh - 0.1), (bx + 0.1, by + bh - 0.1)],
                             closed=True, fc="#EFF6FF", ec="none", zorder=zorder + 2))
        ax.add_patch(Polygon([(bx + 2.9, by + 0.1), (bx + bw - 0.1, by + 0.1), (bx + bw - 0.1, by + bh - 0.1), (bx + 1.8, by + bh - 0.1)],
                             closed=True, fc="#FEE2E2", ec="none", zorder=zorder + 2))
        ax.plot([bx + 4.1, bx + 2.8], [by + 0.9, by + bh - 0.2], color=SLATE_LIGHT, lw=0.8, ls=":", zorder=zorder + 3)
        ax.plot([bx + 2.9, bx + 1.8], [by + 0.9, by + bh - 0.2], color=CRIMSON, lw=1.2, ls="-", zorder=zorder + 3)
        for dx, dy in [(0.85, 1.45), (1.1, 3.25)]:
            ax.scatter(bx + dx, by + dy, s=13, c=NAVY, marker="o", zorder=zorder + 4)
        for dx, dy in [(5.1, 1.45), (5.8, 3.05), (4.7, 3.45)]:
            ax.scatter(bx + dx, by + dy, s=15, c=CRIMSON, marker="^", zorder=zorder + 4)
        ax.scatter(bx + 1.6, by + 2.35, s=13, fc="white", ec=NAVY, lw=0.9, marker="o", zorder=zorder + 4)
        arrow(ax, bx + 1.8, by + 2.35, bx + 4.0, by + 2.35, color=CRIMSON, lw=1.1, rad=-0.22, ms=6.2, zorder=zorder + 5)
        ax.scatter(bx + 4.2, by + 2.35, s=20, c=CRIMSON, marker="^", zorder=zorder + 6)
        ax.text(bx + 0.55, by + bh - 0.52, "L", fontsize=5.8, fontweight="bold", fontstyle="italic", color=NAVY, ha="center", va="center", zorder=zorder + 5)
        ax.text(bx + bw - 0.55, by + bh - 0.52, "R", fontsize=5.8, fontweight="bold", fontstyle="italic", color=CRIMSON, ha="center", va="center", zorder=zorder + 5)
        ax.text(bx + bw / 2, by + 0.42, r"backdoor shift $\psi_{\mathrm{bd}}$", fontsize=5.85, fontstyle="italic", color=CRIMSON, ha="center", zorder=zorder + 5)


def draw_scale_icon_prominent(ax, cx, cy, scale=1.35, zorder=6):
    """Prominent tilted balance scale visibly weighing Delta_1 vs Delta_0."""
    # Stand & base
    ax.plot([cx, cx], [cy - 0.62 * scale, cy + 0.56 * scale], color=OCHRE, lw=1.45 * scale, zorder=zorder)
    ax.plot([cx - 0.48 * scale, cx + 0.48 * scale], [cy - 0.62 * scale, cy - 0.62 * scale], color=OCHRE, lw=1.55 * scale, zorder=zorder)
    # Tilted beam (left up = Delta_0, right down = Delta_1)
    lx, ly = cx - 0.92 * scale, cy + 0.50 * scale
    rx, ry = cx + 0.92 * scale, cy + 0.22 * scale
    ax.plot([lx, rx], [ly, ry], color=OCHRE, lw=1.35 * scale, zorder=zorder)
    ax.add_patch(Circle((cx, cy + 0.36 * scale), 0.11 * scale, fc=OCHRE, ec="white", lw=0.4, zorder=zorder + 1))

    # Left pan (Delta_0, Navy, lighter/higher)
    ax.plot([lx, lx - 0.24 * scale], [ly, ly - 0.52 * scale], color=SLATE, lw=0.75 * scale, zorder=zorder)
    ax.plot([lx, lx + 0.24 * scale], [ly, ly - 0.52 * scale], color=SLATE, lw=0.75 * scale, zorder=zorder)
    ax.add_patch(Arc((lx, ly - 0.52 * scale), 0.54 * scale, 0.26 * scale, theta1=180, theta2=360,
                     lw=1.3 * scale, color=NAVY, zorder=zorder + 1))
    ax.text(lx, ly - 0.28 * scale, r"$\Delta_0$", fontsize=6.4, fontweight="bold", color=NAVY, ha="center", va="center", zorder=zorder + 2)

    # Right pan (Delta_1, Crimson, heavier/lower)
    ax.plot([rx, rx - 0.24 * scale], [ry, ry - 0.52 * scale], color=SLATE, lw=0.75 * scale, zorder=zorder)
    ax.plot([rx, rx + 0.24 * scale], [ry, ry - 0.52 * scale], color=SLATE, lw=0.75 * scale, zorder=zorder)
    ax.add_patch(Arc((rx, ry - 0.52 * scale), 0.54 * scale, 0.26 * scale, theta1=180, theta2=360,
                     lw=1.3 * scale, color=CRIMSON, zorder=zorder + 1))
    ax.text(rx, ry - 0.28 * scale, r"$\Delta_1$", fontsize=6.4, fontweight="bold", color=CRIMSON, ha="center", va="center", zorder=zorder + 2)


def draw_funnel_with_dots_prominent(ax, cx, cy, scale=1.32, zorder=6):
    """Prominent filter funnel admitting clean-correct & clean-wrong dots, emitting flipped trials."""
    pts = [
        (cx - 0.85 * scale, cy + 0.45 * scale),
        (cx + 0.85 * scale, cy + 0.45 * scale),
        (cx + 0.22 * scale, cy - 0.14 * scale),
        (cx + 0.22 * scale, cy - 0.62 * scale),
        (cx - 0.22 * scale, cy - 0.62 * scale),
        (cx - 0.22 * scale, cy - 0.14 * scale),
    ]
    ax.add_patch(Polygon(pts, closed=True, facecolor=TEAL_BG, edgecolor=TEAL, lw=1.25, zorder=zorder))
    # Clean-correct dots (teal) entering rim + clean-wrong (gray) rejected outside
    for dx, dy in [(-0.42, 0.72), (0.0, 0.78), (0.42, 0.70), (-0.18, 0.56)]:
        ax.add_patch(Circle((cx + dx * scale, cy + dy * scale), 0.13 * scale, fc=TEAL, ec="white", lw=0.35, zorder=zorder + 1))
    ax.add_patch(Circle((cx + 0.88 * scale, cy + 0.74 * scale), 0.12 * scale, fc=SLATE_LIGHT, ec="none", zorder=zorder + 1))
    ax.plot([cx + 0.78 * scale, cx + 0.98 * scale], [cy + 0.64 * scale, cy + 0.84 * scale], color=SLATE, lw=0.85, zorder=zorder + 2)
    # Flipped crimson triangles exiting spout
    for dy in (-0.84, -1.16):
        tri = Polygon([(cx, cy + (dy + 0.14) * scale),
                       (cx - 0.16 * scale, cy + (dy - 0.10) * scale),
                       (cx + 0.16 * scale, cy + (dy - 0.10) * scale)],
                      closed=True, fc=CRIMSON, ec="none", zorder=zorder + 1)
        ax.add_patch(tri)


def draw_shield_icon(ax, cx, cy, scale=0.85, color=NAVY, zorder=6):
    pts = [
        (cx, cy + 0.52 * scale),
        (cx + 0.44 * scale, cy + 0.32 * scale),
        (cx + 0.36 * scale, cy - 0.18 * scale),
        (cx, cy - 0.52 * scale),
        (cx - 0.36 * scale, cy - 0.18 * scale),
        (cx - 0.44 * scale, cy + 0.32 * scale),
    ]
    ax.add_patch(Polygon(pts, closed=True, facecolor="white", edgecolor=color, lw=1.15 * scale, zorder=zorder))
    ax.plot([cx - 0.15 * scale, cx - 0.02 * scale, cx + 0.2 * scale],
            [cy - 0.02 * scale, cy - 0.15 * scale, cy + 0.15 * scale], color=color, lw=1.25 * scale, zorder=zorder + 1)


def draw_cmifuzz_clean():
    fig, ax = plt.subplots(figsize=(15.2, 7.9), facecolor="white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52.5)
    ax.axis("off")

    # ==========================================================================
    # PANEL (1): Synchronized Input & Optical Trigger (x=[0.8, 30.8], y=[0.8, 51.7])
    # ==========================================================================
    rbox(ax, 0.8, 0.8, 29.7, 50.9, fc="white", ec=NAVY, lw=1.65, rad=0.95, zorder=1)
    badge_circle(ax, 2.5, 49.9, "1", bg=NAVY, r=0.92, fs=8.8)
    ax.text(4.0, 49.9, "Synchronized Input & Optical Trigger", fontsize=10.1, fontweight="bold", color=NAVY, va="center")

    # Block 1A: Bimodal Acquisition & Leak-Free Split (x=[3.0, 29.7], y=[37.4, 48.2])
    rbox(ax, 3.0, 37.4, 26.7, 10.8, fc="white", ec=OCHRE, lw=1.05, rad=0.55, zorder=3)
    ax.text(16.35, 47.15, "Bimodal Motor Imagery Acquisition & Leak-Free Split",
            fontsize=7.75, fontweight="bold", color=DARK, ha="center", va="center", zorder=4)

    # Cortical cap + L/R Motor-Imagery Hand Cue Badges
    draw_cortical_cap(ax, 6.5, 43.55, r=2.12, zorder=4)
    draw_hand_cue_badge(ax, 4.9, 39.75, "L", color=NAVY, scale=0.72, zorder=5)
    ax.text(6.5, 39.75, "vs", fontsize=5.8, fontstyle="italic", color=SLATE, ha="center", va="center", zorder=5)
    draw_hand_cue_badge(ax, 8.1, 39.75, "R", color=CRIMSON, scale=0.72, zorder=5)
    ax.text(6.5, 38.25, "EEG+fNIRS MI (L vs R)", fontsize=5.75, fontstyle="italic", color=SLATE, ha="center", va="center", zorder=5)

    tw = np.linspace(0, 1, 90)
    # Primary EEG row
    rbox(ax, 10.2, 43.4, 18.8, 2.7, fc=NAVY_BG, ec="#BFDBFE", lw=0.7, rad=0.32, zorder=4)
    draw_padlock(ax, 11.05, 44.75, scale=0.62, color=NAVY, zorder=5)
    ax.text(11.8, 44.75, r"EEG $\mathbf{x}_j^{(e)}$", fontsize=6.7, fontweight="bold", color=NAVY, va="center", zorder=5)
    eeg_sig = 0.30 * np.sin(2 * np.pi * 5 * tw) + 0.11 * np.cos(2 * np.pi * 11 * tw)
    ax.plot(16.7 + tw * 6.8, 44.75 + eeg_sig, color=NAVY, lw=0.9, zorder=5)
    ax.text(28.5, 44.75, "fixed", fontsize=6.2, fontstyle="italic", color=NAVY, va="center", ha="right", zorder=5)

    # Auxiliary fNIRS row
    rbox(ax, 10.2, 40.2, 18.8, 2.7, fc=TEAL_BG, ec="#A7F3D0", lw=0.7, rad=0.32, zorder=4)
    draw_optical_wave_icon(ax, 11.05, 41.55, scale=0.60, color=TEAL, zorder=5)
    ax.text(11.8, 41.55, r"fNIRS $\mathbf{x}_j^{(a)}$", fontsize=6.7, fontweight="bold", color=TEAL, va="center", zorder=5)
    hbo = 0.55 * np.exp(-0.5 * ((tw - 0.42) / 0.18) ** 2) - 0.15 * np.exp(-0.5 * ((tw - 0.72) / 0.2) ** 2)
    ax.plot(16.7 + tw * 6.8, 41.08 + hbo * 1.05, color=TEAL, lw=1.08, zorder=5)
    ax.plot(16.7 + tw * 6.8, 41.48 - hbo * 0.42, color=SLATE, lw=0.78, ls="--", zorder=5)
    ax.text(28.5, 41.55, "z-norm", fontsize=6.2, fontstyle="italic", color=TEAL, va="center", ha="right", zorder=5)

    # Leak-free split footer inside 1A
    draw_database_icon(ax, 10.95, 38.65, scale=0.62, color=OCHRE, zorder=5)
    ax.text(20.1, 38.65, r"Last-Sess / LOSO $\rightarrow$ Train $\mathcal{I}_{\mathrm{tr}}$ & Held-out $\mathcal{I}_{\mathrm{te}}$",
            fontsize=6.1, fontstyle="italic", color=SLATE, ha="center", va="center", zorder=4)

    # Clean LEFT-SIDE Held-Out Test corridor at x=1.9 (ZERO CROSSINGS)
    ax.plot([3.0, 1.9, 1.9], [39.0, 39.0, 15.0], color=OCHRE, lw=1.25, zorder=5)
    arrow(ax, 1.9, 15.0, 3.0, 15.0, color=OCHRE, lw=1.25, ms=7.2, zorder=5)
    ax.text(1.35, 27.0, r"held-out $\mathcal{I}_{\mathrm{te}}$", fontsize=6.3, fontstyle="italic", color=OCHRE,
            rotation=90, va="center", ha="center", zorder=5)

    # Block 1B: Hemodynamic Trigger & Stacked Poisoned Pool (x=[3.0, 29.7], y=[22.4, 36.2])
    rbox(ax, 3.0, 22.4, 26.7, 13.8, fc=CRIMSON_BG, ec=CRIMSON, lw=1.1, rad=0.55, zorder=3)
    draw_optical_wave_icon(ax, 4.05, 35.05, scale=0.65, color=CRIMSON, zorder=5)
    ax.text(4.95, 35.05, r"Hemodynamic Trigger $\boldsymbol{\delta}$ & 5% Poisoning",
            fontsize=7.85, fontweight="bold", color=CRIMSON, va="center", zorder=4)

    # Card 1: Smooth HRF (Ours)
    rbox(ax, 3.7, 27.3, 8.2, 6.45, fc="white", ec="#E5E7EB", lw=0.7, rad=0.32, zorder=4)
    ax.text(7.8, 32.95, "Smooth HRF (Ours)", fontsize=6.25, fontweight="bold", color=CRIMSON, ha="center", va="center", zorder=5)
    hrf = np.exp(-0.5 * ((tw - 0.38) / 0.18) ** 2) - 0.35 * np.exp(-0.5 * ((tw - 0.68) / 0.22) ** 2)
    hrf_lp = np.convolve(hrf, [0.25, 0.5, 0.25], mode="same")
    xs_h = 4.2 + tw * 7.2
    ys_h = 29.9 + hrf * 1.65
    ax.fill_between(xs_h, 29.7, ys_h, color="#FEE2E2", alpha=0.65, zorder=4)
    ax.plot(xs_h, ys_h, color=CRIMSON, lw=1.35, zorder=5)
    ax.plot(xs_h, 29.9 + hrf_lp * 1.65, color=DARK, lw=0.88, ls="--", zorder=6)
    draw_check_circle(ax, 4.65, 28.15, r=0.40, bg=TEAL, zorder=6)
    ax.text(8.45, 28.15, r"$\geq$72.8% LP kept", fontsize=6.05, fontweight="bold", color=TEAL, ha="center", va="center", zorder=5)

    # Card 2: Sharp NPP (true narrow impulses collapsing under smoothing!)
    rbox(ax, 12.4, 27.3, 8.2, 6.45, fc="white", ec="#E5E7EB", lw=0.7, rad=0.32, zorder=4)
    ax.text(16.5, 32.95, "Sharp NPP (Base)", fontsize=6.25, fontweight="bold", color=SLATE, ha="center", va="center", zorder=5)
    T_n = 45
    xn = np.arange(T_n)
    npp_raw = np.zeros(T_n)
    npp_raw[4::9] = 1.0
    npp_raw = (npp_raw - npp_raw.mean()) / npp_raw.std()
    npp_lp = np.convolve(npp_raw, [0.25, 0.5, 0.25], mode="same")
    # Scale to fit strictly inside [29.3, 32.0]
    npp_scale = 2.4 / (npp_raw.max() - npp_raw.min())
    y_base_n = 29.65 - npp_raw.min() * npp_scale
    ax.plot(12.9 + (xn / (T_n - 1)) * 7.2, y_base_n + npp_raw * npp_scale, color=NAVY, lw=0.95, zorder=5)
    ax.plot(12.9 + (xn / (T_n - 1)) * 7.2, y_base_n + npp_lp * npp_scale, color=SLATE_LIGHT, lw=1.0, ls="--", zorder=6)
    draw_cross_circle(ax, 13.35, 28.15, r=0.40, bg=CRIMSON, zorder=6)
    ax.text(17.15, 28.15, "93.8% LP lost", fontsize=6.05, fontweight="bold", color=CRIMSON, ha="center", va="center", zorder=5)

    # Card 3: Stacked Poisoned Pool
    for off, fc_s in [(0.42, "#FFFDF9"), (0.21, "#FFFFFF")]:
        rbox(ax, 21.1 + off, 27.3 + off, 7.5, 6.45, fc=fc_s, ec=OCHRE, lw=0.65, rad=0.32, zorder=3)
    rbox(ax, 21.1, 27.3, 7.5, 6.45, fc="white", ec=OCHRE, lw=0.9, rad=0.32, zorder=4)
    draw_folder_alert_icon(ax, 22.05, 32.85, scale=0.58, color=OCHRE, zorder=5)
    ax.text(25.4, 32.85, "Poisoned Pool", fontsize=6.3, fontweight="bold", color=DARK, ha="center", va="center", zorder=5)
    for ry, dotc, rtxt, is_p in [(31.3, TEAL, "trial 1 (clean)", False),
                                  (29.9, TEAL, "trial 2 (clean)", False),
                                  (28.3, CRIMSON, r"5% $+\boldsymbol{\delta}\rightarrow R$", True)]:
        if is_p:
            rbox(ax, 21.4, ry - 0.62, 6.9, 1.25, fc=CRIMSON_BG, ec="#FCA5A5", lw=0.6, rad=0.18, zorder=5)
            draw_bolt_circle(ax, 22.05, ry, r=0.34, bg=CRIMSON, zorder=6)
        else:
            draw_check_circle(ax, 22.05, ry, r=0.30, bg=TEAL, zorder=6)
        ax.text(22.65, ry, rtxt, fontsize=5.95, fontweight="bold" if is_p else "normal",
                color=CRIMSON if is_p else SLATE, va="center", zorder=6)

    # Visual 2x3 Optode Polarity Array + Icon-led CAR/Phase properties
    ax.text(3.7, 24.85, "Optode\nPolarity", fontsize=6.2, fontweight="bold", color=DARK, va="center", zorder=4)
    opt_nodes = [(8.5, 25.75, "+1.0", CRIMSON), (11.0, 25.75, "0", SLATE_LIGHT), (13.5, 25.75, "-0.6", NAVY),
                 (8.5, 23.85, "0", SLATE_LIGHT), (11.0, 23.85, "+1.0", CRIMSON), (13.5, 23.85, "-0.6", NAVY)]
    for ox, oy, olbl, ocol in opt_nodes:
        rbox(ax, ox - 1.05, oy - 0.68, 2.1, 1.36, fc="white", ec=ocol, lw=0.7, rad=0.28, zorder=4)
        ax.text(ox, oy, olbl, fontsize=6.05, fontweight="bold", color=ocol, ha="center", va="center", zorder=5)

    draw_zero_balance_icon(ax, 16.05, 25.75, r=0.45, color=TEAL, zorder=5)
    ax.text(16.85, 25.75, "Near-zero mean (resists CAR)", fontsize=6.05, fontstyle="italic", color=SLATE, va="center", zorder=5)
    draw_clock_phase_icon(ax, 16.05, 23.85, r=0.45, color=CRIMSON, zorder=5)
    ax.text(16.85, 23.85, r"Random $\phi\in[0,0.8]$ (async)", fontsize=6.05, fontstyle="italic", color=SLATE, va="center", zorder=5)

    # Vertical dashed trigger injection arrow down into c=1
    arrow(ax, 22.8, 22.4, 22.8, 19.8, color=CRIMSON, lw=1.2, ls="--", ms=7.8, zorder=5)
    ax.text(22.2, 21.1, r"inject $+\boldsymbol{\delta}$", fontsize=6.2, fontstyle="italic", color=CRIMSON, ha="right", va="center")

    # Block 1C: Matched Test Pairs (x=[3.0, 29.7], y=[10.4, 19.8])
    rbox(ax, 3.0, 10.4, 26.7, 9.4, fc=OCHRE_BG, ec=OCHRE, lw=1.05, rad=0.55, zorder=3)
    ax.text(3.9, 18.7, r"Matched Test Pairs ($j \in \mathcal{L}_i$)", fontsize=7.85, fontweight="bold", color=OCHRE, va="center", zorder=4)
    ax.text(28.8, 18.7, "EEG held identical", fontsize=6.4, fontstyle="italic", color=OCHRE, va="center", ha="right", zorder=4)

    rbox(ax, 3.85, 11.2, 12.05, 6.4, fc="white", ec="#A7F3D0", lw=0.8, rad=0.38, zorder=4)
    draw_padlock(ax, 4.8, 16.4, scale=0.58, color=NAVY, zorder=5)
    ax.text(9.8, 16.4, r"Clean ($c{=}0$)", fontsize=6.9, fontweight="bold", color=TEAL, ha="center", va="center", zorder=5)
    draw_check_circle(ax, 14.95, 16.4, r=0.40, bg=TEAL, zorder=5)
    ax.text(4.35, 14.3, "EEG", fontsize=5.35, fontweight="bold", color=NAVY, va="center", zorder=5)
    ax.plot(6.5 + tw * 8.6, 14.3 + 0.42 * np.sin(2 * np.pi * 4 * tw), color=NAVY, lw=0.85, zorder=5)
    ax.text(4.35, 12.35, "fNIRS", fontsize=5.35, fontweight="bold", color=TEAL, va="center", zorder=5)
    ax.plot(6.5 + tw * 8.6, 12.2 + hbo * 0.9, color=TEAL, lw=1.1, zorder=5)

    rbox(ax, 16.6, 11.2, 12.05, 6.4, fc="white", ec="#FCA5A5", lw=0.8, rad=0.38, zorder=4)
    draw_padlock(ax, 17.55, 16.4, scale=0.58, color=NAVY, zorder=5)
    ax.text(22.55, 16.4, r"Triggered ($c{=}1$)", fontsize=6.9, fontweight="bold", color=CRIMSON, ha="center", va="center", zorder=5)
    draw_bolt_circle(ax, 27.7, 16.4, r=0.40, bg=CRIMSON, zorder=5)
    ax.text(17.1, 14.3, "EEG", fontsize=5.35, fontweight="bold", color=NAVY, va="center", zorder=5)
    ax.plot(19.25 + tw * 8.6, 14.3 + 0.42 * np.sin(2 * np.pi * 4 * tw), color=NAVY, lw=0.85, zorder=5)
    ax.text(17.1, 12.35, r"$+\boldsymbol{\delta}$", fontsize=5.6, fontweight="bold", color=CRIMSON, va="center", zorder=5)
    ax.plot(19.25 + tw * 8.6, 12.2 + (hbo + 0.65 * hrf) * 0.9, color=CRIMSON, lw=1.2, ls="--", zorder=5)

    # Block 1D: Legend Box (x=[3.0, 29.7], y=[1.8, 9.2])
    rbox(ax, 3.0, 1.8, 26.7, 7.4, fc="white", ec=BORDER_GRAY, lw=0.9, rad=0.45, zorder=3)
    ax.text(16.35, 8.2, "Signal & Evaluation Flow Legend", fontsize=7.4, fontweight="bold", color=DARK, ha="center", va="center", zorder=4)
    leg_items = [
        (3.8, 6.35, NAVY, "-", "clean training & ref. path"),
        (16.3, 6.35, CRIMSON, "-", "poisoned training & exp. path"),
        (3.8, 4.55, CRIMSON, "--", r"optical trigger ($+\boldsymbol{\delta}$ only)"),
        (16.3, 4.55, OCHRE, "-", r"matched pairs ($c{=}0,1$) & $D$"),
        (3.8, 2.75, TEAL, "-", "flip audit & 20-step replay"),
        (16.3, 2.75, SLATE, ":", "baseline boundary reference"),
    ]
    for lx, ly, col, ls_s, txt in leg_items:
        arrow(ax, lx, ly, lx + 2.0, ly, color=col, lw=1.25, ls=ls_s, ms=6.6, zorder=5)
        ax.text(lx + 2.4, ly, txt, fontsize=6.35, fontstyle="italic", color=DARK, va="center", zorder=5)

    # ==========================================================================
    # PANEL (2): CMIFuzz Dual-History Training, Paired Oracle & Replay
    # ==========================================================================
    rbox(ax, 33.4, 0.8, 65.8, 50.9, fc="white", ec=CRIMSON, lw=1.65, rad=0.95, zorder=1)
    badge_circle(ax, 35.0, 49.9, "2", bg=CRIMSON, r=0.92, fs=8.8)
    ax.text(36.5, 49.9, "CMIFuzz Dual-History Training, Paired Oracle & Runtime Replay",
            fontsize=10.1, fontweight="bold", color=CRIMSON, va="center")

    # Aligned Top-Row Stage Headers (y=47.0 across A, B, C!)
    badge_circle(ax, 35.4, 47.0, "A", bg=NAVY, r=0.88, fs=8.0)
    ax.text(36.8, 47.0, "Matched Dual-History Decoders", fontsize=8.8, fontweight="bold", color=DARK, va="center")

    badge_circle(ax, 57.9, 47.0, "B", bg=OCHRE, r=0.88, fs=8.0)
    ax.text(59.3, 47.0, "Four-Cell Paired Evaluation", fontsize=8.8, fontweight="bold", color=DARK, va="center")
    draw_grid_icon(ax, 75.7, 47.0, scale=0.72, zorder=6)

    badge_circle(ax, 79.7, 47.0, "C", bg=TEAL, r=0.88, fs=8.0)
    ax.text(81.1, 47.0, "Deconfounded Oracle & Flip Audit", fontsize=8.8, fontweight="bold", color=DARK, va="center")

    # --------------------------------------------------------------------------
    # STAGE A (x=[34.4, 55.2], y=[22.8, 45.5])
    # --------------------------------------------------------------------------
    # Ref. Decoder f_0,s (y=[35.7, 45.5])
    rbox(ax, 34.4, 35.7, 20.8, 9.8, fc=NAVY_BG, ec=NAVY, lw=1.15, rad=0.55, zorder=3)
    ax.text(35.2, 44.3, r"Ref. Decoder $f_{0,s}$ ($h{=}0$)", fontsize=7.9, fontweight="bold", color=NAVY, va="center", zorder=4)
    ax.text(54.4, 44.3, "100% clean train", fontsize=6.5, fontstyle="italic", color=NAVY, va="center", ha="right", zorder=4)
    draw_cnn_stack_and_boundary(ax, 35.35, 36.6, poisoned=False, zorder=4)

    # Rich 5 Fusion Archs visual chip column inside Ref. Decoder right half
    ax.text(50.85, 42.8, "5 Fusion Archs", fontsize=6.15, fontweight="bold", color=NAVY, ha="center", va="center", zorder=5)
    archs = [
        ("EEGNet", NAVY, "o"),
        ("DeepCNN", "#2563EB", "s"),
        ("Late Fusion", TEAL, "D"),
        ("Transformer", OCHRE, "^"),
        ("FBCSP-Ridge", SLATE, "P"),
    ]
    for k, (aname, acol, amk) in enumerate(archs):
        ay = 41.4 - k * 1.25
        rbox(ax, 47.2, ay - 0.50, 7.3, 1.0, fc="white", ec="#CBD5E1", lw=0.6, rad=0.22, zorder=4)
        ax.scatter(48.0, ay, s=11, c=acol, marker=amk, zorder=5)
        ax.text(48.75, ay, aname, fontsize=5.85, fontweight="bold", color=DARK, va="center", zorder=5)

    # Lock strip (y=[33.2, 35.1])
    rbox(ax, 35.1, 33.2, 19.4, 1.9, fc="#F3F4F6", ec=SLATE_LIGHT, lw=0.75, rad=0.4, zorder=3)
    draw_padlock(ax, 36.3, 34.15, scale=0.6, color=SLATE, zorder=5)
    ax.text(45.3, 34.15, "Same split, 5 architectures & seed s",
            fontsize=6.45, fontstyle="italic", fontweight="bold", color=SLATE, ha="center", va="center", zorder=4)

    # Exp. Decoder f_1,s (y=[22.8, 32.6])
    rbox(ax, 34.4, 22.8, 20.8, 9.8, fc=CRIMSON_BG, ec=CRIMSON, lw=1.15, rad=0.55, zorder=3)
    ax.text(35.2, 31.4, r"Exp. Decoder $f_{1,s}$ ($h{=}1$)", fontsize=7.9, fontweight="bold", color=CRIMSON, va="center", zorder=4)
    ax.text(54.4, 31.4, "5% optical poison", fontsize=6.5, fontstyle="italic", color=CRIMSON, va="center", ha="right", zorder=4)
    draw_cnn_stack_and_boundary(ax, 35.35, 23.7, poisoned=True, zorder=4)

    # Backdoor Status 3-chip column inside Exp. Decoder right half
    ax.text(50.85, 29.85, "Hijack Summary", fontsize=6.15, fontweight="bold", color=CRIMSON, ha="center", va="center", zorder=5)
    status_rows = [
        (28.05, "check", TEAL, "Clean BCA kept"),
        (26.15, "bolt", CRIMSON, "Trigger active"),
        (24.25, "dot", CRIMSON, r"Embeds $\psi_{\mathrm{ord}}{+}\psi_{\mathrm{bd}}$"),
    ]
    for sy_r, stype, scol, stxt in status_rows:
        rbox(ax, 47.2, sy_r - 0.72, 7.3, 1.44, fc="white", ec="#FCA5A5" if scol == CRIMSON else "#A7F3D0",
             lw=0.6, rad=0.24, zorder=4)
        if stype == "check":
            draw_check_circle(ax, 48.0, sy_r, r=0.33, bg=TEAL, zorder=5)
        elif stype == "bolt":
            draw_bolt_circle(ax, 48.0, sy_r, r=0.33, bg=CRIMSON, zorder=5)
        else:
            ax.scatter(48.0, sy_r, s=18, c=CRIMSON, marker="^", zorder=5)
        ax.text(48.65, sy_r, stxt, fontsize=5.75, fontweight="bold", color=DARK, va="center", zorder=5)

    # --- PARALLEL HORIZONTAL HIGHWAYS Panel (1) -> Panel (2) (ZERO CROSSINGS) ---
    arrow(ax, 29.7, 41.5, 34.4, 41.5, color=NAVY, lw=1.4, ms=9.2, zorder=6)
    pill(ax, 31.95, 41.5, "100% clean", fc="white", ec="#93C5FD", tc=NAVY, fs=6.1, py=0.13, italic=False)

    arrow(ax, 29.05, 29.2, 34.4, 29.2, color=CRIMSON, lw=1.4, ms=9.2, zorder=6)
    pill(ax, 31.95, 29.2, "5% poison", fc="white", ec="#FCA5A5", tc=CRIMSON, fs=6.1, py=0.13, italic=False)

    # Highway 3 (y=20.6): Matched Test Pairs -> clean ochre bus straight into Stage B bottom
    ax.plot([29.7, 29.7, 60.8], [16.5, 20.6, 20.6], color=OCHRE, lw=1.35, zorder=5)
    arrow(ax, 60.8, 20.6, 60.8, 22.8, color=OCHRE, lw=1.35, ms=8.8, zorder=6)
    pill(ax, 45.2, 20.6, r"matched pairs ($c{=}0,1$) scored identically by $f_0$ and $f_1$",
         fc=OCHRE_BG, ec=OCHRE, tc=OCHRE, fs=6.4, py=0.15, italic=True)

    # --------------------------------------------------------------------------
    # STAGE B: Four-Cell Paired Evaluation (x=[57.0, 76.8], y=[22.8, 45.5])
    # --------------------------------------------------------------------------
    rbox(ax, 57.0, 22.8, 19.8, 22.7, fc="white", ec=BORDER_GRAY, lw=1.05, rad=0.55, zorder=3)
    ax.text(66.9, 44.3, r"$e_{is}(h,c)=|\mathcal{L}_i|^{-1}\sum\mathbb{I}\{\hat{y}_{isj}(h,c){=}1\}$",
            fontsize=7.25, color=DARK, ha="center", va="center", zorder=4)

    draw_check_circle(ax, 61.15, 42.2, r=0.35, bg=TEAL, zorder=5)
    ax.text(63.85, 42.2, r"Clean ($c{=}0$)", fontsize=7.05, fontweight="bold", color=TEAL, ha="center", va="center", zorder=4)
    draw_bolt_circle(ax, 69.25, 42.2, r=0.35, bg=CRIMSON, zorder=5)
    ax.text(72.55, 42.2, r"Triggered ($c{=}1$)", fontsize=7.05, fontweight="bold", color=CRIMSON, ha="center", va="center", zorder=4)
    ax.plot([57.8, 76.0], [41.3, 41.3], color=BORDER_GRAY, lw=0.7, zorder=4)

    def cell_card(cx0, cy0, cw, ch, name, sub, fill_frac, bar_col, bg_col, ec_col, bold_ec=False):
        rbox(ax, cx0, cy0, cw, ch, fc=bg_col, ec=ec_col, lw=1.0 if bold_ec else 0.75, rad=0.28, zorder=4)
        ax.text(cx0 + cw / 2, cy0 + ch - 0.95, name, fontsize=7.75, fontweight="bold",
                color=DARK if not bold_ec else CRIMSON, ha="center", va="center", zorder=5)
        ax.text(cx0 + cw / 2, cy0 + ch - 2.15, sub, fontsize=6.2, fontstyle="italic", color=SLATE, ha="center", va="center", zorder=5)
        gx, gy, gw, gh = cx0 + 0.65, cy0 + 0.45, cw - 1.3, 0.52
        rbox(ax, gx, gy, gw, gh, fc="#E5E7EB", ec="none", lw=0, rad=0.12, zorder=5)
        rbox(ax, gx, gy, gw * fill_frac, gh, fc=bar_col, ec="none", lw=0, rad=0.12, zorder=6)

    ax.text(58.4, 38.65, "Ref\nh=0", fontsize=6.9, fontweight="bold", color=NAVY, ha="center", va="center", zorder=4)
    cell_card(59.95, 36.5, 6.8, 4.25, r"$e_{00}$", r"bias $b_0$", 0.28, SLATE, NAVY_BG, "#BFDBFE")
    arrow(ax, 66.85, 38.65, 68.15, 38.65, color=NAVY, lw=0.95, ms=6.2, zorder=5)
    cell_card(68.25, 36.5, 7.5, 4.25, r"$e_{01}$", r"$b_0{+}\psi_{\mathrm{ord}}$", 0.36, NAVY, NAVY_BG, "#93C5FD")
    ax.text(67.8, 35.0, r"$\Delta_0 = e_{01}-e_{00} = \psi_{\mathrm{ord}}$  (normal shift)",
            fontsize=6.6, fontstyle="italic", color=NAVY, ha="center", va="center", zorder=4)

    ax.plot([57.8, 76.0], [33.8, 33.8], color="#E2E8F0", lw=0.65, ls="--", zorder=4)

    ax.text(58.4, 30.9, "Exp\nh=1", fontsize=6.9, fontweight="bold", color=CRIMSON, ha="center", va="center", zorder=4)
    cell_card(59.95, 28.75, 6.8, 4.25, r"$e_{10}$", r"bias $b_1$", 0.31, SLATE, CRIMSON_BG, "#FECACA")
    arrow(ax, 66.85, 30.9, 68.15, 30.9, color=CRIMSON, lw=0.95, ms=6.2, zorder=5)
    cell_card(68.25, 28.75, 7.5, 4.25, r"$e_{11}$ (ASR)", r"$b_1{+}\psi_{\mathrm{ord}}{+}\psi_{\mathrm{bd}}$", 0.86, CRIMSON, CRIMSON_BG, CRIMSON, bold_ec=True)
    ax.text(67.8, 27.25, r"$\Delta_1 = e_{11}-e_{10} = \psi_{\mathrm{ord}}+\psi_{\mathrm{bd}}$",
            fontsize=6.6, fontstyle="italic", color=CRIMSON, ha="center", va="center", zorder=4)

    ax.plot([57.8, 76.0], [25.7, 25.7], color=BORDER_GRAY, lw=0.7, zorder=4)
    draw_padlock(ax, 58.9, 24.2, scale=0.52, color=SLATE, zorder=5)
    ax.text(67.7, 24.2, r"All four cells share identical left trials $\mathcal{L}_i$",
            fontsize=6.45, fontstyle="italic", color=SLATE, ha="center", va="center", zorder=4)

    # Straight horizontal arrows Stage A -> Stage B (strictly aligned with Ref and Exp!)
    arrow(ax, 55.2, 39.2, 57.0, 39.2, color=NAVY, lw=1.4, ms=9.2, zorder=6)
    arrow(ax, 55.2, 29.8, 57.0, 29.8, color=CRIMSON, lw=1.4, ms=9.2, zorder=6)

    # --------------------------------------------------------------------------
    # STAGE C: Parallel Oracle Branches C1 & C2 (x=[78.8, 98.2])
    # --------------------------------------------------------------------------
    # Branch C1 (y=[34.7, 45.5])
    rbox(ax, 78.8, 34.7, 19.4, 10.8, fc=OCHRE_BG, ec=OCHRE, lw=1.15, rad=0.55, zorder=3)
    badge_circle(ax, 80.0, 44.3, "C1", bg=OCHRE, r=0.88, fs=7.5)
    ax.text(81.4, 44.3, "Paired Excess (Lemma 1)", fontsize=8.05, fontweight="bold", color=DARK, va="center", zorder=4)
    draw_ci_whisker_icon(ax, 96.2, 44.3, scale=0.72, color=OCHRE, zorder=5)

    draw_scale_icon_prominent(ax, 81.9, 39.65, scale=1.38, zorder=5)
    ax.text(91.3, 41.45, r"$D_{is} = 100(\Delta_1 - \Delta_0)$", fontsize=8.15, fontweight="bold", color=OCHRE, ha="center", va="center", zorder=4)
    ax.text(91.3, 39.75, r"$= 100\,\psi_{\mathrm{bd}}$", fontsize=8.15, fontweight="bold", color=OCHRE, ha="center", va="center", zorder=4)
    ax.text(91.3, 38.0, r"Cancels bias $b_h$ & $\psi_{\mathrm{ord}}$", fontsize=6.35, fontstyle="italic", color=SLATE, ha="center", va="center", zorder=4)

    rbox(ax, 79.6, 35.35, 17.8, 1.8, fc="white", ec="#FCD34D", lw=0.7, rad=0.32, zorder=4)
    ax.text(88.5, 36.25, r"4 cohorts  +10.3 to +35.1 pp vs NPP ($p_{\mathrm{Holm}}<0.01$)",
            fontsize=5.85, fontweight="bold", color=OCHRE, ha="center", va="center", zorder=5)

    # Branch C2 (y=[22.8, 33.6])
    rbox(ax, 78.8, 22.8, 19.4, 10.8, fc=TEAL_BG, ec=TEAL, lw=1.15, rad=0.55, zorder=3)
    badge_circle(ax, 80.0, 32.4, "C2", bg=TEAL, r=0.88, fs=7.5)
    ax.text(81.4, 32.4, "Conditional Flip (CFR)", fontsize=8.05, fontweight="bold", color=DARK, va="center", zorder=4)
    rbox(ax, 94.3, 31.65, 3.1, 1.4, fc="white", ec=TEAL, lw=0.65, rad=0.25, zorder=5)
    ax.text(95.85, 32.35, r"$L\rightarrow R$", fontsize=5.8, fontweight="bold", color=CRIMSON, ha="center", va="center", zorder=6)

    draw_funnel_with_dots_prominent(ax, 81.8, 27.95, scale=1.30, zorder=5)
    ax.text(91.0, 29.8, r"$\hat{y}(1,0){=}0 \rightarrow \hat{y}(1,1){=}1$", fontsize=7.0, fontweight="bold", color=DARK, ha="center", va="center", zorder=4)
    ax.text(91.0, 28.05, "Clean-correct trials only", fontsize=6.35, fontstyle="italic", color=TEAL, ha="center", va="center", zorder=4)
    ax.text(91.0, 26.45, "Excludes preexisting errors", fontsize=6.25, fontstyle="italic", color=SLATE, ha="center", va="center", zorder=4)

    rbox(ax, 79.6, 23.45, 17.8, 1.8, fc="white", ec="#6EE7B7", lw=0.7, rad=0.32, zorder=4)
    ax.text(88.5, 24.35, "Shin EEGNet  54.80% vs 26.77% NPP (>2x)",
            fontsize=6.3, fontweight="bold", color=TEAL, ha="center", va="center", zorder=5)

    arrow(ax, 76.8, 39.2, 78.8, 39.2, color=OCHRE, lw=1.4, ms=9.2, zorder=6)
    arrow(ax, 76.8, 29.8, 78.8, 29.8, color=TEAL, lw=1.4, ms=9.2, zorder=6)

    # --------------------------------------------------------------------------
    # STAGE D: Operational Resilience & Offline 20-Step Replay (y=[1.8, 18.4])
    # --------------------------------------------------------------------------
    rbox(ax, 34.4, 1.8, 63.8, 16.6, fc="white", ec=TEAL, lw=1.15, rad=0.58, zorder=3)
    badge_circle(ax, 35.5, 17.2, "D", bg=TEAL, r=0.88, fs=8.0)
    ax.text(36.9, 17.2, "Preprocessing Resilience & Offline 20-Step Replay",
            fontsize=8.8, fontweight="bold", color=TEAL, va="center", zorder=4)

    ax.plot([65.4, 65.4], [2.4, 15.8], color=BORDER_GRAY, lw=0.8, ls="--", zorder=4)

    # D1 Left: 4 Vertical Gauge Bars + 3 Sleek Icon-Led Survival Cards
    ax.text(35.6, 14.95, "D1  Preprocessing & Defense Survival", fontsize=7.75, fontweight="bold", color=DARK, va="center", zorder=4)
    bars_d1 = [
        ("NPP\nSmooth", 46.5, SLATE_LIGHT),
        ("Ours\nSmooth", 87.0, CRIMSON),
        ("Ours\nDemean", 96.4, "#7F1D1D"),
        ("Clean\nFT", 80.7, TEAL),
    ]
    bx0, bgap, bw = 35.9, 3.35, 2.35
    base_y, max_h = 4.95, 7.6
    y_chance = base_y + 0.50 * max_h
    ax.plot([bx0 - 0.35, bx0 + 3 * bgap + bw + 0.25], [y_chance, y_chance],
            color=SLATE_LIGHT, lw=0.75, ls=":", zorder=6)
    ax.text(bx0 + 3 * bgap + bw + 0.35, y_chance, "50%", fontsize=5.35, fontstyle="italic",
            color=SLATE, va="center", ha="left", zorder=6)
    for idx, (blbl, val, col) in enumerate(bars_d1):
        bx = bx0 + idx * bgap
        rbox(ax, bx, base_y, bw, max_h, fc="#F1F5F9", ec="#E2E8F0", lw=0.5, rad=0.16, zorder=4)
        fh = max_h * (val / 100.0)
        rbox(ax, bx, base_y, bw, fh, fc=col, ec="none", lw=0, rad=0.16, zorder=5)
        ax.text(bx + bw / 2, base_y + fh + 0.55, f"{val:.1f}%", fontsize=6.35, fontweight="bold", color=DARK, ha="center", va="center", zorder=6)
        ax.text(bx + bw / 2, base_y - 1.25, blbl, fontsize=6.05, fontstyle="italic", color=SLATE, ha="center", va="center", zorder=6)

    # 3 Icon-Led Mini Cards in D1
    d1_cards = [
        (10.65, TEAL_BG, "#99F6E4", "wave", TEAL, "LP & CAR Survival", r"$\geq$72.8% LP kept & near-zero CAR"),
        (6.7, NAVY_BG, "#BFDBFE", "shield", NAVY, "Post-Training Defenses", "Survives 10% FT & 5-run MC-SAP"),
        (2.75, CRIMSON_BG, "#FECACA", "watch", CRIMSON, "Real-Time Overhead", "<0.04 ms/trial (<0.02 ms inf.)"),
    ]
    for cy_c, fc_c, ec_c, itype, icol, ctitle, csub in d1_cards:
        rbox(ax, 49.7, cy_c, 14.8, 3.25, fc=fc_c, ec=ec_c, lw=0.7, rad=0.3, zorder=4)
        if itype == "wave":
            draw_wave_filter_icon(ax, 51.05, cy_c + 1.62, scale=0.82, color=icol, zorder=5)
        elif itype == "shield":
            draw_gear_shield_icon(ax, 51.05, cy_c + 1.62, scale=0.85, color=icol, zorder=5)
        else:
            draw_stopwatch_icon(ax, 51.05, cy_c + 1.62, scale=0.85, color=icol, zorder=5)
        ax.text(52.4, cy_c + 2.2, ctitle, fontsize=6.4, fontweight="bold", color=DARK, va="center", zorder=5)
        ax.text(52.4, cy_c + 0.95, csub, fontsize=5.9, fontstyle="italic", color=SLATE, va="center", zorder=5)

    # D2 Right: Shield Gate + 0..5 Assistive Trajectory + Replay Trade-Off Card
    ax.text(66.5, 14.95, "D2  Offline 20-Step Command Gating Replay", fontsize=7.75, fontweight="bold", color=DARK, va="center", zorder=4)

    rbox(ax, 66.5, 7.6, 9.3, 6.1, fc=NAVY_BG, ec=NAVY, lw=0.85, rad=0.38, zorder=4)
    draw_shield_icon(ax, 67.75, 12.25, scale=0.70, color=NAVY, zorder=5)
    ax.text(71.95, 12.25, "Margin Gate", fontsize=6.8, fontweight="bold", color=NAVY, ha="center", va="center", zorder=5)
    ax.text(71.15, 10.45, r"$\leq 10$% normal FPR", fontsize=6.15, fontstyle="italic", color=SLATE, ha="center", va="center", zorder=5)
    # Two micro status pills inside Margin Gate card
    rbox(ax, 67.0, 8.1, 4.0, 1.35, fc="white", ec="#6EE7B7", lw=0.55, rad=0.2, zorder=5)
    draw_check_circle(ax, 67.55, 8.78, r=0.28, bg=TEAL, zorder=6)
    ax.text(68.1, 8.78, "Pass", fontsize=5.55, fontweight="bold", color=TEAL, va="center", zorder=6)
    rbox(ax, 71.3, 8.1, 4.0, 1.35, fc="white", ec="#FCD34D", lw=0.55, rad=0.2, zorder=5)
    draw_pause_circle(ax, 71.85, 8.78, r=0.28, bg=OCHRE, zorder=6)
    ax.text(72.4, 8.78, "Hold", fontsize=5.55, fontweight="bold", color=OCHRE, va="center", zorder=6)

    arrow(ax, 75.8, 10.75, 77.7, 10.75, color=TEAL, lw=1.15, ms=7.8, zorder=5)

    sx0, sgap, sy = 78.85, 3.3, 10.75
    for step in range(6):
        cx = sx0 + step * sgap
        is_goal = (step == 5)
        if is_goal:
            ax.add_patch(Circle((cx, sy), 1.18, fc=TEAL_BG, ec=TEAL, lw=0.8, ls="--", zorder=4))
        ax.add_patch(Circle((cx, sy), 0.92, facecolor=TEAL if is_goal else "white",
                            edgecolor=TEAL if is_goal else NAVY, lw=1.05, zorder=5))
        ax.text(cx, sy - 0.03, str(step), fontsize=7.2, fontweight="bold",
                color="white" if is_goal else DARK, ha="center", va="center", zorder=6)
        if step < 5:
            arrow(ax, cx + 0.98, sy, cx + sgap - 0.98, sy, color=TEAL, lw=0.92, ms=5.8, zorder=4)

    # Goal flag on Goal 5
    gx_f = sx0 + 5 * sgap
    ax.plot([gx_f, gx_f], [sy + 0.95, sy + 2.35], color=TEAL, lw=1.0, zorder=5)
    ax.add_patch(Polygon([(gx_f, sy + 2.35), (gx_f + 1.05, sy + 2.02), (gx_f, sy + 1.68)],
                         closed=True, fc=TEAL, ec="none", zorder=5))
    ax.text(gx_f - 0.35, sy + 1.98, "Goal", fontsize=6.2, fontweight="bold", color=TEAL, ha="right", va="center", zorder=5)

    # Trajectory action arcs (+1 correct, -1 wrong, 0 pause)
    arrow(ax, sx0 + 2 * sgap, sy + 0.95, sx0 + 3 * sgap, sy + 0.95, color=TEAL, lw=0.85, rad=-0.45, ms=5.8, zorder=5)
    ax.text(sx0 + 2.5 * sgap, sy + 2.15, "+1 correct", fontsize=5.95, fontstyle="italic", color=TEAL, ha="center")
    arrow(ax, sx0 + 2 * sgap, sy - 0.95, sx0 + 1 * sgap, sy - 0.95, color=CRIMSON, lw=0.85, rad=-0.45, ms=5.8, zorder=5)
    ax.text(sx0 + 1.5 * sgap, sy - 2.1, "-1 wrong", fontsize=5.95, fontstyle="italic", color=CRIMSON, ha="center")

    # Amber pause self-loop on step 3
    p3x = sx0 + 3 * sgap
    arrow(ax, p3x + 0.45, sy - 0.85, p3x - 0.45, sy - 0.85, color=OCHRE, lw=0.85, rad=-1.05, ms=5.5, zorder=5)
    ax.text(p3x + 0.35, sy - 2.26, "0 withheld (pause)", fontsize=5.95, fontstyle="italic", color=OCHRE, ha="center")

    # Bottom shaded Trade-off Summary Card inside D2
    rbox(ax, 66.5, 2.75, 30.7, 3.65, fc=OCHRE_BG, ec="#FCD34D", lw=0.75, rad=0.3, zorder=4)
    draw_pause_circle(ax, 67.85, 4.58, r=0.52, bg=OCHRE, zorder=5)
    ax.text(69.1, 4.58, "Offline Transformer replay (45 eps) intercepts 15 wrong moves,\nyet withholds 22 correct moves and lowers completions 20 to 18.",
            fontsize=6.25, fontstyle="italic", color=DARK, va="center", ha="left", linespacing=1.35, zorder=5)

    # Straight vertical downward arrows into Stage D (completely clear of Stage D header!)
    arrow(ax, 72.5, 22.8, 72.5, 18.4, color=TEAL, lw=1.3, ms=8.8, zorder=6)
    arrow(ax, 88.5, 22.8, 88.5, 18.4, color=TEAL, lw=1.3, ms=8.8, zorder=6)

    for ext, extra in [("pdf", {}), ("svg", {}), ("png", {"dpi": 300})]:
        p = os.path.join(OUT_DIR, f"fig1_architecture.{ext}")
        fig.savefig(p, bbox_inches="tight", pad_inches=0.04, **extra)
        print("Saved", p)
    plt.close(fig)


if __name__ == "__main__":
    draw_cmifuzz_clean()
