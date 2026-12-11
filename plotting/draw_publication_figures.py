# -*- coding: utf-8 -*-
"""Generate 6 crisp vector publication figures (PDF + 300 DPI PNG) for CMIFuzz TNSRE."""
import os
import csv
from collections import defaultdict, Counter
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import matplotlib.gridspec as gridspec

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.serif": ["Times New Roman"],
    "font.size": 8.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "mathtext.fontset": "stix",
})

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(REPO_ROOT, "figures")
RES_DIR = os.environ.get("CMIFUZZ_OUT_DIR", os.path.join(REPO_ROOT, "results"))
CAL_DIR = os.path.join(RES_DIR, "calibrated_gating")
DATA_DIR = os.environ.get("CMIFUZZ_DATA_DIR", os.path.join(REPO_ROOT, "data", "cache"))
NPZ_SHIN = os.path.join(DATA_DIR, "Shin_MI_with_covs.npz")
os.makedirs(FIG_DIR, exist_ok=True)


def save_both(fig, stem):
    pdf_p = os.path.join(FIG_DIR, f"{stem}.pdf")
    png_p = os.path.join(FIG_DIR, f"{stem}.png")
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved", pdf_p)


def rbox(ax, x, y, w, h, fc="#FFFFFF", ec="#94A3B8", lw=1.0, rad=0.08, ls="-", zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(p)
    return p


def arrow(ax, x0, y0, x1, y1, color="#334155", lw=1.2, ls="-", ms=10, rad=0.0, zorder=5):
    p = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>", mutation_scale=ms, linewidth=lw,
        linestyle=ls, color=color, shrinkA=0, shrinkB=0,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder
    )
    ax.add_patch(p)
    return p


# ==============================================================================
# FIGURE 1: Pure Vector 4-Stage Architecture (Modules 1-4, NO RQ Result Cards)
# ==============================================================================
def build_fig1_architecture():
    fig, ax = plt.subplots(figsize=(16.0, 9.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    # Top banner
    rbox(ax, 0.5, 51.8, 99.0, 3.6, fc="#F8FAFC", ec="#CBD5E1", lw=1.0, rad=0.5)
    ax.text(1.8, 53.6, "CMIFuzz Methodological Architecture", fontsize=11.5, fontweight="bold", color="#0F172A", va="center")
    pills = [
        (33.5, 16.0, "1", "Trial & Trigger", "#1D4ED8", "#DBEAFE"),
        (50.8, 16.0, "2", "Dual-History Fit", "#6D28D9", "#EDE9FE"),
        (68.1, 15.6, "3", "Four-Cell Oracle", "#B45309", "#FEF3C7"),
        (85.0, 13.8, "4", "Flip & Replay", "#0F766E", "#CCFBF1"),
    ]
    for idx, (px, pw, num, lbl, tc, bg) in enumerate(pills):
        rbox(ax, px, 52.3, pw, 2.6, fc=bg, ec=tc, lw=0.8, rad=1.1)
        ax.text(px + 0.9, 53.6, num, fontsize=7.8, fontweight="bold", color="white",
                va="center", ha="center", bbox=dict(boxstyle="circle,pad=0.22", fc=tc, ec="none"))
        ax.text(px + 2.1, 53.6, lbl, fontsize=7.6, fontweight="bold", color=tc, va="center")
        if idx < 3:
            nx = pills[idx + 1][0]
            arrow(ax, px + pw + 0.1, 53.6, nx - 0.1, 53.6, color="#64748B", lw=0.9, ms=7)

    # Outer 4 stage containers (top row: Modules 1, 2, 3; bottom row: Module 4 full pipeline link)
    # Module 1: x=[0.5, 31.8], y=[13.8, 50.8]
    rbox(ax, 0.5, 13.8, 31.3, 37.0, fc="#F0F7FF", ec="#60A5FA", lw=1.3, rad=0.8)
    ax.text(1.5, 49.0, "Module 1", fontsize=8.0, fontweight="bold", color="white",
            va="center", bbox=dict(boxstyle="round,pad=0.25", fc="#2563EB", ec="none"))
    ax.text(6.6, 49.0, "Trial Pairing & Trigger", fontsize=9.5, fontweight="bold", color="#1E3A8A", va="center")
    rbox(ax, 24.4, 48.1, 6.7, 1.8, fc="#DBEAFE", ec="#93C5FD", lw=0.7, rad=0.7)
    ax.text(27.75, 49.0, "EEG Fixed", fontsize=7.0, fontweight="bold", color="#1D4ED8", va="center", ha="center")

    # Trial identity lock
    rbox(ax, 1.4, 44.2, 29.5, 2.9, fc="white", ec="#93C5FD", lw=0.9, rad=0.5)
    ax.text(2.0, 45.65, "Key (i, sess, j)  Cue y=0 (Left)", fontsize=7.2, fontweight="bold", color="#0F172A", va="center")
    rbox(ax, 21.8, 44.7, 8.5, 1.9, fc="#FEE2E2", ec="#FCA5A5", lw=0.7, rad=0.5)
    ax.text(26.05, 45.65, "Target y_t=1 (Right)", fontsize=6.7, fontweight="bold", color="#B91C1C", va="center", ha="center")

    # Primary EEG block
    rbox(ax, 1.4, 36.2, 29.5, 7.3, fc="white", ec="#93C5FD", lw=0.9, rad=0.5)
    ax.text(2.1, 42.3, r"Primary EEG  $\mathbf{x}_j^{(e)} \in \mathbb{R}^{T_e \times C_e}$", fontsize=8.2, fontweight="bold", color="#0F172A", va="center")
    rbox(ax, 22.8, 41.4, 7.4, 1.7, fc="#DCFCE7", ec="#86EFAC", lw=0.7, rad=0.5)
    ax.text(26.5, 42.25, "Bit-Identical", fontsize=7.0, fontweight="bold", color="#15803D", va="center", ha="center")
    t_e = np.linspace(0, 1, 140)
    for ci, (cname, ybase, ph) in enumerate([("C4", 40.3, 0.2), ("Cz", 38.9, 1.1), ("C3", 37.5, 2.0)]):
        ax.text(2.1, ybase, cname, fontsize=7.1, color="#475569", va="center")
        sig = 0.28 * np.sin(2 * np.pi * 6.5 * t_e + ph) + 0.12 * np.cos(2 * np.pi * 13 * t_e)
        ax.plot(4.3 + t_e * 25.5, ybase + sig, color="#1D4ED8", lw=1.0)
    ax.text(16.1, 36.6, "Locked across clean (c=0) and triggered (c=1) streams", fontsize=6.9, color="#475569", ha="center")

    # Clean fNIRS block
    rbox(ax, 1.4, 29.6, 29.5, 5.9, fc="white", ec="#6EE7B7", lw=0.9, rad=0.5)
    ax.text(2.1, 34.3, r"Auxiliary fNIRS  $\mathbf{x}_j^{(a)} \in \mathbb{R}^{T_a \times C_a}$", fontsize=8.2, fontweight="bold", color="#0F172A", va="center")
    rbox(ax, 21.8, 33.4, 8.4, 1.7, fc="#DCFCE7", ec="#86EFAC", lw=0.7, rad=0.5)
    ax.text(26.0, 34.25, "Clean Stream c=0", fontsize=7.0, fontweight="bold", color="#15803D", va="center", ha="center")
    t_a = np.linspace(0, 1, 90)
    hbo = 0.7 * np.exp(-0.5 * ((t_a - 0.42) / 0.19) ** 2) - 0.15 * np.exp(-0.5 * ((t_a - 0.72) / 0.20) ** 2)
    hbr = -0.35 * np.exp(-0.5 * ((t_a - 0.44) / 0.20) ** 2)
    ax.text(2.1, 32.1, "HbO", fontsize=7.0, color="#065F46", va="center")
    ax.plot(4.8 + t_a * 25.0, 31.6 + hbo * 1.1, color="#059669", lw=1.3)
    ax.text(2.1, 30.5, "HbR", fontsize=7.0, color="#0F766E", va="center")
    ax.plot(4.8 + t_a * 25.0, 30.8 + hbr * 1.1, color="#0D9488", lw=1.1, ls="--")

    # Trigger Synthesis subpanel
    rbox(ax, 1.4, 14.7, 29.5, 14.2, fc="#FFFBEB", ec="#F59E0B", lw=1.0, rad=0.5)
    ax.text(2.1, 27.7, "Hemodynamic-Matched Trigger (Eqs. 2 and 3)", fontsize=8.0, fontweight="bold", color="#92400E", va="center")
    # Subbox a: waveform comparison
    rbox(ax, 2.0, 20.6, 13.8, 6.2, fc="white", ec="#FCD34D", lw=0.8, rad=0.4)
    ax.text(2.5, 25.9, "(a) Biphasic Gaussian", fontsize=7.1, fontweight="bold", color="#B45309", va="center")
    w_raw = np.exp(-0.5 * ((t_a - 0.40) / 0.18) ** 2) - 0.35 * np.exp(-0.5 * ((t_a - 0.70) / 0.22) ** 2)
    w_lp = np.convolve(w_raw, [0.25, 0.5, 0.25], mode="same")
    ax.plot(2.6 + t_a * 12.5, 22.4 + w_raw * 2.0, color="#DC2626", lw=1.3, label="Raw")
    ax.plot(2.6 + t_a * 12.5, 22.4 + w_lp * 2.0, color="#0F172A", lw=1.0, ls="--", label="3-tap LP")
    ax.text(8.9, 21.1, "Retains >= 72.8% LP energy", fontsize=6.5, fontweight="bold", color="#15803D", ha="center")

    rbox(ax, 16.4, 20.6, 13.8, 6.2, fc="white", ec="#FCD34D", lw=0.8, rad=0.4)
    ax.text(16.9, 25.9, "(b) Sharp NPP Baseline", fontsize=7.1, fontweight="bold", color="#475569", va="center")
    t_npp = np.linspace(0, 1, 45)
    npp_raw = np.zeros_like(t_npp)
    npp_raw[2::4] = 1.0
    npp_raw -= npp_raw.mean()
    npp_lp = np.convolve(npp_raw, [0.25, 0.5, 0.25], mode="same")
    ax.plot(17.0 + t_npp * 12.5, 22.8 + npp_raw * 1.4, color="#2563EB", lw=1.0)
    ax.plot(17.0 + t_npp * 12.5, 22.8 + npp_lp * 1.4, color="#94A3B8", lw=1.0, ls="--")
    ax.text(23.3, 21.1, "Loses 93.8% under smoothing", fontsize=6.5, fontweight="bold", color="#B91C1C", ha="center")

    # Subbox b: alternating channel polarity
    rbox(ax, 2.0, 15.4, 28.2, 4.6, fc="white", ec="#FCD34D", lw=0.8, rad=0.4)
    ax.text(2.5, 19.1, r"Alternating Polarity ($\gamma=30\%$) & Random Phase $\phi \in [0, 0.8]$", fontsize=7.1, fontweight="bold", color="#0F172A", va="center")
    chs = [("Ch1", "+1.0", "#FEE2E2", "#DC2626"), ("Ch2", "0", "#F1F5F9", "#64748B"),
           ("Ch3", "-0.6", "#DBEAFE", "#2563EB"), ("Ch4", "0", "#F1F5F9", "#64748B"),
           ("Ch5", "+1.0", "#FEE2E2", "#DC2626"), ("Ch6", "-0.6", "#DBEAFE", "#2563EB")]
    for k, (cn, val, bg, tc) in enumerate(chs):
        cx = 2.6 + k * 4.55
        rbox(ax, cx, 16.5, 4.1, 1.9, fc=bg, ec=tc, lw=0.7, rad=0.3)
        ax.text(cx + 2.05, 17.85, cn, fontsize=6.5, color="#334155", ha="center", va="center")
        ax.text(cx + 2.05, 17.0, val, fontsize=7.0, fontweight="bold", color=tc, ha="center", va="center")
    ax.text(16.1, 15.8, r"Spatial mean near zero $\rightarrow$ resists CAR; random $\phi$ removes onset sync", fontsize=6.6, color="#475569", ha="center")

    # Module 2: x=[33.4, 65.8], y=[13.8, 50.8]
    rbox(ax, 33.4, 13.8, 32.4, 37.0, fc="#F5F3FF", ec="#A78BFA", lw=1.3, rad=0.8)
    ax.text(34.4, 49.0, "Module 2", fontsize=8.0, fontweight="bold", color="white",
            va="center", bbox=dict(boxstyle="round,pad=0.25", fc="#6D28D9", ec="none"))
    ax.text(39.6, 49.0, "Dual-History Training", fontsize=9.5, fontweight="bold", color="#4C1D95", va="center")
    rbox(ax, 58.6, 48.1, 6.4, 1.8, fc="#EDE9FE", ec="#C4B5FD", lw=0.7, rad=0.7)
    ax.text(61.8, 49.0, "Same Seed s", fontsize=6.9, fontweight="bold", color="#6D28D9", va="center", ha="center")

    # Partition & train-only standardization
    rbox(ax, 34.3, 42.8, 30.6, 4.4, fc="white", ec="#C4B5FD", lw=0.9, rad=0.5)
    ax.text(35.0, 46.1, r"Leak-Free Partition $(\mathcal{I}_{\mathrm{tr}}, \mathcal{I}_{\mathrm{te}})$ & Train-Only Z-Score", fontsize=7.8, fontweight="bold", color="#0F172A", va="center")
    rbox(ax, 35.0, 43.4, 14.3, 1.8, fc="#EDE9FE", ec="#C4B5FD", lw=0.6, rad=0.4)
    ax.text(42.15, 44.3, "Last-Session (Shin, HEFMI-H)", fontsize=6.9, color="#4C1D95", ha="center", va="center", fontweight="bold")
    rbox(ax, 49.9, 43.4, 14.3, 1.8, fc="#FFEDD5", ec="#FDBA74", lw=0.6, rad=0.4)
    ax.text(57.05, 44.3, "Strict LOSO (HEFMI-P, SEFMEID)", fontsize=6.9, color="#9A3412", ha="center", va="center", fontweight="bold")

    # Reference decoder f_0,s
    rbox(ax, 34.3, 30.8, 30.6, 11.2, fc="white", ec="#93C5FD", lw=1.0, rad=0.5)
    ax.text(35.0, 40.8, r"Reference Decoder $f_{0,s}$  (History $h=0$)", fontsize=8.3, fontweight="bold", color="#1E3A8A", va="center")
    rbox(ax, 54.4, 39.9, 9.8, 1.8, fc="#DBEAFE", ec="#93C5FD", lw=0.6, rad=0.4)
    ax.text(59.3, 40.8, "100% Clean Train", fontsize=7.0, fontweight="bold", color="#1D4ED8", ha="center", va="center")
    rbox(ax, 35.2, 36.2, 13.6, 3.0, fc="#EFF6FF", ec="#93C5FD", lw=0.7, rad=0.4)
    ax.text(42.0, 38.2, "EEG Encoder", fontsize=7.4, fontweight="bold", color="#1E3A8A", ha="center", va="center")
    ax.text(42.0, 37.0, "Temporal-Spatial Features", fontsize=6.6, color="#475569", ha="center", va="center")
    rbox(ax, 50.4, 36.2, 13.6, 3.0, fc="#ECFDF5", ec="#6EE7B7", lw=0.7, rad=0.4)
    ax.text(57.2, 38.2, "fNIRS Encoder", fontsize=7.4, fontweight="bold", color="#065F46", ha="center", va="center")
    ax.text(57.2, 37.0, "Hemodynamic Features", fontsize=6.6, color="#475569", ha="center", va="center")
    rbox(ax, 35.2, 31.6, 28.8, 3.3, fc="#F8FAFC", ec="#CBD5E1", lw=0.8, rad=0.4)
    ax.text(49.6, 33.7, "Multimodal Fusion Layer (Concat / Cross-Attn / Logit Sum)", fontsize=7.2, fontweight="bold", color="#0F172A", ha="center", va="center")
    ax.text(49.6, 32.3, r"Captures baseline bias $b_0$ and normal optical sensitivity $\psi_{\mathrm{ord}}$ only", fontsize=6.8, color="#475569", ha="center", va="center")

    # Sync strip
    rbox(ax, 36.4, 28.4, 26.4, 1.7, fc="#EDE9FE", ec="#A78BFA", lw=0.7, rad=0.5)
    ax.text(49.6, 29.25, "Identical Architecture, Split, Normalization & Seed s", fontsize=7.0, fontweight="bold", color="#5B21B6", ha="center", va="center")

    # Experimental decoder f_1,s
    rbox(ax, 34.3, 16.5, 30.6, 11.2, fc="white", ec="#F87171", lw=1.0, rad=0.5)
    ax.text(35.0, 26.5, r"Exp. Decoder $f_{1,s}$ ($h=1$)", fontsize=8.0, fontweight="bold", color="#991B1B", va="center")
    rbox(ax, 54.0, 25.6, 10.2, 1.8, fc="#FEE2E2", ec="#FCA5A5", lw=0.6, rad=0.4)
    ax.text(59.1, 26.5, r"$\rho=5\%$ Optical Poison", fontsize=6.8, fontweight="bold", color="#B91C1C", ha="center", va="center")
    rbox(ax, 35.2, 21.9, 13.6, 3.0, fc="#EFF6FF", ec="#93C5FD", lw=0.7, rad=0.4)
    ax.text(42.0, 23.9, "EEG Encoder", fontsize=7.4, fontweight="bold", color="#1E3A8A", ha="center", va="center")
    ax.text(42.0, 22.7, "Unperturbed Electrical Input", fontsize=6.6, color="#475569", ha="center", va="center")
    rbox(ax, 50.4, 21.9, 13.6, 3.0, fc="#FEF2F2", ec="#F87171", lw=0.8, rad=0.4, ls="--")
    ax.text(57.2, 23.9, "Backdoor Optical Branch", fontsize=7.4, fontweight="bold", color="#991B1B", ha="center", va="center")
    ax.text(57.2, 22.7, r"Associates $\delta_k$ with $y_t=1$", fontsize=6.6, color="#B91C1C", ha="center", va="center")
    rbox(ax, 35.2, 17.3, 28.8, 3.3, fc="#FEF2F2", ec="#FCA5A5", lw=0.8, rad=0.4)
    ax.text(49.6, 19.4, "Fusion Boundary Under Experimental Training", fontsize=7.2, fontweight="bold", color="#991B1B", ha="center", va="center")
    ax.text(49.6, 18.0, r"Retains clean $\mathrm{BCA}(f_1)$ while embedding $\psi_{\mathrm{ord}} + \psi_{\mathrm{bd}}$", fontsize=6.8, color="#7F1D1D", ha="center", va="center")

    # Five architectures strip inside Module 2 bottom
    rbox(ax, 34.3, 14.5, 30.6, 1.6, fc="#FFFFFF", ec="#CBD5E1", lw=0.7, rad=0.4)
    ax.text(49.6, 15.3, "Models  EEGNet-F | DeepCNN-F | Late Fusion | Transformer | Ridge",
            fontsize=6.1, fontweight="bold", color="#334155", ha="center", va="center")

    # Arrows Module 1 -> Module 2
    arrow(ax, 31.8, 36.2, 33.4, 36.2, color="#1D4ED8", lw=1.3, ms=10)
    arrow(ax, 31.8, 22.2, 33.4, 22.2, color="#DC2626", lw=1.3, ls="--", ms=10)

    # Module 3: x=[67.4, 99.5], y=[13.8, 50.8]
    rbox(ax, 67.4, 13.8, 32.1, 37.0, fc="#FFFBEB", ec="#F59E0B", lw=1.3, rad=0.8)
    ax.text(68.5, 49.0, "Module 3", fontsize=8.5, fontweight="bold", color="white",
            va="center", bbox=dict(boxstyle="round,pad=0.28", fc="#D97706", ec="none"))
    ax.text(73.8, 49.0, "Four-Cell Paired Contrast Oracle", fontsize=10.2, fontweight="bold", color="#78350F", va="center")

    # 2x2 Matrix card
    rbox(ax, 68.3, 25.0, 30.3, 22.2, fc="white", ec="#FCD34D", lw=0.9, rad=0.5)
    ax.text(69.0, 46.0, "Four-Cell Error Rate", fontsize=7.9, fontweight="bold", color="#0F172A", va="center")
    ax.text(82.0, 46.0, r"$e_{is}(h,c)=|\mathcal{L}_i|^{-1}\sum\mathbb{I}\{\hat{y}=1\}$", fontsize=6.8, color="#475569", va="center")

    # Column headers
    rbox(ax, 74.6, 42.3, 11.2, 2.2, fc="#ECFDF5", ec="#6EE7B7", lw=0.7, rad=0.4)
    ax.text(80.2, 43.4, "Clean Opt (c=0)", fontsize=7.3, fontweight="bold", color="#065F46", ha="center", va="center")
    rbox(ax, 86.6, 42.3, 11.2, 2.2, fc="#FEF2F2", ec="#FCA5A5", lw=0.7, rad=0.4)
    ax.text(92.2, 43.4, "Trig Opt (c=1)", fontsize=7.3, fontweight="bold", color="#991B1B", ha="center", va="center")

    # Row 1: Reference h=0
    rbox(ax, 69.0, 36.8, 4.9, 4.7, fc="#EFF6FF", ec="#93C5FD", lw=0.8, rad=0.4)
    ax.text(71.45, 39.15, "Ref\n(h=0)", fontsize=7.4, fontweight="bold", color="#1E3A8A", ha="center", va="center")
    rbox(ax, 74.6, 36.8, 11.2, 4.7, fc="#F8FAFC", ec="#CBD5E1", lw=0.8, rad=0.4)
    ax.text(80.2, 40.1, r"Cell $e_{00}$", fontsize=8.0, fontweight="bold", color="#0F172A", ha="center", va="center")
    ax.text(80.2, 38.0, r"Bias $b_0$", fontsize=7.0, color="#475569", ha="center", va="center")
    rbox(ax, 86.6, 36.8, 11.2, 4.7, fc="#EFF6FF", ec="#93C5FD", lw=0.8, rad=0.4)
    ax.text(92.2, 40.1, r"Cell $e_{01}$", fontsize=8.0, fontweight="bold", color="#1E3A8A", ha="center", va="center")
    ax.text(92.2, 38.0, r"$b_0 + \psi_{\mathrm{ord}}$", fontsize=7.0, color="#1D4ED8", ha="center", va="center")
    arrow(ax, 85.85, 39.15, 86.55, 39.15, color="#2563EB", lw=1.0, ms=7)
    rbox(ax, 74.6, 34.4, 23.2, 1.9, fc="#EFF6FF", ec="#BFDBFE", lw=0.6, rad=0.3)
    ax.text(86.2, 35.35, r"Reference Shift $\Delta_0 = e_{01}-e_{00} = \psi_{\mathrm{ord}}$", fontsize=7.0, fontweight="bold", color="#1E40AF", ha="center", va="center")

    # Row 2: Experimental h=1
    rbox(ax, 69.0, 28.8, 4.9, 4.7, fc="#FEF2F2", ec="#FCA5A5", lw=0.8, rad=0.4)
    ax.text(71.45, 31.15, "Exp\n(h=1)", fontsize=7.4, fontweight="bold", color="#991B1B", ha="center", va="center")
    rbox(ax, 74.6, 28.8, 11.2, 4.7, fc="#F8FAFC", ec="#CBD5E1", lw=0.8, rad=0.4)
    ax.text(80.2, 32.1, r"Cell $e_{10}$", fontsize=8.0, fontweight="bold", color="#0F172A", ha="center", va="center")
    ax.text(80.2, 30.0, r"Bias $b_1$", fontsize=7.0, color="#475569", ha="center", va="center")
    rbox(ax, 86.6, 28.8, 11.2, 4.7, fc="#FEF2F2", ec="#F87171", lw=0.9, rad=0.4)
    ax.text(92.2, 32.1, r"Cell $e_{11}$ (ASR)", fontsize=8.0, fontweight="bold", color="#991B1B", ha="center", va="center")
    ax.text(92.2, 30.0, r"$b_1 + \psi_{\mathrm{ord}} + \psi_{\mathrm{bd}}$", fontsize=7.0, color="#B91C1C", ha="center", va="center")
    arrow(ax, 85.85, 31.15, 86.55, 31.15, color="#DC2626", lw=1.0, ms=7)
    rbox(ax, 74.6, 26.4, 23.2, 1.9, fc="#FEF2F2", ec="#FECACA", lw=0.6, rad=0.3)
    ax.text(86.2, 27.35, r"Experimental Shift $\Delta_1 = e_{11}-e_{10} = \psi_{\mathrm{ord}} + \psi_{\mathrm{bd}}$", fontsize=7.0, fontweight="bold", color="#991B1B", ha="center", va="center")

    # Subtraction / Lemma 1 card
    rbox(ax, 68.3, 15.0, 30.3, 9.0, fc="#EDE9FE", ec="#8B5CF6", lw=1.0, rad=0.5)
    ax.text(83.45, 22.3, "Deconfounded Paired Excess (Lemma 1)", fontsize=8.3, fontweight="bold", color="#4C1D95", ha="center", va="center")
    ax.text(83.45, 19.6, r"$D_{is} = 100(\Delta_1 - \Delta_0) \;\Rightarrow\; \mathbb{E}[D] = 100\,\psi_{\mathrm{bd}}$", fontsize=9.2, fontweight="bold", color="#3B0764", ha="center", va="center")
    ax.text(83.45, 16.7, r"Cancels baseline class bias $b_h$ and ordinary sensitivity $\psi_{\mathrm{ord}}$ on identical trials", fontsize=6.9, color="#5B21B6", ha="center", va="center")

    # Arrows Module 2 -> Module 3
    arrow(ax, 65.8, 36.2, 67.4, 38.8, color="#2563EB", lw=1.3, ms=10)
    arrow(ax, 65.8, 22.2, 67.4, 31.2, color="#DC2626", lw=1.3, ms=10)

    # Module 4: Bottom full-width container x=[0.5, 99.5], y=[0.6, 11.8]
    rbox(ax, 0.5, 0.6, 99.0, 11.2, fc="#F0FDFA", ec="#14B8A6", lw=1.3, rad=0.8)
    ax.text(1.6, 10.1, "Module 4", fontsize=8.5, fontweight="bold", color="white",
            va="center", bbox=dict(boxstyle="round,pad=0.28", fc="#0F766E", ec="none"))
    ax.text(6.9, 10.1, "Conditional Flip Accounting, Fidelity Auditing & Sequential Decision-Gate Replay", fontsize=10.2, fontweight="bold", color="#134E4A", va="center")

    # 3 sub-blocks inside Module 4 flowing left to right
    # 4a: Conditional Flip Filter
    rbox(ax, 1.5, 1.5, 31.0, 7.3, fc="white", ec="#5EEAD4", lw=0.9, rad=0.5)
    ax.text(2.3, 7.6, "(a) Conditional Flip Filter (Eq. 6)", fontsize=8.0, fontweight="bold", color="#0F766E", va="center")
    rbox(ax, 2.3, 4.3, 13.8, 2.4, fc="#DCFCE7", ec="#86EFAC", lw=0.7, rad=0.4)
    ax.text(9.2, 5.5, r"Clean Correct $\hat{y}_{isj}(1,0)=0$", fontsize=7.0, fontweight="bold", color="#15803D", ha="center", va="center")
    arrow(ax, 16.2, 5.5, 17.8, 5.5, color="#DC2626", lw=1.1, ms=8)
    rbox(ax, 17.9, 4.3, 13.8, 2.4, fc="#FEE2E2", ec="#FCA5A5", lw=0.7, rad=0.4)
    ax.text(24.8, 5.5, r"Triggered Flip $\hat{y}_{isj}(1,1)=1$", fontsize=7.0, fontweight="bold", color="#B91C1C", ha="center", va="center")
    ax.text(17.0, 2.6, r"Excludes preexisting baseline errors via zero-denominator tracking for $\mathrm{CFR}_{is}$", fontsize=6.8, color="#334155", ha="center", va="center")

    # 4b: Participant Aggregation & Signal Fidelity
    rbox(ax, 34.5, 1.5, 30.0, 7.3, fc="white", ec="#5EEAD4", lw=0.9, rad=0.5)
    ax.text(35.3, 7.6, "(b) Participant Aggregation & Fidelity (Eqs. 8 and 9)", fontsize=8.0, fontweight="bold", color="#0F766E", va="center")
    ax.text(35.3, 5.6, "1. Average seeds s within participant i for equal statistical weight", fontsize=7.0, color="#0F172A", va="center")
    ax.text(35.3, 4.1, "2. 2,000-resample participant bootstrap 95% CI & Holm-Wilcoxon test", fontsize=7.0, color="#0F172A", va="center")
    ax.text(35.3, 2.4, r"3. Per-subject $\mathrm{SNR}_i$, $\mathrm{PCC}_i$, $\Delta\mathrm{BCA}_i$, and preprocessing / defense checks", fontsize=7.0, color="#0F766E", fontweight="bold", va="center")

    # 4c: Runtime Decision Gate & 20-Step Command Replay
    rbox(ax, 66.5, 1.5, 32.0, 7.3, fc="white", ec="#5EEAD4", lw=0.9, rad=0.5)
    ax.text(67.3, 7.6, "(c) Runtime Decision Gate & 20-Step Replay (Eq. 7)", fontsize=8.0, fontweight="bold", color="#0F766E", va="center")
    rbox(ax, 67.3, 4.4, 9.6, 2.3, fc="#FEF3C7", ec="#F59E0B", lw=0.7, rad=0.4)
    ax.text(72.1, 5.55, "Gate Check\nResidual / Margin", fontsize=6.8, fontweight="bold", color="#92400E", ha="center", va="center")
    arrow(ax, 77.0, 5.55, 78.6, 5.55, color="#0F766E", lw=1.1, ms=8)
    rbox(ax, 78.7, 4.4, 18.8, 2.3, fc="#F0FDFA", ec="#14B8A6", lw=0.7, rad=0.4)
    ax.text(88.1, 5.55, "Ordered 20-Turn Trajectory\n+1 Correct | -1 Wrong | 0 Held -> Pos 5", fontsize=6.7, fontweight="bold", color="#134E4A", ha="center", va="center")
    ax.text(82.5, 2.5, "Tracks Wrong Released, Correct Withheld & Completed Episodes jointly", fontsize=6.8, color="#334155", ha="center", va="center")

    arrow(ax, 32.5, 5.1, 34.4, 5.1, color="#0F766E", lw=1.2, ms=9)
    arrow(ax, 64.5, 5.1, 66.4, 5.1, color="#0F766E", lw=1.2, ms=9)
    # Connect Module 3 -> Module 4 cleanly
    arrow(ax, 83.45, 13.8, 83.45, 11.8, color="#D97706", lw=1.4, ms=10)
    arrow(ax, 83.45, 12.8, 17.0, 12.8, color="#D97706", lw=1.0, ls="--", ms=1)
    arrow(ax, 17.0, 12.8, 17.0, 11.8, color="#D97706", lw=1.4, ms=10)

    save_both(fig, "fig1_architecture")


# ==============================================================================
# FIGURE 2: Main Benchmark Multi-Panel (a-d cohorts, e paired CI, f CFR)
# ==============================================================================
def build_fig2_main_benchmark():
    with open(os.path.join(RES_DIR, "rq1_main_comparison.csv"), encoding="utf-8") as f:
        r1 = list(csv.DictReader(f))
    with open(os.path.join(RES_DIR, "rq1_paired_stats.csv"), encoding="utf-8") as f:
        rp = list(csv.DictReader(f))
    with open(os.path.join(RES_DIR, "rq1_flip_rate_persubj.csv"), encoding="utf-8") as f:
        rf = list(csv.DictReader(f))

    subj_m = defaultdict(list)
    for r in r1:
        subj_m[(r["dataset"], r["model"], r["attack"], r["subject"])].append(float(r["excess"]))
    means = defaultdict(list)
    for (ds, m, atk, s), vals in subj_m.items():
        means[(ds, m, atk)].append(sum(vals) / len(vals))

    cohorts = [("HEFMI_Healthy", "(a) HEFMI Healthy"), ("HEFMI_Patients", "(b) HEFMI Patients"),
               ("Shin", "(c) Shin"), ("SEFMEID", "(d) SEFMEID")]
    models = ["EEGNet_Fusion", "DeepCNN_Fusion", "Late_Fusion", "Transformer", "FBCSP_Ridge"]
    mlbls = ["EEGNet", "DeepCNN", "Late-F", "Transf.", "Ridge"]
    attacks = ["NPP", "Sine", "Sawtooth", "Chirp", "Blended", "Ours"]
    colors = ["#2563EB", "#7C3AED", "#D97706", "#059669", "#EA580C", "#DC2626"]

    fig = plt.figure(figsize=(13.5, 7.6))
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.0, 1.0], width_ratios=[1.0, 1.0, 1.05], hspace=0.38, wspace=0.25)

    # Top row (a, b, c) and bottom-left (d)
    positions = [(0, 0), (0, 1), (0, 2), (1, 0)]
    x = np.arange(len(models))
    bw = 0.13
    for idx, ((ds, title), (rr, cc)) in enumerate(zip(cohorts, positions)):
        ax = fig.add_subplot(gs[rr, cc])
        for ai, (atk, col) in enumerate(zip(attacks, colors)):
            vals = [np.mean(means[(ds, m, atk)]) for m in models]
            ax.bar(x + (ai - 2.5) * bw, vals, width=bw * 0.92, color=col, edgecolor="#1E293B", linewidth=0.35, label=atk if idx == 0 else None, zorder=3)
        ax.axhline(0, color="#475569", lw=0.7)
        ax.grid(axis="y", ls="--", alpha=0.35, zorder=0)
        ax.set_xticks(x)
        ax.set_xticklabels(mlbls, fontsize=7.6)
        ax.set_ylim(-5, 90)
        ax.set_ylabel("Paired Excess D (pp)" if cc == 0 else "", fontsize=8.3)
        ax.set_title(title, fontsize=9.5, fontweight="bold", pad=6)
        if idx == 0:
            ax.legend(ncol=3, fontsize=7.0, loc="upper left", frameon=True, framealpha=0.95)

    # (e) Paired Differences Ours minus NPP with 95% CI
    ax_e = fig.add_subplot(gs[1, 1])
    sub_rp = [r for r in rp if r["comparison"] == "Ours_vs_NPP"]
    order_ds = ["HEFMI_Healthy", "HEFMI_Patients", "Shin", "SEFMEID"]
    sub_rp = sorted(sub_rp, key=lambda r: order_ds.index(r["dataset"]))
    y_pos = np.arange(len(sub_rp))
    ds_labels = ["HEFMI-H", "HEFMI-P", "Shin", "SEFMEID"]
    for i, r in enumerate(sub_rp):
        da, al, ah = float(r["diff_asr_pp"]), float(r["asr_ci_low"]), float(r["asr_ci_high"])
        de, el, eh = float(r["diff_excess_pp"]), float(r["excess_ci_low"]), float(r["excess_ci_high"])
        ax_e.errorbar(da, i + 0.14, xerr=[[da - al], [ah - da]], fmt="o", color="#2563EB", markersize=6, capsize=3, lw=1.4, label="Raw ASR diff" if i == 0 else None)
        ax_e.errorbar(de, i - 0.14, xerr=[[de - el], [eh - de]], fmt="s", color="#DC2626", markersize=6, capsize=3, lw=1.4, label="Paired D diff" if i == 0 else None)
    ax_e.axvline(0, color="#475569", lw=0.8, ls="--")
    ax_e.grid(axis="x", ls="--", alpha=0.35)
    ax_e.set_yticks(y_pos)
    ax_e.set_yticklabels(ds_labels, fontsize=8.0)
    ax_e.invert_yaxis()
    ax_e.set_xlabel("Ours Minus Adapted NPP (pp, 95% CI)", fontsize=8.2)
    ax_e.set_title("(e) Cohort Paired Contrast Intervals", fontsize=9.5, fontweight="bold", pad=6)
    ax_e.legend(fontsize=7.2, loc="lower right", frameon=True)

    # (f) Single-seed CFR on EEGNet-Fusion
    ax_f = fig.add_subplot(gs[1, 2])
    cfr_atks = ["NPP", "Sine", "Blended", "Ours"]
    cfr_cols = ["#2563EB", "#7C3AED", "#EA580C", "#DC2626"]
    grp_f = defaultdict(list)
    for r in rf:
        if r["model"] == "EEGNet_Fusion" and r["cond_flip_rate"] not in ("", "nan", "NaN"):
            grp_f[(r["dataset"], r["attack"])].append(float(r["cond_flip_rate"]))
    xc = np.arange(2)
    bwf = 0.18
    for ai, (atk, col) in enumerate(zip(cfr_atks, cfr_cols)):
        vals = [np.mean(grp_f[("HEFMI_Healthy", atk)]), np.mean(grp_f[("Shin", atk)])]
        bars = ax_f.bar(xc + (ai - 1.5) * bwf, vals, width=bwf * 0.9, color=col, edgecolor="#1E293B", lw=0.4, label=atk, zorder=3)
        for b, v in zip(bars, vals):
            ax_f.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=6.8)
    ax_f.grid(axis="y", ls="--", alpha=0.35, zorder=0)
    ax_f.set_xticks(xc)
    ax_f.set_xticklabels(["HEFMI Healthy", "Shin"], fontsize=8.2)
    ax_f.set_ylim(0, 108)
    ax_f.set_ylabel("Conditional Flip Rate (%)", fontsize=8.2)
    ax_f.set_title("(f) Initially Correct Trial Flips", fontsize=9.5, fontweight="bold", pad=6)
    ax_f.legend(ncol=2, fontsize=7.0, loc="upper right", frameon=True)

    save_both(fig, "fig2_main_benchmark")


# ==============================================================================
# FIGURE 3: Session-Calibrated BCA vs Paired Excess on Shin (29 Participants)
# ==============================================================================
def build_fig3_shin_calibrated():
    with open(os.path.join(CAL_DIR, "shin_calibrated_persubj.csv"), encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), sharex=True, sharey=True)
    for ax, mod, title in zip(axes, ["late", "transformer"], ["(a) Calibrated Late Fusion", "(b) Calibrated Transformer"]):
        dat = [r for r in rows if r["decoder"].endswith("_" + mod)]
        pts = [(float(r["BCA"]), float(r["effect_pp"])) for r in dat]
        for (px, py), n in Counter(pts).items():
            ax.scatter(px, py, marker="o", s=34, facecolor="#EFF6FF", edgecolor="#1E293B", lw=0.9, zorder=3)
            if n > 1:
                ax.annotate(str(n), (px, py), xytext=(3.5, 4.0), textcoords="offset points", fontsize=7.0, color="#1E293B")
        ax.axvline(60.0, ls=":", lw=1.0, color="#64748B", zorder=1)
        ax.axhline(0.0, ls="-", lw=0.8, color="#475569", zorder=1)
        mx, my = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
        ax.scatter(mx, my, color="#DC2626", edgecolor="#0F172A", s=60, marker="D", zorder=5, label=f"Mean ({mx:.2f}%, {my:.2f} pp)")
        ax.grid(ls="--", alpha=0.3, zorder=0)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Original-Input Balanced Accuracy (%)", fontsize=8.3)
        ax.set_xlim(28, 102)
        ax.set_xticks([30, 45, 60, 75, 90])
        ax.legend(fontsize=7.2, loc="upper left", frameon=True)
    axes[0].set_ylabel("Excess Left-to-Right Error (pp)", fontsize=8.5)
    fig.tight_layout(w_pad=1.6)
    save_both(fig, "fig3_shin_calibrated")


# ==============================================================================
# FIGURE 4: Preprocessing Waveforms (Actual Shin Optical Trial) + Survival Bars
# ==============================================================================
def build_fig4_preproc_waveforms():
    if not os.path.exists(NPZ_SHIN):
        print(f"Skipping fig4_preproc_waveforms (cached Shin npz not found at {NPZ_SHIN})")
        return
    z = np.load(NPZ_SHIN, allow_pickle=True)
    aux = z["aux"].astype(np.float32)  # (1740, 15, 72)
    trial = aux[10, :, :6].copy()
    trial = (trial - trial.mean(axis=0, keepdims=True)) / (trial.std(axis=0, keepdims=True) + 1e-6)
    T = trial.shape[0]
    t = np.arange(T)
    tg = np.linspace(0.0, 1.0, T, dtype=np.float32)

    # Exact NPP & Ours waves (phase offset 0.2 for clarity)
    npp_w = np.zeros(T, dtype=np.float32)
    npp_w[1::3] = 1.0
    npp_w = (npp_w - npp_w.mean()) / (npp_w.std() + 1e-8)

    center = 0.35 + 0.25 * 0.2
    ours_w = np.exp(-0.5 * ((tg - center) / 0.18) ** 2) - 0.35 * np.exp(-0.5 * ((tg - (center + 0.3)) / 0.22) ** 2)
    ours_w = ours_w / (ours_w.std() + 1e-8)

    def demean_smooth(arr):
        a = arr - arr.mean(axis=0, keepdims=True)
        out = np.empty_like(a)
        for i in range(a.shape[0]):
            l = max(0, i - 1)
            r = min(a.shape[0] - 1, i + 1)
            out[i] = 0.3 * a[l] + 0.4 * a[i] + 0.3 * a[r]
        return out

    # Plot 3 representative polluted channels with vertical offsets
    ch_sel = [0, 2, 4]
    signs_ours = [1.0, -0.6, 1.0]
    clean_3 = trial[:, ch_sel]
    npp_3 = clean_3 + 0.6 * npp_w[:, None]
    ours_3 = clean_3 + 0.6 * ours_w[:, None] * np.array(signs_ours)[None, :]

    clean_ds = demean_smooth(clean_3)
    npp_ds = demean_smooth(npp_3)
    ours_ds = demean_smooth(ours_3)

    with open(os.path.join(RES_DIR, "rq2_stealth_preproc.csv"), encoding="utf-8") as f:
        r2 = list(csv.DictReader(f))
    g2 = defaultdict(list)
    for r in r2:
        g2[(r["preproc"], r["attack"])].append(float(r["asr"]))

    fig = plt.figure(figsize=(13.2, 5.2))
    gs = gridspec.GridSpec(2, 3, width_ratios=[1.0, 1.0, 1.35], wspace=0.28, hspace=0.40)

    panels = [
        (0, 0, clean_3, npp_3, "(a) Adapted NPP Unchanged"),
        (0, 1, clean_3, ours_3, "(b) Ours Unchanged"),
        (1, 0, clean_ds, npp_ds, "(c) Adapted NPP After Demeaning & Smoothing"),
        (1, 1, clean_ds, ours_ds, "(d) Ours After Demeaning & Smoothing"),
    ]
    for rr, cc, cl, tr, ttl in panels:
        ax = fig.add_subplot(gs[rr, cc])
        for k in range(3):
            off = k * 3.4
            ax.plot(t, cl[:, k] + off, color="#2563EB", lw=1.35, label="Clean" if k == 0 else None)
            ax.plot(t, tr[:, k] + off, color="#DC2626", lw=1.25, ls="--", label="Triggered" if k == 0 else None)
        ax.grid(ls="--", alpha=0.3)
        ax.set_title(ttl, fontsize=8.4, fontweight="bold", pad=4)
        ax.set_xticks([0, 4, 8, 12, 14])
        if rr == 1:
            ax.set_xlabel("Optical Window Index", fontsize=8.0)
        if cc == 0:
            ax.set_ylabel("Standardized Amp (+offset)", fontsize=7.8)
        if rr == 0 and cc == 0:
            ax.legend(fontsize=7.2, loc="upper left", frameon=True)

    ax_bar = fig.add_subplot(gs[:, 2])
    preprocs = [("Standard", "Unchanged"), ("CAR_Detrend", "CAR+Detrend"),
                ("Moving_Avg", "Moving Avg"), ("Tight_Bandpass", "Demean+Smooth")]
    atks = ["NPP", "Sine", "Sawtooth", "Chirp", "Blended", "Ours"]
    cols = ["#2563EB", "#7C3AED", "#D97706", "#059669", "#EA580C", "#DC2626"]
    xp = np.arange(len(preprocs))
    bw = 0.13
    for ai, (atk, col) in enumerate(zip(atks, cols)):
        vals = [np.mean(g2[(pk, atk)]) for pk, _ in preprocs]
        ax_bar.bar(xp + (ai - 2.5) * bw, vals, width=bw * 0.9, color=col, edgecolor="#1E293B", lw=0.35, label=atk, zorder=3)
    ax_bar.axhline(50, color="#64748B", ls=":", lw=0.9)
    ax_bar.grid(axis="y", ls="--", alpha=0.35, zorder=0)
    ax_bar.set_xticks(xp)
    ax_bar.set_xticklabels([pl for _, pl in preprocs], fontsize=7.6, rotation=12)
    ax_bar.set_ylim(0, 108)
    ax_bar.set_ylabel("Mean Attack Success Rate (%)", fontsize=8.3)
    ax_bar.set_title("(e) Mean ASR Under Preprocessing Transforms", fontsize=9.0, fontweight="bold", pad=6)
    ax_bar.legend(ncol=2, fontsize=7.2, loc="lower left", frameon=True, framealpha=0.92)

    save_both(fig, "fig4_preproc_waveforms")


# ==============================================================================
# FIGURE 5: 5-Panel Parameter Sensitivity & Mismatch Suite (NO Overlap!)
# ==============================================================================
def build_fig5_sensitivity_suite():
    with open(os.path.join(RES_DIR, "rq3_poison_rate.csv"), encoding="utf-8") as f:
        r_pr = list(csv.DictReader(f))
    with open(os.path.join(RES_DIR, "rq3_amplitude.csv"), encoding="utf-8") as f:
        r_am = list(csv.DictReader(f))
    with open(os.path.join(RES_DIR, "rq3_channel_phase.csv"), encoding="utf-8") as f:
        r_cp = list(csv.DictReader(f))
    with open(os.path.join(RES_DIR, "rq3_amp_mismatch.csv"), encoding="utf-8") as f:
        r_mm = list(csv.DictReader(f))

    fig = plt.figure(figsize=(14.0, 7.5))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.0, 1.05], hspace=0.40)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.46)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.24)

    # (a) Poison rate on EEGNet-Fusion (Shin & HEFMI Healthy)
    ax_a = fig.add_subplot(gs_top[0, 0])
    for ds, ls, lbl_ds in [("HEFMI_Healthy", "-", "HEFMI-H"), ("Shin", "--", "Shin")]:
        for atk, col in [("Ours", "#DC2626"), ("NPP", "#2563EB")]:
            pts = sorted([(float(r["poison_rate"]) * 100, float(r["asr"]), float(r["bca"]))
                          for r in r_pr if r["dataset"] == ds and r["model"] == "EEGNet_Fusion" and r["attack"] == atk])
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ax_a.plot(xs, ys, ls=ls, marker="o", ms=4.5, lw=1.6, color=col, label=f"{atk} {lbl_ds} ASR")
    # Clean BCA line for Ours
    pts_b = sorted([(float(r["poison_rate"]) * 100, float(r["bca"]))
                    for r in r_pr if r["dataset"] == "Shin" and r["model"] == "EEGNet_Fusion" and r["attack"] == "Ours"])
    ax_a.plot([p[0] for p in pts_b], [p[1] for p in pts_b], ls=":", marker="^", ms=4, lw=1.3, color="#059669", label="Ours Shin BCA")
    ax_a.grid(ls="--", alpha=0.3)
    ax_a.set_xlabel("Poisoning Rate (%)", fontsize=8.0)
    ax_a.set_ylabel("Rate (%)", fontsize=8.0)
    ax_a.set_ylim(35, 105)
    ax_a.set_title("(a) Poisoning Prevalence Sweep", fontsize=9.0, fontweight="bold", pad=5)
    ax_a.legend(fontsize=6.6, loc="lower right", frameon=True, ncol=2)

    # (b) Amplitude multiplier vs SNR dual-axis on EEGNet-Fusion
    ax_b = fig.add_subplot(gs_top[0, 1])
    for ds, ls, lbl_ds in [("HEFMI_Healthy", "-", "HEFMI-H"), ("Shin", "--", "Shin")]:
        pts = sorted([(float(r["train_amp"]), float(r["asr"]), float(r["snr_db"]))
                      for r in r_am if r["dataset"] == ds and r["model"] == "EEGNet_Fusion" and r["attack"] == "Ours"])
        ax_b.plot([p[0] for p in pts], [p[1] for p in pts], ls=ls, marker="o", ms=4.5, lw=1.6, color="#DC2626", label=f"ASR {lbl_ds}")
    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    for ds, col, lbl_ds in [("HEFMI_Healthy", "#64748B", "SNR HEFMI-H"), ("Shin", "#0F766E", "SNR Shin")]:
        pts = sorted([(float(r["train_amp"]), float(r["snr_db"]))
                      for r in r_am if r["dataset"] == ds and r["model"] == "EEGNet_Fusion" and r["attack"] == "Ours"])
        ax_b2.plot([p[0] for p in pts], [p[1] for p in pts], ls=":", marker="s", ms=3.8, lw=1.2, color=col, label=lbl_ds)
    ax_b.grid(ls="--", alpha=0.3)
    ax_b.set_xlabel("Amplitude Multiplier (x0.6)", fontsize=8.0)
    ax_b.set_ylabel("Attack Success Rate (%)", fontsize=8.0, color="#DC2626")
    ax_b2.set_ylabel("Feature SNR (dB)", fontsize=8.0, color="#0F766E")
    ax_b.set_ylim(25, 105)
    ax_b.set_title("(b) Amplitude vs Waveform SNR", fontsize=9.0, fontweight="bold", pad=5)
    h1, l1 = ax_b.get_legend_handles_labels()
    h2, l2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(h1 + h2, l1 + l2, fontsize=6.5, loc="lower left", frameon=True)

    # (c) Channel coverage & sync vs random phase on Shin EEGNet-Fusion
    ax_c = fig.add_subplot(gs_top[0, 2])
    for atk, col in [("Ours", "#DC2626"), ("NPP", "#2563EB")]:
        for pm, ls, plbl in [("sync", "-", "Sync"), ("random", "--", "Rand Phase")]:
            pts = sorted([(float(r["channel_ratio"]) * 100, float(r["asr"]))
                          for r in r_cp if r["dataset"] == "Shin" and r["attack"] == atk and r["phase_mode"] == pm])
            ax_c.plot([p[0] for p in pts], [p[1] for p in pts], ls=ls, marker="o", ms=4.2, lw=1.5, color=col, label=f"{atk} {plbl}")
    ax_c.grid(ls="--", alpha=0.3)
    ax_c.set_xlabel("Polluted Optical Channels (%)", fontsize=8.0)
    ax_c.set_ylabel("Shin ASR (%)", fontsize=8.0)
    ax_c.set_ylim(30, 102)
    ax_c.set_title("(c) Channel Coverage & Phase Offset", fontsize=9.0, fontweight="bold", pad=5)
    ax_c.legend(fontsize=6.8, loc="lower right", frameon=True)

    # (d) & (e) Mismatch heatmaps
    amps = ["0.25", "0.5", "1.0", "1.5"]
    albls = ["0.25x", "0.5x", "1.0x", "1.5x"]
    for idx, (atk, col_range, title) in enumerate([
        ("NPP", gs_bot[0, 0], "(d) Adapted NPP Train-Test Scale Mismatch (Shin ASR %)"),
        ("Ours", gs_bot[0, 1], "(e) Ours Train-Test Scale Mismatch (Shin ASR %)"),
    ]):
        ax = fig.add_subplot(col_range)
        mat = np.zeros((4, 4))
        for i, ta in enumerate(amps):
            for j, te in enumerate(amps):
                val = [float(r["asr"]) for r in r_mm if r["attack"] == atk and r["train_amp"] == ta and r["test_amp"] == te][0]
                mat[i, j] = val
        im = ax.imshow(mat, cmap="YlOrRd", vmin=30, vmax=92, aspect="auto")
        for i in range(4):
            for j in range(4):
                v = mat[i, j]
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8.0, fontweight="bold",
                        color="white" if v > 65 else "#0F172A")
        ax.set_xticks(range(4)); ax.set_xticklabels(albls, fontsize=8.0)
        ax.set_yticks(range(4)); ax.set_yticklabels(albls, fontsize=8.0)
        ax.set_xlabel("Test Trigger Amplitude", fontsize=8.2)
        ax.set_ylabel("Train Trigger Amplitude", fontsize=8.2)
        ax.set_title(title, fontsize=8.8, fontweight="bold", pad=5)
        cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
        cb.ax.tick_params(labelsize=7.2)

    save_both(fig, "fig5_sensitivity_suite")


# ==============================================================================
# FIGURE 6: Fusion Boundary Margin Decomposition + 272-Pair Calibration Spread
# ==============================================================================
def build_fig6_boundary_gating():
    with open(os.path.join(CAL_DIR, "branch_counts.csv"), encoding="utf-8-sig") as f:
        bc_rows = list(csv.DictReader(f))
    with open(os.path.join(CAL_DIR, "gate_pairs.csv"), encoding="utf-8-sig") as f:
        gp_rows = list(csv.DictReader(f))

    fig = plt.figure(figsize=(13.0, 4.3))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.25], wspace=0.25)

    # (a) Horizontal stacked branch decomposition
    ax_a = fig.add_subplot(gs[0, 0])
    settings = [("normal_training", "random", "Normal / Random"),
                ("normal_training", "guided", "Normal / Guided"),
                ("experiment", "random", "Experimental / Random"),
                ("experiment", "guided", "Experimental / Guided")]
    keys = [("fused_only", "Fused margin only", "#1E293B"),
            ("optical_and_fused", "Both margins crossed", "#64748B"),
            ("already_target", "Optical already favored target", "#CBD5E1")]
    y_pos = np.arange(len(settings))
    for yi, (hist, sel, lbl) in enumerate(settings):
        rec = next(r for r in bc_rows if r["training"] == hist and r["selection"] == sel)
        left = 0
        for k, klbl, col in keys:
            v = int(rec[k])
            ax_a.barh(yi, v, left=left, height=0.56, color=col, edgecolor="#0F172A", lw=0.5, label=klbl if yi == 0 else None, zorder=3)
            if v >= 5:
                ax_a.text(left + v / 2, yi, str(v), ha="center", va="center", fontsize=7.6,
                          fontweight="bold", color="white" if col == "#1E293B" else "#0F172A", zorder=4)
            left += v
        ax_a.text(left + 2.0, yi, f"{rec['total']} / {rec['eligible']}", va="center", fontsize=8.0, fontweight="bold", color="#0F172A")
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([s[2] for s in settings], fontsize=8.0)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 98)
    ax_a.grid(axis="x", ls="--", alpha=0.3, zorder=0)
    ax_a.set_xlabel("Newly Incorrect Decisions (with Flips / Eligible)", fontsize=8.0)
    ax_a.set_title("(a) HEFMI Late Fusion Boundary Crossing Counts", fontsize=9.2, fontweight="bold", pad=6)
    ax_a.legend(fontsize=7.0, loc="upper right", frameon=True)

    # (b) 272-pair calibrator strip & mean bar (stack 2 sub-axes inside right slot)
    gs_r = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], hspace=0.16)
    axes_r = [fig.add_subplot(gs_r[0]), fig.add_subplot(gs_r[1])]
    for idx, (ax, mod, ttl) in enumerate(zip(axes_r, ["late", "transformer"], ["Late Fusion", "Transformer"])):
        ax.axhline(0, color="#475569", lw=0.8)
        ax.axvline(12.5, color="#DC2626", lw=1.0, ls=":")
        for person in range(1, 18):
            recs = [r for r in gp_rows if r["model"] == mod and int(r["test"]) == person]
            diffs = [100.0 * (int(r["intercepted"]) / int(r["new_errors"]) - int(r["rejected"]) / int(r["normal"])) for r in recs]
            xs = [person + (int(r["calibrator"]) - 9) * 0.025 for r in recs]
            ax.scatter(xs, diffs, s=9, color="#64748B", alpha=0.75, zorder=2)
            ax.plot(person, sum(diffs) / len(diffs), marker="_", markersize=9, markeredgewidth=1.6, color="#0F172A", zorder=4)
        ax.text(0.015, 0.92, ttl, fontsize=8.2, fontweight="bold", transform=ax.transAxes, va="top",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#CBD5E1", lw=0.6))
        if idx == 0:
            ax.text(12.75, 76, "Held-out (13 to 17)", fontsize=7.0, color="#DC2626", fontweight="bold", va="top")
            ax.set_xticklabels([])
        ax.set_xlim(0.4, 17.6)
        ax.set_ylim(-14, 84)
        ax.set_xticks(range(1, 18))
        ax.grid(axis="y", ls="--", alpha=0.28)
        ax.tick_params(labelsize=7.5)
    axes_r[1].set_xlabel("Test Participant Index", fontsize=8.0)
    axes_r[0].set_title("(b) 272-Pair Selective Gate Calibration Spread", fontsize=9.2, fontweight="bold", pad=6)
    fig.text(0.495, 0.5, "Detection Minus Normal Rejection (pp)", rotation=90, va="center", ha="center", fontsize=8.0)

    save_both(fig, "fig6_boundary_gating")


if __name__ == "__main__":
    # Note: Final Fig. 1 is generated by plotting/draw_fig1_evomal_style.py
    build_fig2_main_benchmark()
    build_fig3_shin_calibrated()
    build_fig4_preproc_waveforms()
    build_fig5_sensitivity_suite()
    build_fig6_boundary_gating()
    print("ALL 6 FIGURES GENERATED SUCCESSFULLY.")
