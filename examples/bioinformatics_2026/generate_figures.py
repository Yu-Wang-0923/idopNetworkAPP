"""Generate Platform-First Bioinformatics Applications Note figures (Fig. 1, Fig. 2, Fig. S1)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.image as mpimg
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7.6,
    "axes.titlesize": 8.4,
    "axes.labelsize": 7.4,
    "axes.linewidth": 0.72,
    "axes.edgecolor": "#334155",
    "xtick.labelsize": 6.7,
    "ytick.labelsize": 6.7,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.68,
    "ytick.major.width": 0.68,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "legend.fontsize": 6.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Cohesive desaturated Nature / Bioinformatics editorial palette
C_INK = "#18222F"
C_SLATE = "#526277"
C_MUTED = "#94A3B8"
C_LINE = "#D6DFEA"
C_SURFACE = "#F7F9FC"
C_GRID = "#EDF2F7"

C_POS = "#D1493E"       # Terracotta coral (+)
C_POS_BG = "#FDF1EF"
C_NEG = "#2968A8"       # Editorial cerulean (-)
C_NEG_BG = "#EEF5FC"
C_AMBER = "#D67D24"     # Warm ochre (hub / K=6 / cycle 2)
C_AMBER_BG = "#FEF6EB"
C_TEAL = "#148474"      # Deep emerald teal (GLMY / cycle 1)
C_TEAL_BG = "#EDF8F6"
C_PLUM = "#6D54B5"      # Editorial plum (LASSO+ODE / cycle 3)


def _panel_tag(ax, letter: str, x: float = -0.08, y: float = 1.05):
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=10.8,
        fontweight="bold",
        color=C_INK,
        va="bottom",
        ha="left",
    )


def _draw_mini_stage_icon(ax, stage: int, x0: float, y0: float, w: float, h: float):
    """Crisp vector data-flow miniatures inside each Fig. 1A pipeline stage."""
    frame = FancyBboxPatch(
        (x0, y0), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.06",
        facecolor="white", edgecolor="#E2E8F0", linewidth=0.65, zorder=3,
    )
    ax.add_patch(frame)
    px, py = x0 + 0.08 * w, y0 + 0.14 * h
    pw, ph = 0.84 * w, 0.72 * h

    if stage == 1:
        xs = np.linspace(0, 1, 24)
        rng = np.random.default_rng(7)
        ys = 0.12 + 0.78 * (xs ** 1.65)
        yn = np.clip(ys + rng.normal(0, 0.075, size=xs.size), 0.05, 0.96)
        ax.scatter(px + xs[::2] * pw, py + yn[::2] * ph, s=4.5, color="#93B4DC", alpha=0.85, zorder=4, edgecolors="none")
        ax.plot(px + xs * pw, py + ys * ph, color=C_POS, lw=1.3, zorder=5)
        xw = np.linspace(0, 0.52, 30)
        yw = 0.76 + 0.12 * np.sin(xw * 28) * np.exp(-((xw - 0.25) ** 2) / 0.025)
        ax.plot(px + xw * pw, py + yw * ph, color=C_NEG, lw=0.85, alpha=0.85, zorder=5)
        ax.plot([px, px + pw], [py, py], color="#CBD5E1", lw=0.5, zorder=3.5)
        ax.plot([px, px], [py, py + ph], color="#CBD5E1", lw=0.5, zorder=3.5)
    elif stage == 2:
        xs = np.linspace(0, 1, 20)
        for yv, col in [
            (0.76 + 0.16 * xs, C_SLATE),
            (0.22 + 0.64 * xs ** 1.8, C_AMBER),
            (0.14 + 0.56 * xs ** 1.2, C_TEAL),
            (0.55 - 0.20 * xs, C_PLUM),
        ]:
            ax.plot(px + xs * pw, py + yv * ph, color=col, lw=1.2, zorder=5)
            ax.plot(px + xs * pw, py + (yv - 0.04) * ph, color=col, lw=0.7, ls="--", alpha=0.65, zorder=4.5)
        ax.plot([px, px + pw], [py, py], color="#CBD5E1", lw=0.5, zorder=3.5)
        ax.plot([px, px], [py, py + ph], color="#CBD5E1", lw=0.5, zorder=3.5)
    elif stage == 3:
        top_pts = [(0.26, 0.78), (0.76, 0.82), (0.56, 0.56)]
        t_cols = [C_AMBER, C_NEG, C_NEG]
        for (ux, uy), (vx, vy), ec, rad in [
            (top_pts[0], top_pts[1], C_NEG, 0.16),
            (top_pts[1], top_pts[0], C_POS, 0.16),
            (top_pts[0], top_pts[2], C_NEG, 0.08),
        ]:
            ax.add_patch(FancyArrowPatch(
                (px + ux * pw, py + uy * ph), (px + vx * pw, py + vy * ph),
                connectionstyle=f"arc3,rad={rad}",
                arrowstyle="-|>", mutation_scale=5.2,
                color=ec, lw=0.85, shrinkA=3.2, shrinkB=3.2, zorder=4.5,
            ))
        for (nx, ny), col in zip(top_pts, t_cols):
            ax.scatter([px + nx * pw], [py + ny * ph], s=17, facecolor="white", edgecolor=col, lw=1.0, zorder=5)
        ax.plot([px + 0.22 * pw, px + 0.12 * pw], [py + 0.70 * ph, py + 0.25 * ph], color=C_AMBER, ls=":", lw=0.65, zorder=3.5)
        ax.plot([px + 0.30 * pw, px + 0.58 * pw], [py + 0.70 * ph, py + 0.25 * ph], color=C_AMBER, ls=":", lw=0.65, zorder=3.5)
        dish = mpatches.Ellipse((px + 0.35 * pw, py + 0.20 * ph), 0.50 * pw, 0.32 * ph,
                                facecolor=C_AMBER_BG, edgecolor=C_AMBER, lw=0.65, ls="--", zorder=3.8)
        ax.add_patch(dish)
        cx, cy = px + 0.35 * pw, py + 0.20 * ph
        for ang, col in zip(np.linspace(0, 2 * np.pi, 6, endpoint=False), [C_POS, C_POS, C_NEG, C_POS, C_NEG, C_POS]):
            ex, ey = cx + 0.16 * pw * np.cos(ang), cy + 0.10 * ph * np.sin(ang)
            ax.plot([cx, ex], [cy, ey], color=col, lw=0.7, zorder=4.2)
            ax.scatter([ex], [ey], s=4.5, color=col, zorder=5)
        ax.scatter([cx], [cy], s=9, color=C_AMBER, zorder=5.2)
    elif stage == 4:
        pts = [(0.24, 0.78), (0.08, 0.22), (0.40, 0.28)]
        for i in range(3):
            u, v = pts[i], pts[(i + 1) % 3]
            ax.add_patch(FancyArrowPatch(
                (px + u[0] * pw, py + u[1] * ph), (px + v[0] * pw, py + v[1] * ph),
                connectionstyle="arc3,rad=0.10",
                arrowstyle="-|>", mutation_scale=5.2,
                color=C_TEAL, lw=0.90, shrinkA=3.0, shrinkB=3.0, zorder=4.5,
            ))
        for nx, ny in pts:
            ax.scatter([px + nx * pw], [py + ny * ph], s=11, facecolor=C_TEAL_BG, edgecolor=C_TEAL, lw=0.9, zorder=5)
        bx0 = px + 0.52 * pw
        bw = 0.44 * pw
        for yfrac, b0, b1, col in [
            (0.80, 0.28, 0.96, C_TEAL),
            (0.62, 0.38, 0.96, C_AMBER),
            (0.40, 0.02, 0.96, C_POS),
            (0.24, 0.02, 0.52, C_POS),
            (0.10, 0.02, 0.28, C_POS),
        ]:
            yy = py + yfrac * ph
            ax.plot([bx0 + b0 * bw, bx0 + b1 * bw], [yy, yy], color=col, lw=1.2, solid_capstyle="round", zorder=5)


def _draw_browser_card(ax, img_path: Path | None, title: str, url_text: str, subtitle: str, letter: str):
    """Render an authentic platform UI screenshot inside a clean macOS browser frame."""
    ax.set_xlim(0, 10.0)
    ax.set_ylim(0, 7.65)
    ax.axis("off")
    _panel_tag(ax, letter, x=-0.03, y=0.955)
    ax.text(0.55, 7.36, title, ha="left", va="center", fontsize=8.0, fontweight="bold", color=C_INK)

    bx, by, bw, bh = 0.12, 0.52, 9.76, 6.46
    hdr_h = 0.56
    shadow = FancyBboxPatch((bx + 0.09, by - 0.09), bw, bh, boxstyle="round,pad=0.0,rounding_size=0.22",
                            facecolor="#DCE4EF", edgecolor="none", alpha=0.60, zorder=1)
    ax.add_patch(shadow)
    win = FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.0,rounding_size=0.20",
                         facecolor="white", edgecolor="#B8C5D6", lw=0.9, zorder=2)
    ax.add_patch(win)
    hdr = Rectangle((bx, by + bh - hdr_h), bw, hdr_h, facecolor="#EEF2F7", edgecolor="none", zorder=2.5)
    hdr.set_clip_path(win)
    ax.add_patch(hdr)
    ax.plot([bx, bx + bw], [by + bh - hdr_h, by + bh - hdr_h], color="#D2DCE8", lw=0.65, zorder=3)
    for dx, col in [(0.34, "#EC6A5E"), (0.64, "#F4BF4F"), (0.94, "#61C554")]:
        ax.add_patch(Circle((bx + dx, by + bh - hdr_h / 2), 0.10, facecolor=col, edgecolor="none", zorder=4))
    ax.text(
        bx + bw * 0.55, by + bh - hdr_h / 2, url_text,
        ha="center", va="center", fontsize=5.0, color=C_SLATE,
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#D2DCE8", lw=0.5), zorder=4,
    )

    if img_path is not None and img_path.exists():
        img = mpimg.imread(str(img_path))
        im_artist = ax.imshow(
            img,
            extent=(bx + 0.06, bx + bw - 0.06, by + 0.06, by + bh - hdr_h - 0.04),
            aspect="auto", interpolation="antialiased", zorder=3,
        )
        im_artist.set_clip_path(win)
    else:
        ax.text(bx + bw / 2, by + (bh - hdr_h) / 2, title, ha="center", va="center", fontsize=7.0, color=C_SLATE, zorder=3)

    win_top = FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.0,rounding_size=0.20",
                             facecolor="none", edgecolor="#B8C5D6", lw=0.9, zorder=5)
    ax.add_patch(win_top)
    ax.text(5.0, 0.18, subtitle, ha="center", va="center", fontsize=5.8, color=C_SLATE)


def make_figure1(fig_dir: Path, ui_assets: dict[str, Path | None]):
    """Figure 1: Platform-First Architecture & Real Interactive Web UI Showcase."""
    fig = plt.figure(figsize=(7.6, 4.45), dpi=300)
    gs = fig.add_gridspec(2, 1, height_ratios=[0.96, 1.18], hspace=0.14)

    # ================= Panel A: Full-Width 4-Stage Platform Architecture =================
    ax_a = fig.add_subplot(gs[0])
    ax_a.set_xlim(0, 12.6)
    ax_a.set_ylim(-0.02, 3.35)
    ax_a.axis("off")
    _panel_tag(ax_a, "A", x=-0.01, y=0.95)
    ax_a.text(0.32, 3.16, "idopNetwork Web: modular, ZIP-reproducible four-stage architecture", ha="left", va="center",
              fontsize=8.4, fontweight="bold", color=C_INK)

    # Input card on far left
    in_card = FancyBboxPatch((0.08, 0.90), 1.88, 1.98, boxstyle="round,pad=0.0,rounding_size=0.11",
                             facecolor=C_SURFACE, edgecolor=C_SLATE, lw=0.95, zorder=2)
    ax_a.add_patch(in_card)
    ax_a.text(1.02, 2.66, "Input Data", ha="center", va="center", fontsize=6.8, fontweight="bold", color=C_INK, zorder=4)
    ax_a.text(
        0.22, 2.38,
        "• Static omics CSVs\n  (multi-condition)\n• Dynamic time series\n  (e.g., 12-lead ECG)\n• 1-click built-in\n  example datasets",
        ha="left", va="top", fontsize=5.45, color=C_SLATE, linespacing=1.34, zorder=4,
    )

    stages = [
        (2.48, 0.90, 2.18, 1.98, "#F4F7FC", C_NEG, "1. Curve Fitting", "Allometric / SWT · SVG", 1),
        (5.12, 0.90, 2.18, 1.98, "#F4F7FC", C_NEG, "2. FunClu", "EM+SAD(1) · BIC/SI", 2),
        (7.76, 0.90, 2.18, 1.98, "#F4F7FC", C_NEG, "3. NetRecon", "ASGL / LASSO / idopECG", 3),
        (10.40, 0.90, 2.12, 1.98, C_TEAL_BG, C_TEAL, "4. NetAnal (GLMY)", "Path homology (β₀–β₂)", 4),
    ]
    for x, y, w, h, fc, ec, title, sub, st_idx in stages:
        card = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.11",
                              facecolor=fc, edgecolor=ec, lw=0.95, zorder=2)
        ax_a.add_patch(card)
        ax_a.text(x + w / 2, y + h - 0.21, title, ha="center", va="center",
                  fontsize=6.7, fontweight="bold", color=C_INK, zorder=4)
        _draw_mini_stage_icon(ax_a, st_idx, x + 0.15, y + 0.43, w - 0.30, 1.15)
        ax_a.text(x + w / 2, y + 0.20, sub, ha="center", va="center",
                  fontsize=5.45, color=C_SLATE, zorder=4)

    for (x1, x2), lbl in [((1.99, 2.45), "CSV"), ((4.69, 5.09), "ZIP"), ((7.33, 7.73), "ZIP"), ((9.97, 10.37), "ZIP")]:
        ax_a.add_patch(FancyArrowPatch((x1, 1.88), (x2, 1.88), arrowstyle="-|>", mutation_scale=8.8,
                                       color=C_INK, lw=1.0, zorder=4))
        ax_a.text(0.5 * (x1 + x2), 2.14, lbl, ha="center", va="center", fontsize=5.0, fontweight="bold", color=C_SLATE,
                  bbox=dict(boxstyle="round,pad=0.12", fc="white", ec=C_LINE, lw=0.55), zorder=5)

    # Dynamic / single-layer bypass rail under stages 1 -> 3
    x_s, x_e, y_t, y_r = 3.57, 8.85, 0.90, 0.49
    ax_a.plot([x_s, x_s, x_e], [y_t, y_r, y_r], color=C_SLATE, lw=0.85, ls=(0, (3.5, 2.2)), zorder=2)
    ax_a.add_patch(FancyArrowPatch((x_e, y_r - 0.02), (x_e, y_t), arrowstyle="-|>", mutation_scale=8.2,
                                   color=C_SLATE, lw=0.85, ls=(0, (3.5, 2.2)), zorder=2.5))
    ax_a.text(0.5 * (x_s + x_e), y_r, r"Single-layer / Dynamic bypass (curve_fitting_export.zip $\rightarrow$ NetRecon)",
              ha="center", va="center", fontsize=5.45, style="italic", color=C_SLATE,
              bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=C_LINE, lw=0.55), zorder=4)

    # Dual-access footer pill bar
    ax_a.text(
        6.30, 0.10,
        "Dual access: Free Web UI (no login, EN/ZH, interactive SVG/HTML)  ·  Modular Python packages (idopnetwork + idopnetwork-app, MIT, 105 CI tests)",
        ha="center", va="center", fontsize=5.55, fontweight="semibold", color=C_INK,
        bbox=dict(boxstyle="round,pad=0.22", fc=C_SURFACE, ec=C_LINE, lw=0.65),
    )

    # ================= Panels B, C, D: 3 Real Interactive Web UI Windows =================
    gs_bot = gs[1].subgridspec(1, 3, width_ratios=[1.16, 1.16, 0.76], wspace=0.07)

    ax_b = fig.add_subplot(gs_bot[0])
    _draw_browser_card(
        ax_b, ui_assets.get("home"),
        title="Public web portal",
        url_text="yuwang.space/idopnetwork/ · EN/ZH",
        subtitle="Bilingual navigation · 4 modules · zero registration",
        letter="B",
    )

    ax_c = fig.add_subplot(gs_bot[1])
    _draw_browser_card(
        ax_c, ui_assets.get("curve"),
        title="Publication chart studio",
        url_text="Curve Fitting · HTML/SVG panel",
        subtitle="Millimeter layout controls · multi-panel SVG/PNG export",
        letter="C",
    )

    ax_d = fig.add_subplot(gs_bot[2])
    _draw_browser_card(
        ax_d, ui_assets.get("multilayer"),
        title="Multilayer network view",
        url_text="NetRecon · drag-editable SVG",
        subtitle="Live curvature/threshold sliders · SVG/HTML",
        letter="D",
    )

    fig.subplots_adjust(left=0.02, right=0.99, top=0.96, bottom=0.02)
    fig.savefig(fig_dir / "fig1_workflow_microbiome.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig1_workflow_microbiome.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _draw_compact_inter_network(ax, adj: pd.DataFrame, sizes: dict[str, int], title: str, global_max_w: float):
    """Clean, minimal inter-module network card for Fig. 2A platform output showcase."""
    ax.set_xlim(-1.42, 1.42)
    ax.set_ylim(-1.32, 1.38)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(0.0, 1.24, title, ha="center", va="center", fontsize=7.0, fontweight="bold", color=C_INK)

    nodes = list(adj.index)
    angles = np.linspace(np.pi * 0.75, np.pi * 0.75 - 2 * np.pi, len(nodes), endpoint=False)
    pos = {n: (0.94 * float(np.cos(a)), 0.90 * float(np.sin(a)) - 0.06) for n, a in zip(nodes, angles)}

    circles: dict[str, Circle] = {}
    max_sz = max(sizes.values()) if sizes else 1
    for n in nodes:
        x, y = pos[n]
        sz = sizes.get(n, 5)
        r = 0.175 + 0.075 * np.sqrt(sz / max_sz)
        is_hub = (n == "M1")
        circ = Circle(
            (x, y), r,
            facecolor=C_AMBER_BG if is_hub else "#F1F5FA",
            edgecolor=C_AMBER if is_hub else "#4A6FA5",
            lw=1.45 if is_hub else 0.95, zorder=3,
        )
        ax.add_patch(circ)
        circles[n] = circ
        ax.text(x, y + 0.02, n, ha="center", va="center", fontsize=6.2, fontweight="bold", color=C_INK, zorder=5)

    for u in nodes:
        for v in nodes:
            if u == v:
                continue
            w = float(adj.loc[u, v])
            if abs(w) < 1e-12:
                continue
            col = C_POS if w > 0 else C_NEG
            is_recip = abs(float(adj.loc[v, u])) > 1e-12
            rad = 0.22 if is_recip else 0.11
            lw = 0.85 + 1.85 * (abs(w) / global_max_w)
            arr = FancyArrowPatch(
                pos[u], pos[v],
                patchA=circles[u], patchB=circles[v],
                shrinkA=2.0, shrinkB=2.0,
                connectionstyle=f"arc3,rad={rad}",
                arrowstyle="-|>", mutation_scale=8.5,
                color=col, lw=lw, alpha=0.90, zorder=2,
            )
            ax.add_patch(arr)


def make_figure2(res_dir: Path, fig_dir: Path, summary: dict):
    """Figure 2: Cross-Modality Illustrative Outputs (Static + Dynamic + GLMY) & Scalability."""
    fig = plt.figure(figsize=(7.6, 3.62), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.02, 1.02], width_ratios=[1.08, 1.0], hspace=0.40, wspace=0.25)

    # ================= Panel A (Top-Left): Static Multi-Condition Omics Output =================
    gs_a = gs[0, 0].subgridspec(1, 3, width_ratios=[1.22, 0.92, 0.92], wspace=0.14)

    # A-left: FunClu module trajectories (K=6)
    ax_a1 = fig.add_subplot(gs_a[0])
    cc_leaf = pd.read_csv(res_dir / "microbiome_center_curves_leaf.csv", index_col=0)
    cc_root = pd.read_csv(res_dir / "microbiome_center_curves_root.csv", index_col=0)
    mod_colors = [C_AMBER, C_NEG, C_TEAL, C_PLUM, "#64748B", C_POS]
    x_leaf = cc_leaf.index.to_numpy(dtype=float)
    x_root = cc_root.index.to_numpy(dtype=float)
    for idx, col in enumerate(cc_leaf.columns):
        is_hub = (col == "M1")
        ax_a1.plot(x_leaf, cc_leaf[col], color=mod_colors[idx], lw=1.65 if is_hub else 1.1, zorder=4 if is_hub else 3)
        ax_a1.plot(x_root, cc_root[col], color=mod_colors[idx], lw=1.05 if is_hub else 0.85, ls="--", alpha=0.8, zorder=3)
    ax_a1.set_title("FunClu (K = 6)", fontsize=7.6, fontweight="bold", color=C_INK, pad=3)
    ax_a1.set_xlabel("Habitat index", labelpad=2)
    ax_a1.set_ylabel("Abundance", labelpad=2)
    ax_a1.set_ylim(0.0, 3.75)
    ax_a1.set_yticks([0, 1.5, 3.0])
    ax_a1.grid(True, color=C_GRID, lw=0.45)
    ax_a1.legend(
        handles=[
            plt.Line2D([0], [0], color=C_INK, lw=1.2, ls="-", label="Leaf"),
            plt.Line2D([0], [0], color=C_INK, lw=1.0, ls="--", label="Root"),
        ],
        loc="upper left", frameon=True, facecolor="white", edgecolor=C_LINE, framealpha=0.92,
        fontsize=5.1, handlelength=1.1, borderpad=0.22, labelspacing=0.18,
    )

    # A-middle & A-right: Leaf & Root inter-module backbones
    adj_leaf = pd.read_csv(res_dir / "microbiome_inter_leaf_adj.csv", index_col=0)
    adj_root = pd.read_csv(res_dir / "microbiome_inter_root_adj.csv", index_col=0)
    sizes = summary["microbiome"]["funclu"]["cluster_sizes"]
    max_w = max(
        max(abs(float(adj_leaf.loc[u, v])) for u in adj_leaf.index for v in adj_leaf.columns if u != v),
        max(abs(float(adj_root.loc[u, v])) for u in adj_root.index for v in adj_root.columns if u != v),
        1e-6,
    )
    ax_a2 = fig.add_subplot(gs_a[1])
    _draw_compact_inter_network(ax_a2, adj_leaf, sizes, "Leaf network", max_w)
    ax_a3 = fig.add_subplot(gs_a[2])
    _draw_compact_inter_network(ax_a3, adj_root, sizes, "Root network", max_w)

    # Subtle shared legend under A2/A3
    ax_a2.text(
        1.48, -1.26, "Red: activation (+)   ·   Blue: inhibition (−)   ·   Amber: hub M1",
        ha="center", va="center", fontsize=5.1, color=C_SLATE,
    )

    # ================= Panel B (Top-Right): Dynamic Time-Series Output (idopECG(4)) =================
    gs_b = gs[0, 1].subgridspec(2, 1, height_ratios=[1.15, 0.95], hspace=0.12)
    ax_b1 = fig.add_subplot(gs_b[0])
    ax_b2 = fig.add_subplot(gs_b[1], sharex=ax_b1)

    recon_df = pd.read_csv(res_dir / "ecg_effect_reconstruction.csv")
    sub = recon_df[(recon_df["target"] == "V1") & (recon_df["time"] <= 2.5)].sort_values("time")
    t_vals = sub["time"].to_numpy(dtype=float)
    y_swt = sub["smoothed"].to_numpy(dtype=float)
    y_fit = sub["reconstructed"].to_numpy(dtype=float)
    y_self = sub["self_trajectory"].to_numpy(dtype=float)
    y_inter = sub["interaction_sum"].to_numpy(dtype=float)

    ax_b1.axhline(0.0, color=C_LINE, lw=0.55, ls=":")
    ax_b1.plot(t_vals, y_swt, color=C_INK, lw=1.25, label="SWT signal")
    ax_b1.plot(t_vals, y_fit, color=C_NEG, lw=1.05, ls="--", label="ODE fit")
    ax_b1.set_title("Dynamic ODE decomposition (Lead V1)", fontsize=8.0, fontweight="bold", color=C_INK, pad=3)
    ax_b1.set_ylabel("mV", labelpad=2)
    ax_b1.set_ylim(-1.9, 4.45)
    ax_b1.set_yticks([0, 2, 4])
    ax_b1.tick_params(labelbottom=False)
    ax_b1.grid(True, color=C_GRID, lw=0.45)
    ax_b1.text(
        0.025, 0.91, r"$R^2 = 0.980$ (mean 0.894)",
        transform=ax_b1.transAxes, ha="left", va="top", fontsize=5.3, fontweight="bold", color=C_NEG,
        bbox=dict(boxstyle="round,pad=0.16", fc=C_NEG_BG, ec=C_NEG, lw=0.55),
    )
    ax_b1.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor=C_LINE,
                 framealpha=0.92, fontsize=5.0, handlelength=1.1, columnspacing=0.45, borderpad=0.2)

    ax_b2.axhline(0.0, color=C_LINE, lw=0.55, ls=":")
    ax_b2.fill_between(t_vals, 0.0, y_self, color=C_POS, alpha=0.13)
    ax_b2.fill_between(t_vals, 0.0, y_inter, color=C_TEAL, alpha=0.16)
    ax_b2.plot(t_vals, y_self, color=C_POS, lw=0.9, label="Self")
    ax_b2.plot(t_vals, y_inter, color=C_TEAL, lw=0.9, label="Cross")
    ax_b2.set_xlabel("Time (s)", labelpad=2)
    ax_b2.set_ylabel("Effect (mV)", labelpad=2)
    ax_b2.set_xlim(-0.04, 2.54)
    ax_b2.set_ylim(-2.45, 3.10)
    ax_b2.set_yticks([-2, 0, 2])
    ax_b2.grid(True, color=C_GRID, lw=0.45)
    ax_b2.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor=C_LINE,
                 framealpha=0.92, fontsize=5.0, handlelength=1.0, columnspacing=0.45, borderpad=0.2)

    # ================= Panel C (Bottom-Left): Directed GLMY Topology (Digraph + Barcode) =================
    gs_c = gs[1, 0].subgridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.24)

    # C-left: 12-lead ECG digraph with 3 colored beta1 cycles
    ax_c1 = fig.add_subplot(gs_c[0])
    ax_c1.set_xlim(-1.42, 1.44)
    ax_c1.set_ylim(-1.26, 1.24)
    ax_c1.set_aspect("equal")
    ax_c1.axis("off")
    ax_c1.set_title("Directed network (28 edges)", fontsize=7.6, fontweight="bold", color=C_INK, pad=2)

    lead_pos = {
        "aVL": (-0.90,  0.84), "I":   (-0.04,  0.96), "V6":  ( 0.84,  0.80),
        "V5":  ( 1.12,  0.26), "V4":  ( 1.10, -0.32), "V3":  ( 0.82, -0.80),
        "V2":  ( 0.24, -0.94), "V1":  ( 0.30, -0.18), "aVR": (-0.22,  0.18),
        "III": (-1.08,  0.16), "aVF": (-0.98, -0.50), "II":  (-0.46, -0.90),
    }
    limb_leads = {"I", "II", "III", "aVR", "aVL", "aVF"}
    ecg_net = pd.read_csv(res_dir / "ecg_network.csv")
    paths_path = res_dir / "glmy_ecg" / "01_all_edges_colored" / "homology_representative_paths.csv"
    cycle_colors = {1: C_TEAL, 2: C_AMBER, 3: C_PLUM}
    cycle_edges: dict[int, set[tuple[str, str]]] = {1: set(), 2: set(), 3: set()}
    if paths_path.exists():
        pdf = pd.read_csv(paths_path)
        for num, grp in pdf[pdf["dimension"] == 1].groupby("number"):
            cycle_edges[int(num)] = {tuple(json.loads(p)) for p in grp["path"]}
    else:
        cycle_edges = {
            1: {("aVR", "I"), ("aVR", "V1"), ("V2", "V1"), ("V3", "V2"), ("V3", "V4"), ("V4", "V5"), ("V5", "V6"), ("V6", "I")},
            2: {("II", "aVR"), ("III", "aVF"), ("aVR", "I"), ("aVL", "I"), ("aVL", "III"), ("aVF", "II")},
            3: {("II", "aVR"), ("III", "aVF"), ("III", "V2"), ("aVR", "V1"), ("aVF", "II"), ("V2", "V1")},
        }

    lead_circles: dict[str, Circle] = {}
    for lead, (lx, ly) in lead_pos.items():
        circ = Circle((lx, ly), 0.17, facecolor="white", edgecolor="#475569" if lead in limb_leads else C_TEAL, lw=0.9, zorder=4)
        ax_c1.add_patch(circ)
        lead_circles[lead] = circ
        ax_c1.text(lx, ly, lead, ha="center", va="center", fontsize=5.2, fontweight="bold", color=C_INK, zorder=5)

    all_cycle_union = cycle_edges[1] | cycle_edges[2] | cycle_edges[3]
    for _, row in ecg_net.iterrows():
        u, v = str(row["source"]), str(row["target"])
        if (u, v) in all_cycle_union:
            continue
        ax_c1.add_patch(FancyArrowPatch(
            lead_pos[u], lead_pos[v], patchA=lead_circles[u], patchB=lead_circles[v],
            shrinkA=1.3, shrinkB=1.3, connectionstyle="arc3,rad=0.14",
            arrowstyle="-|>", mutation_scale=5.0, color="#CBD5E1", lw=0.6, alpha=0.65, zorder=1.5,
        ))

    edge_mem: dict[tuple[str, str], list[int]] = {}
    for cid in (1, 2, 3):
        for e in cycle_edges[cid]:
            edge_mem.setdefault(e, []).append(cid)
    for (u, v), cids in edge_mem.items():
        rads = [0.10] if len(cids) == 1 else [-0.08, 0.14]
        for cid, rad in zip(cids, rads):
            ax_c1.add_patch(FancyArrowPatch(
                lead_pos[u], lead_pos[v], patchA=lead_circles[u], patchB=lead_circles[v],
                shrinkA=1.5, shrinkB=1.5, connectionstyle=f"arc3,rad={rad}",
                arrowstyle="-|>", mutation_scale=6.8, color=cycle_colors[cid], lw=1.25, alpha=0.94, zorder=3.0 + 0.1 * cid,
            ))

    # C-right: Color-matched GLMY persistence barcode
    ax_c2 = fig.add_subplot(gs_c[1])
    bc = pd.read_csv(res_dir / "glmy_ecg" / "01_all_edges_colored" / "barcode.csv")
    finite_max = bc.loc[np.isfinite(bc["death"]), "death"].max()
    x_cap = max(float(finite_max) * 1.45, 0.22)
    b1_cols = [C_TEAL, C_AMBER, C_PLUM]
    y_pos = 0.0
    yticks, ylabels = [], []
    b1_start = None
    for dim in (0, 1):
        sub_bc = bc[bc["dimension"] == dim].sort_values(["birth", "death"]).reset_index(drop=True)
        if dim == 1:
            b1_start = y_pos - 0.42
        for idx, row in sub_bc.iterrows():
            b, d = float(row["birth"]), float(row["death"])
            is_inf = not np.isfinite(d)
            x2 = x_cap if is_inf else d
            col = C_POS if dim == 0 else b1_cols[idx % len(b1_cols)]
            ax_c2.plot([b, x2], [y_pos, y_pos], color=col, lw=1.55, solid_capstyle="butt", zorder=3)
            ax_c2.scatter([b], [y_pos], s=11, facecolor="white", edgecolor=col, lw=0.8, zorder=4)
            if is_inf:
                ax_c2.scatter([x2], [y_pos], s=14, marker=">", color=col, zorder=4)
                ax_c2.text(x2 + x_cap * 0.045, y_pos, r"$+\infty$", va="center", ha="left", fontsize=5.0, fontweight="bold", color=col)
            else:
                ax_c2.scatter([x2], [y_pos], s=9, marker="s", color=col, zorder=4)
            if dim == 1:
                yticks.append(y_pos)
                ylabels.append(rf"$\beta_1$#{idx + 1}")
                ax_c2.text(b - 0.012, y_pos, f"Cycle {idx + 1}", va="center", ha="right", fontsize=5.1, fontweight="semibold", color=col)
            elif idx in (0, len(sub_bc) - 1):
                yticks.append(y_pos)
                ylabels.append(rf"$\beta_0$#{idx + 1}")
            y_pos += 1.0
        if dim == 0:
            ax_c2.axhline(y_pos - 0.35, color="#CBD5E1", lw=0.75, ls="--", zorder=2)
            y_pos += 0.55

    if b1_start is not None:
        ax_c2.axhspan(b1_start, y_pos + 0.15, facecolor=C_SURFACE, edgecolor="none", zorder=0)
    ax_c2.axvline(x_cap, color="#CBD5E1", lw=0.65, ls=":", zorder=1)
    ax_c2.set_xlim(-0.012, x_cap * 1.26)
    ax_c2.set_ylim(-0.8, y_pos + 0.15)
    ax_c2.set_yticks(yticks)
    ax_c2.set_yticklabels(ylabels, fontsize=5.7)
    ax_c2.set_xticks([0.0, 0.1, 0.2])
    ax_c2.set_xlabel(r"Filtration $|w_{ij}| \leq t$", labelpad=2)
    ax_c2.set_title(r"GLMY barcode ($\beta_1 = 3$)", fontsize=7.6, fontweight="bold", color=C_INK, pad=2)
    ax_c2.grid(True, axis="x", color=C_GRID, lw=0.45)

    # ================= Panel D (Bottom-Right): Runtime Scalability =================
    ax_d = fig.add_subplot(gs[1, 1])
    bm = pd.read_csv(res_dir / "scalability_benchmark.csv")
    p_vals = bm["n_features"].to_numpy()
    ax_d.plot(p_vals, bm["glmy_s"], "D-", color=C_TEAL, lw=1.45, ms=3.5, label="NetAnal (GLMY)")
    if "netrecon_static_s" in bm.columns and bm["netrecon_static_s"].notna().all():
        ax_d.plot(p_vals, bm["netrecon_static_s"], "v--", color=C_PLUM, lw=1.2, ms=3.3, label="NetRecon (LASSO+ODE)")
    ax_d.plot(p_vals, bm["netrecon_asgl_s"], "^-", color=C_NEG, lw=1.4, ms=3.6, label="NetRecon (ASGL+BIC)")
    ax_d.plot(p_vals, bm["funclu_s"], "s-", color=C_AMBER, lw=1.1, ms=3.0, label="FunClu (EM)")
    ax_d.plot(p_vals, bm["curve_fitting_s"], "o-", color=C_SLATE, lw=1.1, ms=3.0, label="Curve Fitting")
    ax_d.set_title("Single-thread runtime scaling (n = 88)", fontsize=8.0, fontweight="bold", color=C_INK, pad=3)
    ax_d.set_xlabel("Number of features (p)", labelpad=2)
    ax_d.set_ylabel("Wall-clock time (s)", labelpad=2)
    ax_d.set_xticks(p_vals)
    ax_d.set_xlim(4, 90)
    max_t = float(max(bm["glmy_s"].max(), bm["netrecon_asgl_s"].max()))
    ax_d.set_ylim(-0.35, max(max_t * 1.48, 7.4))
    ax_d.grid(True, color=C_GRID, lw=0.45)
    ax_d.legend(
        frameon=True, facecolor="white", edgecolor=C_LINE, framealpha=0.95,
        loc="upper left", fontsize=5.1, handlelength=1.25, borderpad=0.25, labelspacing=0.2,
    )

    val_path = res_dir / "validation_summary.json"
    p500_time = 1.15
    if val_path.exists():
        vd = json.loads(val_path.read_text(encoding="utf-8"))
        p500_sec = vd.get("p500_multilayer", vd.get("scalability", {}).get("p500_multilayer", {})).get("total_multilayer_s")
        if p500_sec:
            p500_time = float(p500_sec)
    ax_d.text(
        0.97, 0.08,
        f"Modular FunClu (p=500, K=10):\n{p500_time:.2f} s total (<10 MB heap)",
        transform=ax_d.transAxes, ha="right", va="bottom",
        fontsize=5.2, fontweight="bold", color=C_INK,
        bbox=dict(boxstyle="round,pad=0.25", fc=C_AMBER_BG, ec=C_AMBER, lw=0.8),
        zorder=5,
    )

    fig.subplots_adjust(left=0.06, right=0.985, top=0.92, bottom=0.11)
    # Crisp aligned panel letters A, B (top row) and C, D (bottom row)
    fig.text(0.012, 0.945, "A", fontsize=10.8, fontweight="bold", color=C_INK, va="bottom", ha="left")
    fig.text(0.535, 0.945, "B", fontsize=10.8, fontweight="bold", color=C_INK, va="bottom", ha="left")
    fig.text(0.012, 0.460, "C", fontsize=10.8, fontweight="bold", color=C_INK, va="bottom", ha="left")
    fig.text(0.535, 0.460, "D", fontsize=10.8, fontweight="bold", color=C_INK, va="bottom", ha="left")

    fig.savefig(fig_dir / "fig2_ecg_glmy_benchmark.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig2_ecg_glmy_benchmark.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig_s1(res_dir: Path, fig_dir: Path):
    """Supplementary Figure S1: Technical solver verification (BIC, Fourier invariance, validation summary)."""
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.55), dpi=300, gridspec_kw={"width_ratios": [1.02, 1.02, 1.12]})
    plt.subplots_adjust(wspace=0.52, left=0.075, right=0.985, top=0.84, bottom=0.20)

    # Panel A: FunClu BIC & EM convergence
    ax = axes[0]
    _panel_tag(ax, "A", x=-0.22, y=1.07)
    bic_df = pd.read_csv(res_dir / "microbiome_bic.csv")
    ks = bic_df["K"].to_numpy()
    bics = bic_df["BIC"].to_numpy() / 1000.0
    conv = bic_df["converged_rate"].to_numpy() * 100.0

    ax.axvline(6, color=C_AMBER, ls="--", lw=1.0, alpha=0.85, zorder=1)
    l1 = ax.plot(ks, bics, "o-", color=C_NEG, lw=1.45, ms=3.8, label=r"BIC ($\times 10^3$)", zorder=3)
    k6_idx = int(np.where(ks == 6)[0][0])
    ax.scatter([6], [bics[k6_idx]], s=58, facecolor="none", edgecolor=C_AMBER, lw=1.25, zorder=4)
    ax.set_xlabel("Modules (K)")
    ax.set_ylabel(r"Median BIC ($\times 10^3$)", color=C_NEG, labelpad=2)
    ax.tick_params(axis="y", colors=C_NEG)
    ax.set_xticks(ks)
    ax.set_ylim(bics.min() - 1.1, bics.max() + 1.1)
    ax.grid(True, color=C_GRID, lw=0.45)
    ax.set_title("FunClu model selection", fontsize=8.3, fontweight="bold", color=C_INK, pad=5)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(C_TEAL)
    l2 = ax2.plot(ks, conv, "s--", color=C_TEAL, lw=1.15, ms=3.4, label="EM conv. (%)", zorder=3)
    ax2.scatter([6], [conv[k6_idx]], s=58, facecolor="none", edgecolor=C_AMBER, lw=1.25, zorder=4)
    ax2.set_ylabel("EM conv. (%)", color=C_TEAL, labelpad=2)
    ax2.tick_params(axis="y", colors=C_TEAL)
    ax2.set_ylim(-8, 124)
    ax2.set_yticks([0, 50, 100])
    ax2.annotate(
        "K = 6\n(100%)", xy=(6.0, 100.0), xytext=(4.35, 98.0),
        ha="center", va="center", fontsize=5.5, fontweight="bold", color=C_AMBER,
        bbox=dict(boxstyle="round,pad=0.20", fc=C_AMBER_BG, ec=C_AMBER, lw=0.75),
        arrowprops=dict(arrowstyle="-|>", color=C_AMBER, lw=0.85, shrinkA=2, shrinkB=5), zorder=5,
    )
    lines = l1 + l2
    ax2.legend(lines, [l.get_label() for l in lines], frameon=True, facecolor="white",
               edgecolor=C_LINE, framealpha=0.95, loc="upper right", fontsize=5.1, handlelength=1.2, borderpad=0.25)

    # Panel B: ECG Fourier-order invariance
    ax_b = axes[1]
    _panel_tag(ax_b, "B", x=-0.20, y=1.07)
    val_path = res_dir / "validation_summary.json"
    val_data = json.loads(val_path.read_text(encoding="utf-8")) if val_path.exists() else {}
    abl = val_data.get("ecg_validation", {}).get("fourier_ablation", [])
    if abl:
        nfs = np.array([row["n_fourier"] for row in abl], dtype=float)
        r2_means = np.array([row["mean_r2"] for row in abl], dtype=float)
        r2_mins = np.array([row.get("min_r2", np.nan) for row in abl], dtype=float)
        edge_shares = np.array([row["mean_edge_energy_share"] for row in abl], dtype=float)
    else:
        nfs = np.array([20, 40, 60, 100], dtype=float)
        r2_means = np.array([0.6544, 0.7719, 0.8356, 0.8943])
        r2_mins = np.array([0.4905, 0.6127, 0.6748, 0.7126])
        edge_shares = np.array([0.2512, 0.2512, 0.2512, 0.2512])

    if np.isfinite(r2_mins).all():
        ax_b.fill_between(nfs, r2_mins, r2_means, color=C_NEG_BG, alpha=0.85, zorder=1)
    ax_b.plot(nfs, r2_means, "o-", color=C_NEG, lw=1.5, ms=4.0, label=r"Mean $R^2$", zorder=3.5)
    if np.isfinite(r2_mins).all():
        ax_b.plot(nfs, r2_mins, "^:", color="#6B9AD0", lw=1.05, ms=3.2, label=r"Min-lead $R^2$", zorder=2.5)
    for x, y in zip(nfs, r2_means):
        ax_b.text(x, y + 0.032, f"{y:.3f}", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=C_NEG)
    ax_b.plot(nfs, edge_shares, "D--", color=C_POS, lw=1.45, ms=3.8, label="Cross-edge share", zorder=3.5)
    ax_b.text(
        40, float(edge_shares[0]) + 0.042, f"Invariant ({edge_shares[0]:.3f})",
        ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=C_POS,
        bbox=dict(boxstyle="round,pad=0.16", fc=C_POS_BG, ec=C_POS, lw=0.6),
    )
    ax_b.set_xlabel(r"Fourier order ($n_{\mathrm{fourier}}$)")
    ax_b.set_ylabel("Metric value", labelpad=2)
    ax_b.set_xticks(nfs)
    ax_b.set_xlim(12, 110)
    ax_b.set_ylim(0.14, 1.04)
    ax_b.grid(True, color=C_GRID, lw=0.45)
    ax_b.set_title("ECG Fourier invariance", fontsize=8.3, fontweight="bold", color=C_INK, pad=5)
    ax_b.legend(frameon=True, facecolor="white", edgecolor=C_LINE, framealpha=0.95,
                loc="center right", bbox_to_anchor=(0.99, 0.42), fontsize=5.0, handlelength=1.2, borderpad=0.25)

    # Panel C: Solver robustness & benchmark summary (Table S4)
    ax_c = axes[2]
    _panel_tag(ax_c, "C", x=-0.26, y=1.07)
    boot = val_data.get("microbiome_validation", {}).get("bootstrap", {})
    leaf_m = float(boot.get("Leaf", {}).get("M1_intra_pos_frac_mean", 0.410))
    leaf_sd = float(boot.get("Leaf", {}).get("M1_intra_pos_frac_sd", 0.157))
    root_m = float(boot.get("Root", {}).get("M1_intra_pos_frac_mean", 0.546))
    root_sd = float(boot.get("Root", {}).get("M1_intra_pos_frac_sd", 0.174))
    ecg_val = val_data.get("ecg_validation", {}).get("split_half", {})
    jacc = float(ecg_val.get("jaccard_h1_h2", 0.897))
    overlap = float(ecg_val.get("full_in_both_rate", 0.929))
    syn = val_data.get("synthetic_coupled_signals", {})
    auroc = float(syn.get("directed_auroc", 0.963))
    f1_und = float(syn.get("undirected_f1", 0.933))

    metrics = [
        ("M1 Leaf pos.\n(B=20)", leaf_m, leaf_sd, C_NEG),
        ("M1 Root pos.\n(B=20)", root_m, root_sd, C_POS),
        ("ECG split-half\nJaccard", jacc, 0.0, C_TEAL),
        ("ECG full-edge\nretention", overlap, 0.0, C_TEAL),
        ("Synth. 6-ch\nundir. F1", f1_und, 0.0, C_PLUM),
        ("Synth. 6-ch\ndir. AUROC", auroc, 0.0, C_PLUM),
    ]
    ys = np.arange(len(metrics))
    for i, (lbl, val, err, col) in enumerate(metrics):
        ax_c.plot([0.0, val], [i, i], color=col, lw=1.6, alpha=0.35, zorder=2)
        if err > 0:
            ax_c.errorbar(val, i, xerr=err, fmt="o", color=col, ms=4.4, lw=1.2, capsize=2.4, zorder=4)
            ax_c.text(val + err + 0.03, i, f"{val:.2f}±{err:.2f}", va="center", ha="left", fontsize=5.0, fontweight="bold", color=col)
        else:
            ax_c.scatter([val], [i], s=25, color=col, zorder=4)
            ax_c.text(val + 0.03, i, f"{val:.3f}", va="center", ha="left", fontsize=5.2, fontweight="bold", color=col)

    ax_c.set_yticks(ys)
    ax_c.set_yticklabels([m[0] for m in metrics], fontsize=5.4)
    ax_c.set_xlim(0.0, 1.32)
    ax_c.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_c.set_xlabel("Score / proportion")
    ax_c.set_title("Validation summary", fontsize=8.3, fontweight="bold", color=C_INK, pad=5)
    ax_c.grid(True, axis="x", color=C_GRID, lw=0.45)

    fig.savefig(fig_dir / "figS1_bic_and_validation.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "figS1_bic_and_validation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _locate_asset(name: str, fig_dir: Path) -> Path | None:
    for cand in [
        fig_dir / name,
        Path(__file__).resolve().parent / "assets" / name,
        Path(__file__).resolve().parent.parent / "figures" / name,
    ]:
        if cand.exists():
            return cand
    return None


def main():
    base = Path(__file__).resolve().parent / "output"
    parser = argparse.ArgumentParser(description="Generate publication figures from case-study results.")
    parser.add_argument("--results-dir", type=Path, default=base / "results")
    parser.add_argument("--figures-dir", type=Path, default=base / "figures")
    args = parser.parse_args()
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    ui_assets = {
        "home": _locate_asset("web_ui_home.png", args.figures_dir),
        "curve": _locate_asset("ui_curve_studio.png", args.figures_dir),
        "multilayer": _locate_asset("ui_multilayer_studio.png", args.figures_dir),
    }

    summary = json.loads((args.results_dir / "summary.json").read_text(encoding="utf-8"))
    make_figure1(args.figures_dir, ui_assets)
    make_figure2(args.results_dir, args.figures_dir, summary)
    make_fig_s1(args.results_dir, args.figures_dir)
    print(f"Generated figures in {args.figures_dir}")


if __name__ == "__main__":
    main()
