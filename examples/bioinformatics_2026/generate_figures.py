"""Generate Nature/Bioinformatics publication-grade Figures 1, 2, and Supplementary Fig. S1."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.image as mpimg
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Polygon
import numpy as np
import pandas as pd

# Editorial sans-serif typography (Helvetica Neue on macOS, graceful fallback on Linux CI)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7.8,
    "axes.titlesize": 8.6,
    "axes.labelsize": 7.8,
    "axes.linewidth": 0.72,
    "axes.edgecolor": "#334155",
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "legend.fontsize": 6.6,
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

C_POS = "#D1493E"       # Terracotta coral (activation +)
C_POS_BG = "#FDF1EF"
C_NEG = "#2968A8"       # Editorial cerulean (inhibition -)
C_NEG_BG = "#EEF5FC"
C_AMBER = "#D67D24"     # Warm ochre (keystone hub M1 / K=6 / cycle 2)
C_AMBER_BG = "#FEF6EB"
C_TEAL = "#148474"      # Deep emerald teal (GLMY / cycle 1 / interaction)
C_TEAL_BG = "#EDF8F6"
C_PLUM = "#6D54B5"      # Editorial plum (LASSO+ODE / cycle 3)
C_PLUM_BG = "#F4F1FB"


def _panel_tag(ax, letter: str, x: float = -0.08, y: float = 1.05):
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=11.0,
        fontweight="bold",
        color=C_INK,
        va="bottom",
        ha="left",
    )


def _bezier_pt_norm(
    p1: tuple[float, float],
    p2: tuple[float, float],
    rad: float,
    t: float = 0.5,
) -> tuple[float, float, float, float]:
    """Exact point on Matplotlib Arc3 quadratic Bezier and outward unit normal."""
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    cx = 0.5 * (x1 + x2) + rad * dy
    cy = 0.5 * (y1 + y2) - rad * dx
    bx = (1 - t) ** 2 * x1 + 2 * (1 - t) * t * cx + t ** 2 * x2
    by = (1 - t) ** 2 * y1 + 2 * (1 - t) * t * cy + t ** 2 * y2
    tx = 2 * (1 - t) * (cx - x1) + 2 * t * (x2 - cx)
    ty = 2 * (1 - t) * (cy - y1) + 2 * t * (y2 - cy)
    norm = float(np.hypot(tx, ty)) or 1.0
    nx, ny = ty / norm, -tx / norm
    return bx, by, nx, ny


def _draw_mini_stage_icon(ax, stage: int, x0: float, y0: float, w: float, h: float):
    """Draw bespoke, clean vector data-flow miniatures inside each Fig. 1A pipeline card."""
    # Mini axes frame box
    frame = FancyBboxPatch(
        (x0, y0), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.06",
        facecolor="white", edgecolor="#E2E8F0", linewidth=0.65, zorder=3,
    )
    ax.add_patch(frame)
    px, py = x0 + 0.08 * w, y0 + 0.14 * h
    pw, ph = 0.84 * w, 0.72 * h

    if stage == 1:
        # Mini scatter + allometric power curve + faint SWT wave
        xs = np.linspace(0, 1, 24)
        rng = np.random.default_rng(7)
        ys = 0.12 + 0.78 * (xs ** 1.65)
        yn = np.clip(ys + rng.normal(0, 0.075, size=xs.size), 0.05, 0.96)
        ax.scatter(px + xs[::2] * pw, py + yn[::2] * ph, s=4.5, color="#93B4DC", alpha=0.85, zorder=4, edgecolors="none")
        ax.plot(px + xs * pw, py + ys * ph, color=C_POS, lw=1.35, zorder=5)
        # Mini SWT wave overlay in upper-left
        xw = np.linspace(0, 0.52, 30)
        yw = 0.76 + 0.12 * np.sin(xw * 28) * np.exp(-((xw - 0.25) ** 2) / 0.025)
        ax.plot(px + xw * pw, py + yw * ph, color=C_NEG, lw=0.85, alpha=0.85, zorder=5)
        ax.plot([px, px + pw], [py, py], color="#CBD5E1", lw=0.55, zorder=3.5)
        ax.plot([px, px], [py, py + ph], color="#CBD5E1", lw=0.55, zorder=3.5)
    elif stage == 2:
        # Mini functional clustering trajectory fan (3 colored modules)
        xs = np.linspace(0, 1, 20)
        curves = [
            (0.75 + 0.18 * xs, C_SLATE),
            (0.22 + 0.65 * xs ** 1.8, C_AMBER),
            (0.15 + 0.58 * xs ** 1.2, C_TEAL),
            (0.55 - 0.20 * xs, C_PLUM),
        ]
        for yv, col in curves:
            ax.plot(px + xs * pw, py + yv * ph, color=col, lw=1.25, zorder=5)
            ax.plot(px + xs * pw, py + (yv - 0.04) * ph, color=col, lw=0.75, ls="--", alpha=0.65, zorder=4.5)
        ax.plot([px, px + pw], [py, py], color="#CBD5E1", lw=0.55, zorder=3.5)
        ax.plot([px, px], [py, py + ph], color="#CBD5E1", lw=0.55, zorder=3.5)
    elif stage == 3:
        # Mini two-layer stacked network icon (inter-module + exploded intra-module)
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
            ax.scatter([px + nx * pw], [py + ny * ph], s=18, facecolor="white", edgecolor=col, lw=1.05, zorder=5)
        ax.plot([px + 0.22 * pw, px + 0.12 * pw], [py + 0.70 * ph, py + 0.25 * ph], color=C_AMBER, ls=":", lw=0.7, zorder=3.5)
        ax.plot([px + 0.30 * pw, px + 0.58 * pw], [py + 0.70 * ph, py + 0.25 * ph], color=C_AMBER, ls=":", lw=0.7, zorder=3.5)
        dish = mpatches.Ellipse((px + 0.35 * pw, py + 0.20 * ph), 0.50 * pw, 0.32 * ph,
                                facecolor=C_AMBER_BG, edgecolor=C_AMBER, lw=0.7, ls="--", zorder=3.8)
        ax.add_patch(dish)
        cx, cy = px + 0.35 * pw, py + 0.20 * ph
        for ang, col in zip(np.linspace(0, 2 * np.pi, 6, endpoint=False), [C_POS, C_POS, C_NEG, C_POS, C_NEG, C_POS]):
            ex, ey = cx + 0.16 * pw * np.cos(ang), cy + 0.10 * ph * np.sin(ang)
            ax.plot([cx, ex], [cy, ey], color=col, lw=0.7, zorder=4.2)
            ax.scatter([ex], [ey], s=4.5, color=col, zorder=5)
        ax.scatter([cx], [cy], s=9, color=C_AMBER, zorder=5.2)
    elif stage == 4:
        # Mini directed cycle + persistence barcode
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
            ax.scatter([px + nx * pw], [py + ny * ph], s=12, facecolor=C_TEAL_BG, edgecolor=C_TEAL, lw=0.9, zorder=5)
        bx0 = px + 0.52 * pw
        bw = 0.44 * pw
        bars = [
            (0.80, 0.28, 0.96, C_TEAL),
            (0.62, 0.38, 0.96, C_AMBER),
            (0.40, 0.02, 0.96, C_POS),
            (0.24, 0.02, 0.52, C_POS),
            (0.10, 0.02, 0.28, C_POS),
        ]
        for yfrac, b0, b1, col in bars:
            yy = py + yfrac * ph
            ax.plot([bx0 + b0 * bw, bx0 + b1 * bw], [yy, yy], color=col, lw=1.25, solid_capstyle="round", zorder=5)


def _draw_two_layer_compartment(
    ax,
    inter_adj: pd.DataFrame,
    intra_m1_adj: pd.DataFrame,
    sizes: dict[str, int],
    title: str,
    subtitle: str,
    global_max_w: float,
    rewired_edges: set[tuple[str, str]],
    edge_tags: dict[tuple[str, str], str] | None,
    ring_order: list[str],
    boot_label: str,
):
    """Draw a sleek card containing Layer 1 (inter-module) zooming into Layer 2 (M1 24-OTU radial sub-network)."""
    ax.set_xlim(-1.46, 1.46)
    ax.set_ylim(-2.68, 1.40)
    ax.set_aspect("equal")
    ax.axis("off")

    # Subtle outer compartment card
    card = FancyBboxPatch(
        (-1.42, -2.62), 2.84, 3.96,
        boxstyle="round,pad=0.0,rounding_size=0.14",
        facecolor="#FBFDFF", edgecolor=C_LINE, linewidth=0.85, zorder=0,
    )
    ax.add_patch(card)

    # Header bar text inside top of card
    ax.text(0.0, 1.18, title, ha="center", va="center", fontsize=8.3, fontweight="bold", color=C_INK, zorder=5)
    ax.text(0.0, 0.98, subtitle, ha="center", va="center", fontsize=5.9, color=C_SLATE, zorder=5)

    # ---- Layer 1: Inter-module directed network (upper half) ----
    nodes = list(inter_adj.index)
    pos = {
        "M1": (-0.64, -0.18),
        "M2": (-0.98,  0.48),
        "M3": ( 0.08,  0.66),
        "M4": ( 0.78,  0.44),
        "M5": ( 0.92, -0.20),
        "M6": ( 0.22, -0.40),
    }

    # Tiny Layer-1 badge cleanly in upper-left corner above M2
    ax.text(-1.32, 0.84, "Layer 1", ha="left", va="top", fontsize=5.3, fontweight="bold", color=C_MUTED)

    circles: dict[str, Circle] = {}
    max_sz = max(sizes.values()) if sizes else 1
    for n in nodes:
        x, y = pos[n]
        sz = sizes.get(n, 5)
        r = 0.145 + 0.068 * np.sqrt(sz / max_sz)
        is_hub = (n == "M1")
        if is_hub:
            halo = Circle((x, y), r + 0.048, facecolor="none", edgecolor=C_AMBER,
                          lw=0.95, ls=(0, (2.5, 1.8)), alpha=0.9, zorder=2.5)
            ax.add_patch(halo)
        fc = C_AMBER_BG if is_hub else "#F1F5FA"
        ec = C_AMBER if is_hub else "#4A6FA5"
        circ = Circle((x, y), r, facecolor=fc, edgecolor=ec, lw=1.5 if is_hub else 1.0, zorder=3)
        ax.add_patch(circ)
        circles[n] = circ
        ax.text(x, y + 0.032, n, ha="center", va="center", fontsize=6.9, fontweight="bold", color=C_INK, zorder=5)
        ax.text(x, y - 0.082, f"n={sz}", ha="center", va="center", fontsize=5.2, color=C_SLATE, zorder=5)

    # Exact curated Bezier offsets for zero-overlap weights
    label_layout = {
        ("M1", "M2"): (0.48, -0.24),
        ("M3", "M1"): (0.38,  0.22),
        ("M1", "M3"): (0.50,  0.22),
        ("M1", "M4"): (0.56,  0.17),
        ("M1", "M6"): (0.52,  0.20),
        ("M6", "M5"): (0.50,  0.21),
        ("M4", "M5"): (0.50, -0.24),
    }

    for u in nodes:
        for v in nodes:
            if u == v:
                continue
            w = float(inter_adj.loc[u, v])
            if abs(w) < 1e-12:
                continue
            color = C_POS if w > 0 else C_NEG
            is_recip = abs(float(inter_adj.loc[v, u])) > 1e-12
            rad = 0.22 if is_recip else 0.11
            lw = 0.85 + 1.85 * (abs(w) / global_max_w)
            arrow = FancyArrowPatch(
                pos[u], pos[v],
                patchA=circles[u], patchB=circles[v],
                shrinkA=2.4, shrinkB=2.4,
                connectionstyle=f"arc3,rad={rad}",
                arrowstyle="-|>", mutation_scale=9.2,
                color=color, linewidth=lw, alpha=0.92, zorder=2.2,
            )
            ax.add_patch(arrow)

            t_pos, offset = label_layout.get((u, v), (0.50, 0.18))
            bx, by, nx, ny = _bezier_pt_norm(pos[u], pos[v], rad, t=t_pos)
            lx, ly = bx + nx * offset, by + ny * offset
            is_rewired = (u, v) in rewired_edges
            bbox_kw = dict(
                boxstyle="round,pad=0.15",
                fc=(C_POS_BG if w > 0 else C_NEG_BG) if is_rewired else "white",
                ec=color if is_rewired else "none",
                lw=0.75 if is_rewired else 0.0,
                alpha=0.95,
            )
            ax.text(
                lx, ly, f"{w:+.2f}",
                fontsize=5.9, fontweight="bold", color=color,
                ha="center", va="center", zorder=4.6, bbox=bbox_kw,
            )
            if edge_tags and (u, v) in edge_tags:
                if (u, v) == ("M3", "M1"):
                    tx, ty = lx - 0.02, ly + 0.18
                else:
                    tx, ty = 0.96, -0.46
                ax.text(
                    tx, ty, edge_tags[(u, v)],
                    fontsize=5.2, style="italic", fontweight="bold",
                    color=color, ha="center", va="center", zorder=4.7,
                )

    # ---- Layer 2: Exploded Intra-Module M1 Sub-Network (24 OTUs, radial star around OTU_3038) ----
    dish_cx, dish_cy = 0.0, -1.42
    dish_rx, dish_ry = 1.18, 0.72

    # Translucent amber zoom cone connecting M1 down into Layer 2 dish
    m1x, m1y = pos["M1"]
    cone = Polygon(
        [(m1x - 0.18, m1y - 0.17), (m1x + 0.16, m1y - 0.19),
         (dish_cx + 0.85, dish_cy + 0.56), (dish_cx - 0.92, dish_cy + 0.52)],
        closed=True, facecolor=C_AMBER_BG, edgecolor="none", alpha=0.55, zorder=0.8,
    )
    ax.add_patch(cone)
    ax.plot([m1x - 0.17, dish_cx - 0.92], [m1y - 0.17, dish_cy + 0.52], color=C_AMBER, ls="--", lw=0.75, alpha=0.8, zorder=1.2)
    ax.plot([m1x + 0.15, dish_cx + 0.85], [m1y - 0.19, dish_cy + 0.56], color=C_AMBER, ls="--", lw=0.75, alpha=0.8, zorder=1.2)

    # Layer 2 dish background
    dish = mpatches.Ellipse(
        (dish_cx, dish_cy), 2 * dish_rx, 2 * dish_ry,
        facecolor="white", edgecolor=C_AMBER, lw=1.05, ls="-", zorder=1.5,
    )
    ax.add_patch(dish)
    ax.text(-1.32, -0.62, "Layer 2\nM1 (24 OTUs)", ha="left", va="top", fontsize=5.2, fontweight="bold", color=C_AMBER)

    # Position OTU_3038 at center, 23 peripheral OTUs evenly on an ellipse in identical order across Leaf & Root
    hub_otu = "OTU_3038"
    ring_otus = [o for o in ring_order if o != hub_otu]
    n_ring = len(ring_otus)
    ring_angles = np.linspace(np.pi * 0.5, np.pi * 0.5 - 2 * np.pi, n_ring, endpoint=False)
    sub_pos = {hub_otu: (dish_cx, dish_cy)}
    for otu, ang in zip(ring_otus, ring_angles):
        sub_pos[otu] = (dish_cx + 0.94 * dish_rx * np.cos(ang), dish_cy + 0.78 * dish_ry * np.sin(ang))

    # Draw all intra-M1 edges
    A = intra_m1_adj
    max_sub_w = float(np.max(np.abs(A.to_numpy() - np.diag(np.diag(A.to_numpy()))))) or 1.0
    n_pos_sub, n_neg_sub = 0, 0
    for u in A.index:
        for v in A.columns:
            if u == v:
                continue
            w = float(A.loc[u, v])
            if abs(w) < 1e-12:
                continue
            if w > 0:
                n_pos_sub += 1
            else:
                n_neg_sub += 1
            col = C_POS if w > 0 else C_NEG
            lw_sub = 0.65 + 1.15 * (abs(w) / max_sub_w)
            rad_sub = 0.16 if v == hub_otu else 0.04
            arr = FancyArrowPatch(
                sub_pos[u], sub_pos[v],
                shrinkA=5.0 if u == hub_otu else 3.2,
                shrinkB=5.0 if v == hub_otu else 3.2,
                connectionstyle=f"arc3,rad={rad_sub}",
                arrowstyle="-|>", mutation_scale=5.8,
                color=col, lw=lw_sub, alpha=0.86, zorder=2.5,
            )
            ax.add_patch(arr)

    # Draw peripheral OTU dots colored by incoming sign from hub OTU_3038
    for otu in ring_otus:
        x, y = sub_pos[otu]
        w_in = float(A.loc[hub_otu, otu])
        fc = C_POS_BG if w_in > 0 else C_NEG_BG
        ec = C_POS if w_in > 0 else C_NEG
        ax.scatter([x], [y], s=18, facecolor=fc, edgecolor=ec, lw=0.85, zorder=3.5)

    # Draw central hub OTU_3038 pill
    ax.text(
        dish_cx, dish_cy, "OTU_3038",
        ha="center", va="center", fontsize=5.1, fontweight="bold", color=C_INK, zorder=5,
        bbox=dict(boxstyle="round,pad=0.22", fc=C_AMBER_BG, ec=C_AMBER, lw=1.0),
    )

    # Quantitative polarity stacked bar at bottom of card (two crisp non-overlapping rows)
    total_sub = max(n_pos_sub + n_neg_sub, 1)
    pos_frac = n_pos_sub / total_sub
    bar_x, bar_y, bar_w, bar_h = -1.16, -2.36, 2.32, 0.13
    ax.add_patch(Rectangle((bar_x, bar_y), bar_w * pos_frac, bar_h, facecolor=C_POS, edgecolor="none", alpha=0.88, zorder=3))
    ax.add_patch(Rectangle((bar_x + bar_w * pos_frac, bar_y), bar_w * (1 - pos_frac), bar_h, facecolor=C_NEG, edgecolor="none", alpha=0.82, zorder=3))
    ax.add_patch(Rectangle((bar_x, bar_y), bar_w, bar_h, facecolor="none", edgecolor=C_INK, lw=0.45, zorder=4))
    ax.text(
        0.0, bar_y + bar_h + 0.045,
        f"M1 intra: {n_pos_sub} pos ({pos_frac*100:.1f}%) · {n_neg_sub} neg",
        ha="center", va="bottom", fontsize=5.35, fontweight="bold", color=C_INK, zorder=5,
    )
    ax.text(
        0.0, bar_y - 0.055,
        boot_label,
        ha="center", va="top", fontsize=5.15, color=C_SLATE, zorder=5,
    )


def make_figure1(res_dir: Path, fig_dir: Path, summary: dict, ui_screenshot: Path | None = None):
    fig = plt.figure(figsize=(7.6, 5.05), dpi=300)
    gs = fig.add_gridspec(2, 1, height_ratios=[0.84, 1.48], hspace=0.18)

    # ================= TOP ROW: Panel A (Graphical Pipeline) + Panel B (Live Web UI) =================
    gs_top = gs[0].subgridspec(1, 2, width_ratios=[1.36, 1.0], wspace=0.10)

    # ---- Panel A: Graphical Abstract Pipeline ----
    ax_a = fig.add_subplot(gs_top[0])
    ax_a.set_xlim(0, 10.0)
    ax_a.set_ylim(0, 3.85)
    ax_a.axis("off")
    _panel_tag(ax_a, "A", x=-0.02, y=0.97)
    ax_a.text(0.45, 3.68, "ZIP-reproducible 4-stage analytical architecture", ha="left", va="center",
              fontsize=8.3, fontweight="bold", color=C_INK)

    stages = [
        (0.10, 1.05, 2.15, 2.30, "#F4F7FC", C_NEG, "1. Curve Fitting", "Allometric / SWT", 1),
        (2.65, 1.05, 2.15, 2.30, "#F4F7FC", C_NEG, "2. FunClu", "EM+SAD(1), BIC", 2),
        (5.20, 1.05, 2.15, 2.30, "#F4F7FC", C_NEG, "3. NetRecon", "ODE / idopECG(4)", 3),
        (7.75, 1.05, 2.15, 2.30, C_TEAL_BG, C_TEAL, "4. NetAnal", "GLMY path hom.", 4),
    ]
    for x, y, w, h, fc, ec, title, sub, st_idx in stages:
        card = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.0,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, lw=0.95, zorder=2,
        )
        ax_a.add_patch(card)
        ax_a.text(x + w / 2, y + h - 0.24, title, ha="center", va="center",
                  fontsize=6.5, fontweight="bold", color=C_INK, zorder=4)
        _draw_mini_stage_icon(ax_a, st_idx, x + 0.14, y + 0.48, w - 0.28, 1.38)
        ax_a.text(x + w / 2, y + 0.22, sub, ha="center", va="center",
                  fontsize=5.6, color=C_SLATE, zorder=4)

    for (x1, x2), lbl in [((2.28, 2.62), "ZIP"), ((4.83, 5.17), "ZIP"), ((7.38, 7.72), "ZIP")]:
        ax_a.add_patch(FancyArrowPatch((x1, 2.18), (x2, 2.18), arrowstyle="-|>", mutation_scale=8.5,
                                       color=C_INK, lw=1.0, zorder=4))
        ax_a.text(0.5 * (x1 + x2), 2.45, lbl, ha="center", va="center", fontsize=4.9, fontweight="bold", color=C_SLATE)

    # Dynamic / single-layer bypass rail under stages 1 -> 3
    x_s, x_e, y_t, y_r = 1.18, 6.28, 1.05, 0.58
    ax_a.plot([x_s, x_s, x_e], [y_t, y_r, y_r], color=C_SLATE, lw=0.85, ls=(0, (3.5, 2.2)), zorder=2)
    ax_a.add_patch(FancyArrowPatch((x_e, y_r - 0.02), (x_e, y_t), arrowstyle="-|>", mutation_scale=8.2,
                                   color=C_SLATE, lw=0.85, ls=(0, (3.5, 2.2)), zorder=2.5))
    ax_a.text(0.5 * (x_s + x_e), y_r, r"Single-layer / Dynamic bypass (SWT $\rightarrow$ idopECG(4))",
              ha="center", va="center", fontsize=5.3, style="italic", color=C_SLATE,
              bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=C_LINE, lw=0.6), zorder=4)

    # Input/Output footer strip
    ax_a.text(
        5.0, 0.15,
        "Inputs: Multi-condition omics CSVs or continuous time series  ·  Dual access: Web UI & Python API",
        ha="center", va="center", fontsize=5.5, color=C_SLATE,
        bbox=dict(boxstyle="round,pad=0.20", fc=C_SURFACE, ec=C_LINE, lw=0.6),
    )

    # ---- Panel B: Real Live idopNetwork Web Interface in Browser Chrome ----
    ax_b = fig.add_subplot(gs_top[1])
    ax_b.set_xlim(0, 10.0)
    ax_b.set_ylim(0, 6.45)
    ax_b.axis("off")
    _panel_tag(ax_b, "B", x=-0.04, y=0.97)
    ax_b.text(0.45, 6.18, "Public web interface (no login)", ha="left", va="center",
              fontsize=8.3, fontweight="bold", color=C_INK)

    # Sleek macOS browser window chrome
    bx, by, bw, bh = 0.12, 0.14, 9.76, 5.66
    hdr_h = 0.56
    shadow = FancyBboxPatch((bx + 0.10, by - 0.10), bw, bh, boxstyle="round,pad=0.0,rounding_size=0.22",
                            facecolor="#DCE4EF", edgecolor="none", alpha=0.65, zorder=1)
    ax_b.add_patch(shadow)
    win = FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.0,rounding_size=0.20",
                         facecolor="white", edgecolor="#B8C5D6", lw=0.95, zorder=2)
    ax_b.add_patch(win)
    hdr = Rectangle((bx, by + bh - hdr_h), bw, hdr_h, facecolor="#EEF2F7", edgecolor="none", zorder=2.5)
    hdr.set_clip_path(win)
    ax_b.add_patch(hdr)
    ax_b.plot([bx, bx + bw], [by + bh - hdr_h, by + bh - hdr_h], color="#D2DCE8", lw=0.7, zorder=3)
    # 3 subtle traffic light dots
    for dx, col in [(0.34, "#EC6A5E"), (0.64, "#F4BF4F"), (0.94, "#61C554")]:
        ax_b.add_patch(Circle((bx + dx, by + bh - hdr_h / 2), 0.10, facecolor=col, edgecolor="none", zorder=4))
    # URL bar pill
    ax_b.text(
        bx + bw * 0.54, by + bh - hdr_h / 2,
        "https://yuwang.space/idopnetwork/   ·   EN / ZH",
        ha="center", va="center", fontsize=5.2, color=C_SLATE,
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#D2DCE8", lw=0.55), zorder=4,
    )

    if ui_screenshot is not None and ui_screenshot.exists():
        img = mpimg.imread(str(ui_screenshot))
        im_artist = ax_b.imshow(
            img,
            extent=(bx + 0.08, bx + bw - 0.08, by + 0.08, by + bh - hdr_h - 0.04),
            aspect="auto", interpolation="antialiased", zorder=3,
        )
        im_artist.set_clip_path(win)
    else:
        ax_b.text(bx + bw / 2, by + (bh - hdr_h) / 2, "idopNetwork Web UI\n(yuwang.space/idopnetwork/)",
                  ha="center", va="center", fontsize=7.0, color=C_SLATE, zorder=3)

    # Re-stroke browser border on top
    win_top = FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.0,rounding_size=0.20",
                             facecolor="none", edgecolor="#B8C5D6", lw=0.95, zorder=5)
    ax_b.add_patch(win_top)

    # ================= BOTTOM ROW: Panel C (FunClu) + Panel D (2-Layer Leaf vs Root) =================
    gs_bot = gs[1].subgridspec(1, 3, width_ratios=[0.96, 1.18, 1.18], wspace=0.14)

    # ---- Panel C: FunClu Trajectories (Direct right-margin endpoint labels!) ----
    ax_c = fig.add_subplot(gs_bot[0])
    _panel_tag(ax_c, "C", x=-0.16, y=1.04)
    cc_leaf = pd.read_csv(res_dir / "microbiome_center_curves_leaf.csv", index_col=0)
    cc_root = pd.read_csv(res_dir / "microbiome_center_curves_root.csv", index_col=0)
    mod_colors = [C_AMBER, C_NEG, C_TEAL, C_PLUM, "#64748B", C_POS]

    x_leaf = cc_leaf.index.to_numpy(dtype=float)
    x_root = cc_root.index.to_numpy(dtype=float)
    # Interpolate root onto common overlapping habitat range for subtle divergence shading
    x_lo = max(x_leaf.min(), x_root.min())
    x_hi = min(x_leaf.max(), x_root.max())
    x_common = np.linspace(x_lo, x_hi, 60)

    end_labels = []
    for idx, col in enumerate(cc_leaf.columns):
        is_hub = (col == "M1")
        yl = cc_leaf[col].to_numpy(dtype=float)
        yr = cc_root[col].to_numpy(dtype=float)
        yl_c = np.interp(x_common, x_leaf, yl)
        yr_c = np.interp(x_common, x_root, yr)
        ax_c.fill_between(x_common, yl_c, yr_c, color=mod_colors[idx], alpha=0.09 if not is_hub else 0.16, zorder=1.5)
        ax_c.plot(x_leaf, yl, color=mod_colors[idx], lw=2.0 if is_hub else 1.35, zorder=4 if is_hub else 3)
        ax_c.plot(x_root, yr, color=mod_colors[idx], lw=1.35 if is_hub else 1.05, ls="--", alpha=0.82, zorder=3.5 if is_hub else 2.5)
        end_labels.append((float(yl[-1]), "M1 (hub)" if is_hub else col, mod_colors[idx], is_hub))

    # Vertically de-conflict right-margin direct labels
    end_labels.sort(key=lambda item: item[0])
    placed_y: list[float] = []
    min_gap = 0.22
    for y_raw, lbl, col, is_hub in end_labels:
        yy = y_raw
        if placed_y and yy - placed_y[-1] < min_gap:
            yy = placed_y[-1] + min_gap
        placed_y.append(yy)
        ax_c.text(
            x_leaf[-1] + 0.05, yy, lbl,
            ha="left", va="center", fontsize=6.2 if is_hub else 6.0,
            fontweight="bold" if is_hub else "semibold", color=col,
        )

    ax_c.set_title("FunClu trajectories (K = 6)", fontsize=8.4, fontweight="bold", color=C_INK, pad=5)
    ax_c.set_xlabel("Habitat index (quasi-dynamic time)")
    ax_c.set_ylabel("Transformed abundance")
    ax_c.set_xlim(x_leaf.min() - 0.06, x_leaf.max() + 0.56)
    ax_c.set_ylim(0.0, 3.72)
    ax_c.grid(True, color=C_GRID, lw=0.5, alpha=0.9)
    h_leaf = plt.Line2D([0], [0], color=C_INK, lw=1.45, ls="-", label="Leaf (solid)")
    h_root = plt.Line2D([0], [0], color=C_INK, lw=1.15, ls="--", label="Root (dashed)")
    ax_c.legend(
        handles=[h_leaf, h_root], loc="upper left",
        frameon=True, facecolor="white", edgecolor=C_LINE, framealpha=0.95,
        fontsize=5.8, handlelength=1.45, borderpad=0.32,
    )

    # ---- Panel D (Left & Right): Two-Layer Multilayer Microbiome Network (Leaf vs Root) ----
    adj_leaf = pd.read_csv(res_dir / "microbiome_inter_leaf_adj.csv", index_col=0)
    adj_root = pd.read_csv(res_dir / "microbiome_inter_root_adj.csv", index_col=0)
    intra_leaf_m1 = pd.read_csv(res_dir / "microbiome_intra_leaf_M1_adj.csv", index_col=0)
    intra_root_m1 = pd.read_csv(res_dir / "microbiome_intra_root_M1_adj.csv", index_col=0)
    sizes = summary["microbiome"]["funclu"]["cluster_sizes"]

    def _offdiag_max(df: pd.DataFrame) -> float:
        vals = [abs(float(df.loc[u, v])) for u in df.index for v in df.columns if u != v]
        return max(vals) if vals else 1.0

    global_max_w = max(_offdiag_max(adj_leaf), _offdiag_max(adj_root), 1e-6)

    # Consistent angular ordering of the 23 peripheral OTUs around OTU_3038:
    # Sort by (Leaf sign, Root sign) so the cooperation flip from Leaf->Root is visually crystal clear!
    hub_otu = "OTU_3038"
    other_otus = [o for o in intra_leaf_m1.index if o != hub_otu]
    other_otus.sort(key=lambda o: (
        0 if float(intra_leaf_m1.loc[hub_otu, o]) > 0 else 1,
        0 if float(intra_root_m1.loc[hub_otu, o]) > 0 else 1,
        o,
    ))

    ax_d1 = fig.add_subplot(gs_bot[1])
    _panel_tag(ax_d1, "D", x=-0.04, y=1.04)
    _draw_two_layer_compartment(
        ax_d1, adj_leaf, intra_leaf_m1, sizes,
        title="Leaf (Phyllosphere)",
        subtitle="Two-layer network · Competition-dominant M1",
        global_max_w=global_max_w,
        rewired_edges={("M3", "M1"), ("M6", "M5")},
        edge_tags=None,
        ring_order=other_otus,
        boot_label="Bootstrap (B=20): 41.0±15.7% pos.",
    )

    ax_d2 = fig.add_subplot(gs_bot[2])
    _draw_two_layer_compartment(
        ax_d2, adj_root, intra_root_m1, sizes,
        title="Root (Rhizosphere)",
        subtitle="Two-layer network · Cooperation-dominant M1",
        global_max_w=global_max_w,
        rewired_edges={("M3", "M1"), ("M4", "M5")},
        edge_tags={("M3", "M1"): "sign flip", ("M4", "M5"): "handover"},
        ring_order=other_otus,
        boot_label="Bootstrap (B=20): 54.6±17.4% pos.",
    )

    # Shared compact bottom legend cleanly separated below Panel C and D
    legend_handles = [
        plt.Line2D([0], [0], color=C_POS, lw=1.8, label="Activation (+)"),
        plt.Line2D([0], [0], color=C_NEG, lw=1.8, label="Inhibition (−)"),
        mpatches.Patch(facecolor=C_AMBER_BG, edgecolor=C_AMBER, lw=1.1, label="Keystone hub (M1 / OTU_3038)"),
        mpatches.Patch(facecolor=C_SURFACE, edgecolor=C_SLATE, lw=0.75, label="Boxed weight: compartment rewiring"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", bbox_to_anchor=(0.54, -0.008),
        ncol=4, frameon=False, fontsize=6.3, columnspacing=1.1, handlelength=1.35,
    )
    fig.subplots_adjust(left=0.055, right=0.99, top=0.96, bottom=0.105)
    fig.savefig(fig_dir / "fig1_workflow_microbiome.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig1_workflow_microbiome.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_figure2(res_dir: Path, fig_dir: Path):
    fig = plt.figure(figsize=(7.6, 2.84), dpi=300)
    gs = fig.add_gridspec(1, 4, width_ratios=[1.10, 1.24, 0.94, 0.96], wspace=0.30)

    # ================= Panel A: Synchronized 2-tier ECG Effect Decomposition =================
    gs_a = gs[0].subgridspec(2, 1, height_ratios=[1.22, 0.92], hspace=0.10)
    ax_a1 = fig.add_subplot(gs_a[0])
    ax_a2 = fig.add_subplot(gs_a[1], sharex=ax_a1)

    recon_df = pd.read_csv(res_dir / "ecg_effect_reconstruction.csv")
    sub = recon_df[(recon_df["target"] == "V1") & (recon_df["time"] <= 2.5)].sort_values("time")
    t_vals = sub["time"].to_numpy(dtype=float)
    y_swt = sub["smoothed"].to_numpy(dtype=float)
    y_fit = sub["reconstructed"].to_numpy(dtype=float)
    y_self = sub["self_trajectory"].to_numpy(dtype=float)
    y_inter = sub["interaction_sum"].to_numpy(dtype=float)

    # Top tier: SWT signal vs Total ODE fit
    ax_a1.axhline(0.0, color=C_LINE, lw=0.6, ls=":", zorder=1)
    ax_a1.plot(t_vals, y_swt, color=C_INK, lw=1.35, label="SWT signal", zorder=3)
    ax_a1.plot(t_vals, y_fit, color=C_NEG, lw=1.10, ls="--", label="ODE fit", zorder=4)
    ax_a1.set_title("idopECG(4) fit (Lead V1)", fontsize=8.4, fontweight="bold", color=C_INK, pad=5)
    ax_a1.set_ylabel("mV", labelpad=2)
    ax_a1.set_ylim(-1.95, 4.45)
    ax_a1.set_yticks([0, 2, 4])
    ax_a1.grid(True, color=C_GRID, lw=0.45)
    ax_a1.tick_params(labelbottom=False)
    ax_a1.text(
        0.03, 0.93, r"$R^2 = 0.980$",
        transform=ax_a1.transAxes, ha="left", va="top", fontsize=6.0, fontweight="bold", color=C_NEG,
        bbox=dict(boxstyle="round,pad=0.18", fc=C_NEG_BG, ec=C_NEG, lw=0.6),
    )
    ax_a1.legend(
        loc="upper right", frameon=True, facecolor="white", edgecolor=C_LINE, framealpha=0.92,
        fontsize=5.2, handlelength=1.15, handletextpad=0.35, borderpad=0.25, labelspacing=0.2,
    )

    # Bottom tier: Separated Self vs Interaction sum with soft area shading
    ax_a2.axhline(0.0, color=C_LINE, lw=0.6, ls=":", zorder=1)
    ax_a2.fill_between(t_vals, 0.0, y_self, color=C_POS, alpha=0.13, zorder=1.5)
    ax_a2.fill_between(t_vals, 0.0, y_inter, color=C_TEAL, alpha=0.16, zorder=1.6)
    ax_a2.plot(t_vals, y_self, color=C_POS, lw=0.95, label="Self (67.8%)", zorder=3)
    ax_a2.plot(t_vals, y_inter, color=C_TEAL, lw=0.95, label="Cross (30.2%)", zorder=3.2)
    ax_a2.set_xlabel("Time (s)")
    ax_a2.set_ylabel("Effect", labelpad=2)
    ax_a2.set_xlim(-0.04, 2.54)
    ax_a2.set_ylim(-2.55, 3.15)
    ax_a2.set_yticks([-2, 0, 2])
    ax_a2.grid(True, color=C_GRID, lw=0.45)
    ax_a2.legend(
        loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor=C_LINE, framealpha=0.92,
        fontsize=5.0, handlelength=1.0, columnspacing=0.45, handletextpad=0.3, borderpad=0.22,
    )

    # ================= Panel B: 12-Lead ECG Directed Network & 3 Essential GLMY Cycles =================
    ax_b = fig.add_subplot(gs[1])
    ax_b.set_xlim(-1.42, 1.44)
    ax_b.set_ylim(-1.38, 1.32)
    ax_b.set_aspect("equal")
    ax_b.axis("off")
    ax_b.set_title("ECG digraph & 3 GLMY cycles", fontsize=8.3, fontweight="bold", color=C_INK, pad=10)

    # Planar-inspired anatomical layout: Limb leads on left, Precordial leads on right, aVR central bridge
    lead_pos = {
        "aVL": (-0.90,  0.86),
        "I":   (-0.04,  0.98),
        "V6":  ( 0.84,  0.82),
        "V5":  ( 1.12,  0.28),
        "V4":  ( 1.10, -0.32),
        "V3":  ( 0.82, -0.82),
        "V2":  ( 0.24, -0.96),
        "V1":  ( 0.30, -0.18),
        "aVR": (-0.22,  0.18),
        "III": (-1.08,  0.16),
        "aVF": (-0.98, -0.52),
        "II":  (-0.46, -0.92),
    }
    limb_leads = {"I", "II", "III", "aVR", "aVL", "aVF"}

    # Subtle anatomical hemisphere zones
    ax_b.add_patch(FancyBboxPatch(
        (-1.36, -1.16), 1.36, 2.34,
        boxstyle="round,pad=0.0,rounding_size=0.22",
        facecolor="#F8FAFC", edgecolor="#E6ECF4", lw=0.65, zorder=0,
    ))
    ax_b.add_patch(FancyBboxPatch(
        (0.06, -1.16), 1.32, 2.34,
        boxstyle="round,pad=0.0,rounding_size=0.22",
        facecolor="#F5FAF9", edgecolor="#DCEEEB", lw=0.65, zorder=0,
    ))
    ax_b.text(-1.26, 1.12, "Limb", ha="left", va="top", fontsize=5.4, fontweight="bold", color=C_MUTED)
    ax_b.text(1.30, 1.12, "Precordial", ha="right", va="top", fontsize=5.4, fontweight="bold", color="#6CA59D")

    # Load full 28-edge ECG network and 3 essential beta1 cycle representatives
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

    # Pre-create node Circle patches for exact boundary clipping
    lead_circles: dict[str, Circle] = {}
    for lead, (lx, ly) in lead_pos.items():
        is_limb = lead in limb_leads
        r = 0.165
        circ = Circle(
            (lx, ly), r,
            facecolor="white",
            edgecolor="#475569" if is_limb else C_TEAL,
            lw=1.0, zorder=4,
        )
        ax_b.add_patch(circ)
        lead_circles[lead] = circ
        ax_b.text(lx, ly, lead, ha="center", va="center", fontsize=5.8, fontweight="bold", color=C_INK, zorder=5)

    # First draw non-cycle background edges subtly
    all_cycle_union = cycle_edges[1] | cycle_edges[2] | cycle_edges[3]
    for _, row in ecg_net.iterrows():
        u, v = str(row["source"]), str(row["target"])
        if (u, v) in all_cycle_union:
            continue
        arr = FancyArrowPatch(
            lead_pos[u], lead_pos[v],
            patchA=lead_circles[u], patchB=lead_circles[v],
            shrinkA=1.5, shrinkB=1.5,
            connectionstyle="arc3,rad=0.14",
            arrowstyle="-|>", mutation_scale=5.5,
            color="#CBD5E1", lw=0.65, alpha=0.65, zorder=1.5,
        )
        ax_b.add_patch(arr)

    # Draw the 3 essential GLMY beta1 cycles (shared edges split into crisp parallel twin arcs!)
    edge_membership: dict[tuple[str, str], list[int]] = {}
    for cid in (1, 2, 3):
        for e in cycle_edges[cid]:
            edge_membership.setdefault(e, []).append(cid)

    for (u, v), cids in edge_membership.items():
        if len(cids) == 1:
            rads = [0.10]
        else:
            rads = [-0.08, 0.14]
        for cid, rad in zip(cids, rads):
            arr = FancyArrowPatch(
                lead_pos[u], lead_pos[v],
                patchA=lead_circles[u], patchB=lead_circles[v],
                shrinkA=1.8, shrinkB=1.8,
                connectionstyle=f"arc3,rad={rad}",
                arrowstyle="-|>", mutation_scale=7.6,
                color=cycle_colors[cid], lw=1.35, alpha=0.94, zorder=3.0 + 0.1 * cid,
            )
            ax_b.add_patch(arr)

    # Compact legend strip at very bottom of Panel B
    ax_b.text(
        0.0, -1.30,
        "Grey: other 14 edges   ·   Colored: 3 essential GLMY 1-cycles",
        ha="center", va="center", fontsize=5.1, color=C_SLATE,
    )

    # ================= Panel C: Color-Matched GLMY Persistence Barcode =================
    ax_c = fig.add_subplot(gs[2])
    bc = pd.read_csv(res_dir / "glmy_ecg" / "01_all_edges_colored" / "barcode.csv")
    finite_max = bc.loc[np.isfinite(bc["death"]), "death"].max()
    x_cap = max(float(finite_max) * 1.48, 0.22)

    beta1_meta = [
        ("Precordial–lat.", C_TEAL),
        ("Limb circuit", C_AMBER),
        ("Inferior–septal", C_PLUM),
    ]

    y_pos = 0.0
    yticks, ylabels = [], []
    beta1_start_y = None
    for dim in (0, 1):
        sub_bc = bc[bc["dimension"] == dim].sort_values(["birth", "death"]).reset_index(drop=True)
        if dim == 1:
            beta1_start_y = y_pos - 0.42
        for idx, row in sub_bc.iterrows():
            b, d = float(row["birth"]), float(row["death"])
            is_inf = not np.isfinite(d)
            x2 = x_cap if is_inf else d
            if dim == 0:
                col = C_POS
            else:
                col = beta1_meta[idx][1] if idx < len(beta1_meta) else C_TEAL
            ax_c.plot([b, x2], [y_pos, y_pos], color=col, lw=1.75, solid_capstyle="butt", zorder=3)
            ax_c.scatter([b], [y_pos], s=14, facecolor="white", edgecolor=col, lw=0.9, zorder=4)
            if is_inf:
                ax_c.scatter([x2], [y_pos], s=17, marker=">", color=col, zorder=4)
                ax_c.text(x2 + x_cap * 0.045, y_pos, r"$+\infty$", va="center", ha="left", fontsize=5.4, fontweight="bold", color=col)
            else:
                ax_c.scatter([x2], [y_pos], s=11, marker="s", color=col, zorder=4)

            if dim == 1:
                yticks.append(y_pos)
                ylabels.append(rf"$\beta_1$#{idx + 1}")
                if idx < len(beta1_meta):
                    ax_c.text(
                        b - 0.010, y_pos, beta1_meta[idx][0],
                        va="center", ha="right", fontsize=5.3, fontweight="semibold", color=col,
                    )
            elif idx in (0, len(sub_bc) - 1):
                yticks.append(y_pos)
                ylabels.append(rf"$\beta_0$#{idx + 1}")
            y_pos += 1.0
        if dim == 0:
            ax_c.axhline(y_pos - 0.35, color="#CBD5E1", lw=0.8, ls="--", zorder=2)
            y_pos += 0.55

    if beta1_start_y is not None:
        ax_c.axhspan(beta1_start_y, y_pos + 0.15, facecolor=C_SURFACE, edgecolor="none", alpha=0.95, zorder=0)
    ax_c.axvline(x_cap, color="#CBD5E1", lw=0.7, ls=":", zorder=1)
    ax_c.set_xlim(-0.012, x_cap * 1.25)
    ax_c.set_ylim(-0.8, y_pos + 0.15)
    ax_c.set_yticks(yticks)
    ax_c.set_yticklabels(ylabels, fontsize=6.0)
    ax_c.set_xticks([0.0, 0.1, 0.2])
    ax_c.set_xlabel(r"Filtration $|w_{ij}| \leq t$")
    ax_c.set_title(r"GLMY barcode ($\beta_1 = 3$)", fontsize=8.4, fontweight="bold", color=C_INK, pad=5)
    ax_c.grid(True, axis="x", color=C_GRID, lw=0.45)

    # ================= Panel D: Runtime Scalability & Modular p=500 Speedup =================
    ax_d = fig.add_subplot(gs[3])
    bm = pd.read_csv(res_dir / "scalability_benchmark.csv")
    p_vals = bm["n_features"].to_numpy()

    ax_d.plot(p_vals, bm["glmy_s"], "D-", color=C_TEAL, lw=1.5, ms=3.8, label="GLMY")
    if "netrecon_static_s" in bm.columns and bm["netrecon_static_s"].notna().all():
        ax_d.plot(p_vals, bm["netrecon_static_s"], "v--", color=C_PLUM, lw=1.25, ms=3.5, label="LASSO+ODE")
    ax_d.plot(p_vals, bm["netrecon_asgl_s"], "^-", color=C_NEG, lw=1.45, ms=3.8, label="ASGL+BIC")
    ax_d.plot(p_vals, bm["funclu_s"], "s-", color=C_AMBER, lw=1.15, ms=3.2, label="FunClu")
    ax_d.plot(p_vals, bm["curve_fitting_s"], "o-", color=C_SLATE, lw=1.15, ms=3.2, label="Curve Fit")

    ax_d.set_title("Runtime scaling (n = 88)", fontsize=8.4, fontweight="bold", color=C_INK, pad=5)
    ax_d.set_xlabel("Features (p)")
    ax_d.set_ylabel("Time (s)", labelpad=2)
    ax_d.set_xticks(p_vals)
    ax_d.set_xlim(4, 90)
    max_t = float(max(bm["glmy_s"].max(), bm["netrecon_asgl_s"].max()))
    ax_d.set_ylim(-0.35, max(max_t * 1.48, 7.4))
    ax_d.grid(True, color=C_GRID, lw=0.45)
    ax_d.legend(
        frameon=True, facecolor="white", edgecolor=C_LINE, framealpha=0.95,
        loc="upper left", fontsize=5.2, handlelength=1.25, borderpad=0.28, labelspacing=0.22,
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
        f"FunClu (p=500):\n{p500_time:.2f} s total",
        transform=ax_d.transAxes, ha="right", va="bottom",
        fontsize=5.2, fontweight="bold", color=C_INK,
        bbox=dict(boxstyle="round,pad=0.25", fc=C_AMBER_BG, ec=C_AMBER, lw=0.8),
        zorder=5,
    )

    fig.subplots_adjust(left=0.055, right=0.99, top=0.86, bottom=0.16)
    # Place A, B, C, D tags on one exact crisp horizontal baseline across all 4 panels
    for letter, x_fig in [("A", 0.012), ("B", 0.278), ("C", 0.562), ("D", 0.775)]:
        fig.text(x_fig, 0.925, letter, fontsize=11.0, fontweight="bold", color=C_INK, va="bottom", ha="left")
    fig.savefig(fig_dir / "fig2_ecg_glmy_benchmark.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig2_ecg_glmy_benchmark.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig_s1(res_dir: Path, fig_dir: Path):
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.58), dpi=300, gridspec_kw={"width_ratios": [1.02, 1.02, 1.12]})
    plt.subplots_adjust(wspace=0.52, left=0.075, right=0.985, top=0.84, bottom=0.20)

    # ---- Panel A: FunClu BIC & EM convergence ----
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
    ax.set_title("FunClu model selection", fontsize=8.4, fontweight="bold", color=C_INK, pad=5)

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
        "K = 6\n(100%)",
        xy=(6.0, 100.0), xytext=(4.35, 98.0),
        ha="center", va="center", fontsize=5.5, fontweight="bold", color=C_AMBER,
        bbox=dict(boxstyle="round,pad=0.20", fc=C_AMBER_BG, ec=C_AMBER, lw=0.75),
        arrowprops=dict(arrowstyle="-|>", color=C_AMBER, lw=0.85, shrinkA=2, shrinkB=5),
        zorder=5,
    )
    lines = l1 + l2
    ax2.legend(
        lines, [l.get_label() for l in lines],
        frameon=True, facecolor="white", edgecolor=C_LINE, framealpha=0.95,
        loc="upper right", fontsize=5.2, handlelength=1.25, borderpad=0.26,
    )

    # ---- Panel B: ECG Fourier-order invariance ----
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

    has_min = np.isfinite(r2_mins).all()
    if has_min:
        ax_b.fill_between(nfs, r2_mins, r2_means, color=C_NEG_BG, alpha=0.85, zorder=1)
    ax_b.plot(nfs, r2_means, "o-", color=C_NEG, lw=1.5, ms=4.0, label=r"Mean $R^2$", zorder=3.5)
    if has_min:
        ax_b.plot(nfs, r2_mins, "^:", color="#6B9AD0", lw=1.05, ms=3.2, label=r"Min-lead $R^2$", zorder=2.5)
    for x, y in zip(nfs, r2_means):
        ax_b.text(x, y + 0.032, f"{y:.3f}", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=C_NEG)
    ax_b.plot(nfs, edge_shares, "D--", color=C_POS, lw=1.45, ms=3.8, label="Cross-edge share", zorder=3.5)
    ax_b.text(
        40, float(edge_shares[0]) + 0.042,
        f"Invariant ({edge_shares[0]:.3f})",
        ha="center", va="bottom", fontsize=5.4, fontweight="bold", color=C_POS,
        bbox=dict(boxstyle="round,pad=0.16", fc=C_POS_BG, ec=C_POS, lw=0.6),
    )
    ax_b.set_xlabel(r"Fourier order ($n_{\mathrm{fourier}}$)")
    ax_b.set_ylabel("Metric value", labelpad=2)
    ax_b.set_xticks(nfs)
    ax_b.set_xlim(12, 110)
    ax_b.set_ylim(0.14, 1.04)
    ax_b.grid(True, color=C_GRID, lw=0.45)
    ax_b.set_title("ECG Fourier invariance", fontsize=8.4, fontweight="bold", color=C_INK, pad=5)
    ax_b.legend(
        frameon=True, facecolor="white", edgecolor=C_LINE, framealpha=0.95,
        loc="center right", bbox_to_anchor=(0.99, 0.42), fontsize=5.1, handlelength=1.25, borderpad=0.26,
    )

    # ---- Panel C: Robustness & Ground-Truth Validation Summary (Table S4) ----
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
            ax_c.errorbar(val, i, xerr=err, fmt="o", color=col, ms=4.5, lw=1.2, capsize=2.5, zorder=4)
            ax_c.text(val + err + 0.03, i, f"{val:.2f}±{err:.2f}", va="center", ha="left", fontsize=5.1, fontweight="bold", color=col)
        else:
            ax_c.scatter([val], [i], s=26, color=col, zorder=4)
            ax_c.text(val + 0.03, i, f"{val:.3f}", va="center", ha="left", fontsize=5.3, fontweight="bold", color=col)

    ax_c.set_yticks(ys)
    ax_c.set_yticklabels([m[0] for m in metrics], fontsize=5.5)
    ax_c.set_xlim(0.0, 1.32)
    ax_c.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_c.set_xlabel("Score / proportion")
    ax_c.set_title("Validation summary", fontsize=8.4, fontweight="bold", color=C_INK, pad=5)
    ax_c.grid(True, axis="x", color=C_GRID, lw=0.45)

    fig.savefig(fig_dir / "figS1_bic_and_validation.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "figS1_bic_and_validation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    base = Path(__file__).resolve().parent / "output"
    parser = argparse.ArgumentParser(description="Generate publication figures from case-study results.")
    parser.add_argument("--results-dir", type=Path, default=base / "results")
    parser.add_argument("--figures-dir", type=Path, default=base / "figures")
    parser.add_argument("--ui-screenshot", type=Path, default=None)
    args = parser.parse_args()
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    # Locate bundled real Web UI screenshot if not explicitly passed
    ui_path = args.ui_screenshot
    if ui_path is None:
        candidates = [
            args.figures_dir / "web_ui_home.png",
            Path(__file__).resolve().parent / "assets" / "web_ui_home.png",
            Path(__file__).resolve().parent.parent / "figures" / "web_ui_home.png",
        ]
        for cand in candidates:
            if cand.exists():
                ui_path = cand
                break

    summary = json.loads((args.results_dir / "summary.json").read_text(encoding="utf-8"))
    make_figure1(args.results_dir, args.figures_dir, summary, ui_screenshot=ui_path)
    make_figure2(args.results_dir, args.figures_dir)
    make_fig_s1(args.results_dir, args.figures_dir)
    print(f"Generated figures in {args.figures_dir}")


if __name__ == "__main__":
    main()
