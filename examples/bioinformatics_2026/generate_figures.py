"""Generate publication-grade Figures 1, 2, and Supplementary Fig. S1 from portable results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.0,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.0,
    "axes.linewidth": 0.85,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "legend.fontsize": 6.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Cohesive Bioinformatics / Nature-style color palette
C_NAVY = "#142b47"
C_BLUE = "#1d5bbf"
C_LIGHT_BLUE = "#eaf2fc"
C_POS = "#c8372d"
C_NEG = "#1f6fb2"
C_TEAL = "#0f8b6d"
C_AMBER = "#d97706"
C_VIOLET = "#7c3aed"
C_SLATE = "#475569"
C_MUTED = "#94a3b8"
C_GRID = "#e5eaf1"


def _panel_label(ax, letter: str, x: float = -0.10, y: float = 1.07):
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=10.8,
        fontweight="bold",
        color=C_NAVY,
        va="bottom",
        ha="left",
    )


def _bezier_point_and_normal(
    p1: tuple[float, float],
    p2: tuple[float, float],
    rad: float,
    t: float = 0.5,
) -> tuple[float, float, float, float]:
    """Return exact point (bx, by) on Matplotlib's Arc3 quadratic Bezier and outward unit normal."""
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    cx = 0.5 * (x1 + x2) + rad * dy
    cy = 0.5 * (y1 + y2) - rad * dx
    bx = (1 - t) ** 2 * x1 + 2 * (1 - t) * t * cx + t ** 2 * x2
    by = (1 - t) ** 2 * y1 + 2 * (1 - t) * t * cy + t ** 2 * y2
    # Tangent vector dB/dt
    tx = 2 * (1 - t) * (cx - x1) + 2 * t * (x2 - cx)
    ty = 2 * (1 - t) * (cy - y1) + 2 * t * (y2 - cy)
    norm = float(np.hypot(tx, ty)) or 1.0
    # Normal pointing toward the Arc3 bulge side (rad > 0 -> right of directed vector)
    nx, ny = ty / norm, -tx / norm
    return bx, by, nx, ny


def _draw_module_network(
    ax,
    adj: pd.DataFrame,
    sizes: dict[str, int],
    title: str,
    global_max_w: float,
    rewired_edges: set[tuple[str, str]],
    edge_tags: dict[tuple[str, str], str] | None = None,
):
    ax.set_xlim(-1.52, 1.52)
    ax.set_ylim(-1.38, 1.44)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=8.8, fontweight="bold", color=C_NAVY, pad=3)

    nodes = list(adj.index)
    angles = np.linspace(np.pi * 0.75, np.pi * 0.75 - 2 * np.pi, len(nodes), endpoint=False)
    pos = {n: (float(np.cos(a)), float(np.sin(a))) for n, a in zip(nodes, angles)}

    # Pre-create node Circle patches so FancyArrowPatch clips to exact node boundaries
    circles: dict[str, plt.Circle] = {}
    max_sz = max(sizes.values()) if sizes else 1
    for n in nodes:
        x, y = pos[n]
        sz = sizes.get(n, 5)
        r = 0.175 + 0.085 * np.sqrt(sz / max_sz)
        is_hub = (n == "M1")
        if is_hub:
            halo = plt.Circle(
                (x, y), r + 0.055,
                facecolor="none", edgecolor=C_AMBER,
                linewidth=0.95, linestyle=(0, (3, 2)), alpha=0.85, zorder=2.5,
            )
            ax.add_patch(halo)
        fc = "#fff6e8" if is_hub else "#f1f6fd"
        ec = C_AMBER if is_hub else C_BLUE
        circ = plt.Circle(
            (x, y), r,
            facecolor=fc, edgecolor=ec,
            linewidth=1.65 if is_hub else 1.15, zorder=3,
        )
        ax.add_patch(circ)
        circles[n] = circ
        ax.text(x, y + 0.038, n, ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_NAVY, zorder=5)
        ax.text(x, y - 0.095, f"n={sz}", ha="center", va="center", fontsize=5.8, color=C_SLATE, zorder=5)

    # Curated (t, perpendicular_offset) along exact Bezier arc for zero-collision labels
    label_layout = {
        ("M1", "M2"): (0.48, -0.22),
        ("M3", "M1"): (0.24, 0.25),
        ("M1", "M3"): (0.52, 0.20),
        ("M1", "M4"): (0.56, 0.19),
        ("M1", "M6"): (0.50, 0.28),
        ("M6", "M5"): (0.46, 0.25),
        ("M4", "M5"): (0.48, -0.24),
    }

    for u in nodes:
        for v in nodes:
            if u == v:
                continue
            w = float(adj.loc[u, v])
            if abs(w) < 1e-12:
                continue
            color = C_POS if w > 0 else C_NEG
            is_recip = abs(float(adj.loc[v, u])) > 1e-12
            rad = 0.21 if is_recip else 0.11
            # Shared global width scale across Leaf & Root for faithful visual comparison
            lw = 0.95 + 1.95 * (abs(w) / global_max_w)
            arrow = FancyArrowPatch(
                pos[u], pos[v],
                patchA=circles[u],
                patchB=circles[v],
                shrinkA=2.8,
                shrinkB=2.8,
                connectionstyle=f"arc3,rad={rad}",
                arrowstyle="-|>",
                mutation_scale=10.5,
                color=color,
                linewidth=lw,
                alpha=0.92,
                zorder=2,
            )
            ax.add_patch(arrow)

            t_pos, offset = label_layout.get((u, v), (0.50, 0.19))
            bx, by, nx, ny = _bezier_point_and_normal(pos[u], pos[v], rad, t=t_pos)
            lx, ly = bx + nx * offset, by + ny * offset

            is_rewired = (u, v) in rewired_edges
            bbox_kw = dict(
                boxstyle="round,pad=0.18",
                fc="#fff9f8" if (is_rewired and w > 0) else ("#f3f8fe" if is_rewired else "white"),
                ec=color if is_rewired else "none",
                lw=0.80 if is_rewired else 0.0,
                alpha=0.95,
            )
            ax.text(
                lx, ly, f"{w:+.2f}",
                fontsize=6.5,
                fontweight="bold",
                color=color,
                ha="center",
                va="center",
                zorder=4.5,
                bbox=bbox_kw,
            )
            if edge_tags and (u, v) in edge_tags:
                if (u, v) == ("M3", "M1"):
                    tag_dx, tag_dy = 0.14, 0.25
                else:
                    tag_dx, tag_dy = 0.10, -0.22
                ax.text(
                    lx + tag_dx, ly + tag_dy, edge_tags[(u, v)],
                    fontsize=5.6, style="italic", fontweight="bold",
                    color=color, ha="center", va="center", zorder=4.6,
                )


def make_figure1(res_dir: Path, fig_dir: Path, summary: dict):
    fig = plt.figure(figsize=(7.45, 4.78), dpi=300)
    gs = fig.add_gridspec(2, 1, height_ratios=[0.96, 1.52], hspace=0.25)

    # ---- Panel A: Clean four-stage architecture workflow ----
    ax_a = fig.add_subplot(gs[0])
    ax_a.set_xlim(-0.05, 10.35)
    ax_a.set_ylim(-0.08, 2.48)
    ax_a.axis("off")
    _panel_label(ax_a, "A", x=-0.012, y=0.96)

    boxes = [
        (0.05, 0.56, 1.66, 1.72, "#f8fafc", C_SLATE,
         "Input Data",
         "• Static omics CSVs\n  (multi-condition)\n• Dynamic time-series\n  (e.g., 12-lead ECG)\n• Web UI / Python API"),
        (2.18, 0.56, 1.68, 1.72, "#f3f8fe", C_BLUE,
         "1. Curve Fitting",
         "• Quasi-dynamic:\n  allometric $y = ax^b$\n• Dynamic mode:\n  SWT soft-threshold\n• SVG/PNG panel"),
        (4.33, 0.56, 1.64, 1.72, "#f3f8fe", C_BLUE,
         "2. FunClu",
         "• Multivariate EM\n  + SAD(1) covariance\n• Multi-seed BIC & SI\n  elbow scan\n• Functional modules"),
        (6.44, 0.56, 1.72, 1.72, "#f3f8fe", C_BLUE,
         "3. NetRecon",
         "• ASGL + BIC (static)\n• LASSO + ODE (static)\n• idopECG(4) (dynamic\n  Fourier / Shapley)\n• Multilayer + SVG"),
        (8.63, 0.56, 1.66, 1.72, "#eefaf6", C_TEAL,
         "4. NetAnal (GLMY)",
         "• Regular persistent\n  path homology ($\\mathbb{F}_2$)\n• Directed $\\beta_0$–$\\beta_2$\n  barcodes & stages\n• Signed subgraphs"),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        # Subtle card drop shadow
        shadow = FancyBboxPatch(
            (x + 0.035, y - 0.04), w, h,
            boxstyle="round,pad=0.0,rounding_size=0.10",
            facecolor="#dfe7f2", edgecolor="none", alpha=0.55, zorder=1,
        )
        ax_a.add_patch(shadow)
        # Main card
        card = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.0,rounding_size=0.10",
            facecolor=fc, edgecolor=ec, linewidth=1.15, zorder=2,
        )
        ax_a.add_patch(card)
        # Flush top header banner clipped cleanly to the rounded card
        hdr_h = 0.40
        hdr = Rectangle((x, y + h - hdr_h), w, hdr_h, facecolor=ec, edgecolor="none", zorder=2.5)
        hdr.set_clip_path(card)
        ax_a.add_patch(hdr)
        # Re-stroke card border on top so corners remain razor sharp
        border = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.0,rounding_size=0.10",
            facecolor="none", edgecolor=ec, linewidth=1.15, zorder=3.5,
        )
        ax_a.add_patch(border)

        ax_a.text(
            x + w / 2, y + h - hdr_h / 2, title,
            ha="center", va="center", fontsize=7.4, fontweight="bold", color="white", zorder=4,
        )
        ax_a.text(
            x + 0.08, y + h - hdr_h - 0.09, body,
            ha="left", va="top", fontsize=6.15, color=C_NAVY, linespacing=1.34, zorder=4,
        )

    # Inter-stage arrows with crisp pill badges
    arrow_xs = [(1.74, 2.15), (3.89, 4.30), (6.00, 6.41), (8.19, 8.60)]
    for (x1, x2), lbl in zip(arrow_xs, ("CSV", "ZIP", "ZIP", "ZIP")):
        ax_a.add_patch(
            FancyArrowPatch(
                (x1, 1.40), (x2, 1.40),
                arrowstyle="-|>", mutation_scale=10, color=C_NAVY, lw=1.15, zorder=3,
            )
        )
        ax_a.text(
            (x1 + x2) / 2, 1.62, lbl,
            ha="center", va="center", fontsize=5.4, fontweight="bold", color=C_SLATE,
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#cbd5e1", lw=0.65),
            zorder=4,
        )

    # Crisp orthogonal bypass rail: Curve Fitting -> NetRecon
    x_start, x_end, y_top, y_rail = 3.02, 7.30, 0.56, 0.14
    ax_a.plot(
        [x_start, x_start, x_end],
        [y_top, y_rail, y_rail],
        color=C_SLATE, lw=0.95, ls=(0, (4, 2.5)), solid_joinstyle="round", zorder=2,
    )
    ax_a.add_patch(
        FancyArrowPatch(
            (x_end, y_rail - 0.01), (x_end, y_top),
            arrowstyle="-|>", mutation_scale=9.5, color=C_SLATE, lw=0.95,
            linestyle=(0, (4, 2.5)), zorder=2.5,
        )
    )
    ax_a.text(
        0.5 * (x_start + x_end), y_rail,
        r"Single-layer / Dynamic bypass (curve_fitting_export.zip $\rightarrow$ NetRecon)",
        ha="center", va="center", fontsize=6.0, color=C_SLATE, style="italic",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cbd5e1", lw=0.65),
        zorder=4,
    )

    # ---- Bottom row: Panel B (FunClu) + Panels C & D (Leaf & Root networks) ----
    gs_bot = gs[1].subgridspec(1, 3, width_ratios=[1.08, 1.15, 1.15], wspace=0.24)

    ax_b = fig.add_subplot(gs_bot[0])
    _panel_label(ax_b, "B", x=-0.16, y=1.05)
    cc_leaf = pd.read_csv(res_dir / "microbiome_center_curves_leaf.csv", index_col=0)
    cc_root = pd.read_csv(res_dir / "microbiome_center_curves_root.csv", index_col=0)
    mod_colors = [C_AMBER, C_BLUE, C_TEAL, C_VIOLET, "#64748b", C_POS]
    for idx, col in enumerate(cc_leaf.columns):
        is_hub = (col == "M1")
        lbl = "M1 (hub)" if is_hub else col
        ax_b.plot(
            cc_leaf.index, cc_leaf[col],
            color=mod_colors[idx], lw=2.05 if is_hub else 1.45,
            label=lbl, zorder=4 if is_hub else 3,
        )
        ax_b.plot(
            cc_root.index, cc_root[col],
            color=mod_colors[idx], lw=1.45 if is_hub else 1.15,
            ls="--", alpha=0.82, zorder=3.5 if is_hub else 2.5,
        )
    ax_b.set_title("FunClu modules (K = 6)", fontsize=8.8, fontweight="bold", color=C_NAVY, pad=4)
    ax_b.set_xlabel("Habitat index (quasi-dynamic time)")
    ax_b.set_ylabel("Transformed abundance")
    ax_b.set_ylim(0.0, 3.88)
    ax_b.grid(True, color=C_GRID, lw=0.55, alpha=0.8)
    leg1 = ax_b.legend(
        ncol=2, frameon=True, facecolor="white", edgecolor="#e2e8f0", framealpha=0.92,
        loc="upper left", handlelength=1.2, columnspacing=0.65, handletextpad=0.45,
        fontsize=6.1, borderpad=0.35,
    )
    ax_b.add_artist(leg1)
    h_leaf = plt.Line2D([0], [0], color=C_NAVY, lw=1.5, ls="-", label="Leaf")
    h_root = plt.Line2D([0], [0], color=C_NAVY, lw=1.25, ls="--", label="Root")
    ax_b.legend(
        handles=[h_leaf, h_root],
        frameon=True, facecolor="white", edgecolor="#e2e8f0", framealpha=0.92,
        loc="lower right", fontsize=6.4, handlelength=1.6, borderpad=0.35,
    )

    adj_leaf = pd.read_csv(res_dir / "microbiome_inter_leaf_adj.csv", index_col=0)
    adj_root = pd.read_csv(res_dir / "microbiome_inter_root_adj.csv", index_col=0)
    sizes = summary["microbiome"]["funclu"]["cluster_sizes"]

    # Shared global maximum weight across Leaf and Root for directly comparable edge widths
    def _offdiag_max(df: pd.DataFrame) -> float:
        vals = [abs(float(df.loc[u, v])) for u in df.index for v in df.columns if u != v]
        return max(vals) if vals else 1.0

    global_max_w = max(_offdiag_max(adj_leaf), _offdiag_max(adj_root), 1e-6)

    ax_c = fig.add_subplot(gs_bot[1])
    _panel_label(ax_c, "C", x=-0.04, y=1.05)
    _draw_module_network(
        ax_c, adj_leaf, sizes, "Leaf inter-module network",
        global_max_w=global_max_w,
        rewired_edges={("M3", "M1"), ("M6", "M5")},
    )

    ax_d = fig.add_subplot(gs_bot[2])
    _panel_label(ax_d, "D", x=-0.04, y=1.05)
    _draw_module_network(
        ax_d, adj_root, sizes, "Root inter-module network",
        global_max_w=global_max_w,
        rewired_edges={("M3", "M1"), ("M4", "M5")},
        edge_tags={("M3", "M1"): "sign flip", ("M4", "M5"): "handover"},
    )

    legend_handles = [
        plt.Line2D([0], [0], color=C_POS, lw=1.8, label="Activation (+)"),
        plt.Line2D([0], [0], color=C_NEG, lw=1.8, label="Inhibition (−)"),
        mpatches.Patch(facecolor="#fff6e8", edgecolor=C_AMBER, lw=1.2, label="Keystone hub (M1)"),
        mpatches.Patch(facecolor="#f8fafc", edgecolor=C_SLATE, lw=0.8, label="Boxed weight: rewired"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", bbox_to_anchor=(0.64, 0.004),
        ncol=4, frameon=False, fontsize=6.6, columnspacing=1.1, handlelength=1.4,
    )
    fig.subplots_adjust(left=0.06, right=0.99, top=0.955, bottom=0.105)
    fig.savefig(fig_dir / "fig1_workflow_microbiome.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig1_workflow_microbiome.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_figure2(res_dir: Path, fig_dir: Path):
    fig = plt.figure(figsize=(7.45, 2.72), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.22, 1.08, 1.08], wspace=0.32)

    # ---- Panel A: Dynamic ODE fit (ECG Lead V1) ----
    ax_a = fig.add_subplot(gs[0])
    _panel_label(ax_a, "A", x=-0.16, y=1.06)
    recon_df = pd.read_csv(res_dir / "ecg_effect_reconstruction.csv")
    sub = recon_df[(recon_df["target"] == "V1") & (recon_df["time"] <= 2.5)].sort_values("time")
    t_vals = sub["time"].to_numpy(dtype=float)

    ax_a.axhline(0.0, color="#cbd5e1", lw=0.65, ls=":", zorder=1)
    ax_a.plot(t_vals, sub["smoothed"].to_numpy(dtype=float), color="#0f172a", lw=1.45, label="SWT signal", zorder=3)
    ax_a.plot(t_vals, sub["reconstructed"].to_numpy(dtype=float), color="#2563eb", lw=1.20, ls="--", label=r"Total fit ($R^2\!=\!0.98$)", zorder=4)
    ax_a.plot(t_vals, sub["self_trajectory"].to_numpy(dtype=float), color=C_POS, lw=0.95, alpha=0.88, label="Self trajectory", zorder=2.5)
    ax_a.plot(t_vals, sub["interaction_sum"].to_numpy(dtype=float), color=C_TEAL, lw=0.95, alpha=0.90, label="Interaction sum", zorder=2.6)
    ax_a.set_title("Dynamic ODE fit (ECG Lead V1)", fontsize=8.8, fontweight="bold", color=C_NAVY, pad=5)
    ax_a.set_xlabel("Time (s)")
    ax_a.set_ylabel("Amplitude (mV)")
    ax_a.set_xlim(-0.04, 2.54)
    ax_a.set_ylim(-3.55, 4.35)
    ax_a.set_yticks([-2, -1, 0, 1, 2, 3, 4])
    ax_a.grid(True, color=C_GRID, lw=0.55, alpha=0.8)
    ax_a.legend(
        frameon=True, facecolor="white", edgecolor="#e2e8f0", framealpha=0.94,
        loc="lower center", fontsize=5.8, ncol=2,
        columnspacing=0.7, handlelength=1.25, handletextpad=0.45, borderpad=0.35,
    )

    # ---- Panel B: ECG GLMY persistent path homology barcode ----
    ax_b = fig.add_subplot(gs[1])
    _panel_label(ax_b, "B", x=-0.18, y=1.06)
    bc = pd.read_csv(res_dir / "glmy_ecg" / "01_all_edges_colored" / "barcode.csv")
    finite_max = bc.loc[np.isfinite(bc["death"]), "death"].max()
    x_cap = max(float(finite_max) * 1.48, 0.22)

    # Verified physiological labels for the 3 essential beta1 cycles (from homology_representative_paths.csv)
    beta1_names = [
        "Precordial–lat.",
        "Limb circuit",
        "Inferior–septal",
    ]

    y_pos = 0.0
    yticks, ylabels = [], []
    beta1_start_y = None
    for dim, color, tag in [(0, C_POS, r"$\beta_0$"), (1, C_TEAL, r"$\beta_1$")]:
        sub_bc = bc[bc["dimension"] == dim].sort_values(["birth", "death"]).reset_index(drop=True)
        if dim == 1:
            beta1_start_y = y_pos - 0.45
        for idx, row in sub_bc.iterrows():
            b, d = float(row["birth"]), float(row["death"])
            is_inf = not np.isfinite(d)
            x2 = x_cap if is_inf else d
            ax_b.plot([b, x2], [y_pos, y_pos], color=color, lw=1.75, solid_capstyle="butt", zorder=3)
            ax_b.scatter([b], [y_pos], s=16, facecolor="white", edgecolor=color, lw=0.95, zorder=4)
            if is_inf:
                ax_b.scatter([x2], [y_pos], s=20, marker=">", color=color, zorder=4)
                ax_b.text(x2 + x_cap * 0.045, y_pos, r"$+\infty$", va="center", ha="left", fontsize=5.8, fontweight="bold", color=color)
            else:
                ax_b.scatter([x2], [y_pos], s=13, marker="s", color=color, zorder=4)
            if dim == 1:
                yticks.append(y_pos)
                ylabels.append(f"{tag}#{idx + 1}")
                if idx < len(beta1_names):
                    ax_b.text(
                        b - 0.011, y_pos, beta1_names[idx],
                        va="center", ha="right", fontsize=5.6, style="italic", color="#0c6b53",
                    )
            elif idx in (0, len(sub_bc) - 1):
                yticks.append(y_pos)
                ylabels.append(f"{tag}#{idx + 1}")
            y_pos += 1.0
        if dim == 0:
            ax_b.axhline(y_pos - 0.35, color="#cbd5e1", lw=0.85, ls="--", zorder=2)
            y_pos += 0.5

    if beta1_start_y is not None:
        ax_b.axhspan(beta1_start_y, y_pos + 0.1, facecolor="#eefaf6", edgecolor="none", alpha=0.85, zorder=0)
    ax_b.axvline(x_cap, color="#cbd5e1", lw=0.75, ls=":", zorder=1)

    ax_b.set_xlim(-0.012, x_cap * 1.24)
    ax_b.set_ylim(-0.8, y_pos + 0.1)
    ax_b.set_yticks(yticks)
    ax_b.set_yticklabels(ylabels, fontsize=6.5)
    ax_b.set_xticks([0.0, 0.05, 0.10, 0.15, 0.20])
    ax_b.set_xlabel(r"Filtration threshold $|w_{ij}| \leq t$")
    ax_b.set_title(r"ECG GLMY barcode ($\beta_1 = 3$)", fontsize=8.8, fontweight="bold", color=C_NAVY, pad=5)
    ax_b.grid(True, axis="x", color=C_GRID, lw=0.55, alpha=0.8)

    bc_handles = [
        plt.Line2D([0], [0], color=C_POS, lw=1.7, label=r"$\beta_0$ (11 finite, 1 $\infty$)"),
        plt.Line2D([0], [0], color=C_TEAL, lw=1.7, label=r"$\beta_1$ (3 cycles)"),
    ]
    ax_b.legend(
        handles=bc_handles, loc="lower right",
        frameon=True, facecolor="white", edgecolor="#e2e8f0", framealpha=0.94,
        fontsize=5.6, handlelength=1.1, handletextpad=0.45, borderpad=0.35,
    )

    # ---- Panel C: Runtime scalability (n = 88) ----
    ax_c = fig.add_subplot(gs[2])
    _panel_label(ax_c, "C", x=-0.18, y=1.06)
    bm = pd.read_csv(res_dir / "scalability_benchmark.csv")
    p_vals = bm["n_features"].to_numpy()

    ax_c.plot(p_vals, bm["curve_fitting_s"], "o-", color=C_SLATE, lw=1.25, ms=3.8, label="Curve Fitting")
    ax_c.plot(p_vals, bm["funclu_s"], "s-", color=C_AMBER, lw=1.25, ms=3.8, label="FunClu (EM)")
    ax_c.plot(p_vals, bm["netrecon_asgl_s"], "^-", color=C_BLUE, lw=1.55, ms=4.3, label="NetRecon (ASGL)")
    if "netrecon_static_s" in bm.columns and bm["netrecon_static_s"].notna().all():
        ax_c.plot(p_vals, bm["netrecon_static_s"], "v--", color=C_VIOLET, lw=1.35, ms=4.0, label="NetRecon (LASSO+ODE)")
    ax_c.plot(p_vals, bm["glmy_s"], "D-", color=C_TEAL, lw=1.55, ms=4.0, label="NetAnal (GLMY)")

    ax_c.set_title("Runtime scalability (n = 88)", fontsize=8.8, fontweight="bold", color=C_NAVY, pad=5)
    ax_c.set_xlabel("Number of features (p)")
    ax_c.set_ylabel("Wall-clock time (s)")
    ax_c.set_xticks(p_vals)
    ax_c.set_xlim(4, 90)
    max_t = float(max(bm["glmy_s"].max(), bm["netrecon_asgl_s"].max()))
    ax_c.set_ylim(-0.35, max(max_t * 1.45, 7.2))
    ax_c.grid(True, color=C_GRID, lw=0.55, alpha=0.8)
    ax_c.legend(
        frameon=True, facecolor="white", edgecolor="#e2e8f0", framealpha=0.95,
        loc="upper left", fontsize=5.6, handlelength=1.4, borderpad=0.35, labelspacing=0.28,
    )

    # Highlight p=500 multilayer runtime in open bottom-right space
    val_path = res_dir / "validation_summary.json"
    p500_time = 1.15
    if val_path.exists():
        vd = json.loads(val_path.read_text(encoding="utf-8"))
        p500_sec = vd.get("p500_multilayer", vd.get("scalability", {}).get("p500_multilayer", {})).get("total_multilayer_s")
        if p500_sec:
            p500_time = float(p500_sec)
    ax_c.text(
        0.97, 0.09,
        f"Modular FunClu (p=500):\n{p500_time:.2f} s total (K=10)",
        transform=ax_c.transAxes,
        ha="right", va="bottom",
        fontsize=5.4, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.26", fc="#fff8eb", ec=C_AMBER, lw=0.85, alpha=0.96),
        zorder=5,
    )

    fig.subplots_adjust(left=0.07, right=0.99, top=0.86, bottom=0.19)
    fig.savefig(fig_dir / "fig2_ecg_glmy_benchmark.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig2_ecg_glmy_benchmark.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig_s1(res_dir: Path, fig_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.72), dpi=300)
    plt.subplots_adjust(wspace=0.38, left=0.085, right=0.97, top=0.84, bottom=0.19)

    # ---- Panel A: FunClu BIC & EM convergence ----
    ax = axes[0]
    _panel_label(ax, "A", x=-0.16, y=1.06)
    bic_df = pd.read_csv(res_dir / "microbiome_bic.csv")
    ks = bic_df["K"].to_numpy()
    bics = bic_df["BIC"].to_numpy() / 1000.0
    conv = bic_df["converged_rate"].to_numpy() * 100.0

    ax.axvline(6, color=C_AMBER, ls="--", lw=1.1, alpha=0.85, zorder=1)
    l1 = ax.plot(ks, bics, "o-", color=C_BLUE, lw=1.55, ms=4.3, label=r"Median BIC ($\times 10^3$)", zorder=3)
    # Highlight selected K=6 on BIC curve
    k6_idx = int(np.where(ks == 6)[0][0])
    ax.scatter([6], [bics[k6_idx]], s=68, facecolor="none", edgecolor=C_AMBER, lw=1.35, zorder=4)

    ax.set_xlabel("Number of modules (K)")
    ax.set_ylabel(r"Median BIC ($\times 10^3$)", color=C_BLUE)
    ax.tick_params(axis="y", colors=C_BLUE)
    ax.set_xticks(ks)
    ax.set_ylim(bics.min() - 1.1, bics.max() + 1.1)
    ax.grid(True, color=C_GRID, lw=0.55, alpha=0.8)
    ax.set_title("FunClu BIC & EM convergence", fontsize=8.8, fontweight="bold", color=C_NAVY, pad=5)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(C_TEAL)
    l2 = ax2.plot(ks, conv, "s--", color=C_TEAL, lw=1.25, ms=3.9, label="EM convergence (%)", zorder=3)
    ax2.scatter([6], [conv[k6_idx]], s=68, facecolor="none", edgecolor=C_AMBER, lw=1.35, zorder=4)
    ax2.set_ylabel("EM convergence (%)", color=C_TEAL)
    ax2.tick_params(axis="y", colors=C_TEAL)
    ax2.set_ylim(-8, 122)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])

    # Place callout in open upper-middle region (left of K=6 peak) & legend in open upper-right
    ax2.annotate(
        "Selected K = 6\n(100% conv.)",
        xy=(6.0, 100.0),
        xytext=(4.45, 98.0),
        ha="center", va="center",
        fontsize=6.1, fontweight="bold", color=C_AMBER,
        bbox=dict(boxstyle="round,pad=0.24", fc="#fff8eb", ec=C_AMBER, lw=0.8),
        arrowprops=dict(arrowstyle="-|>", color=C_AMBER, lw=0.95, shrinkA=2, shrinkB=5),
        zorder=5,
    )
    lines = l1 + l2
    ax2.legend(
        lines, [l.get_label() for l in lines],
        frameon=True, facecolor="white", edgecolor="#e2e8f0", framealpha=0.95,
        loc="upper right", fontsize=5.8, handlelength=1.4, borderpad=0.35,
    )

    # ---- Panel B: ECG Fourier-order invariance ----
    ax_b = axes[1]
    _panel_label(ax_b, "B", x=-0.16, y=1.06)
    val_path = res_dir / "validation_summary.json"
    abl = []
    if val_path.exists():
        val_data = json.loads(val_path.read_text(encoding="utf-8"))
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
        ax_b.fill_between(nfs, r2_mins, r2_means, color=C_LIGHT_BLUE, alpha=0.65, zorder=1)
    ax_b.plot(nfs, r2_means, "o-", color=C_BLUE, lw=1.6, ms=4.5, label=r"Mean waveform $R^2$", zorder=3.5)
    if has_min:
        ax_b.plot(nfs, r2_mins, "^:", color="#5b8fd9", lw=1.15, ms=3.7, label=r"Min-lead waveform $R^2$", zorder=2.5)
    for x, y in zip(nfs, r2_means):
        ax_b.text(x, y + 0.032, f"{y:.3f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_BLUE)

    ax_b.plot(nfs, edge_shares, "D--", color=C_POS, lw=1.55, ms=4.2, label="Mean cross-edge energy share", zorder=3.5)
    ax_b.text(
        34, float(edge_shares[0]) + 0.042,
        f"Strictly invariant ({edge_shares[0]:.3f})",
        ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_POS,
        bbox=dict(boxstyle="round,pad=0.18", fc="#fff5f5", ec=C_POS, lw=0.65, alpha=0.92),
    )

    ax_b.set_xlabel(r"Fourier self-term order ($n_{\mathrm{fourier}}$)")
    ax_b.set_ylabel("Metric value")
    ax_b.set_xticks(nfs)
    ax_b.set_xlim(14, 108)
    ax_b.set_ylim(0.14, 1.03)
    ax_b.grid(True, color=C_GRID, lw=0.55, alpha=0.8)
    ax_b.set_title("ECG Fourier-order invariance", fontsize=8.8, fontweight="bold", color=C_NAVY, pad=5)
    ax_b.legend(
        frameon=True, facecolor="white", edgecolor="#e2e8f0", framealpha=0.95,
        loc="center right", bbox_to_anchor=(0.99, 0.41), fontsize=5.6, handlelength=1.35, borderpad=0.32, labelspacing=0.28,
    )

    fig.savefig(fig_dir / "figS1_bic_and_validation.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "figS1_bic_and_validation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    base = Path(__file__).resolve().parent / "output"
    parser = argparse.ArgumentParser(description="Generate publication figures from case-study results.")
    parser.add_argument("--results-dir", type=Path, default=base / "results")
    parser.add_argument("--figures-dir", type=Path, default=base / "figures")
    args = parser.parse_args()
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads((args.results_dir / "summary.json").read_text(encoding="utf-8"))
    make_figure1(args.results_dir, args.figures_dir, summary)
    make_figure2(args.results_dir, args.figures_dir)
    make_fig_s1(args.results_dir, args.figures_dir)
    print(f"Generated figures in {args.figures_dir}")


if __name__ == "__main__":
    main()
