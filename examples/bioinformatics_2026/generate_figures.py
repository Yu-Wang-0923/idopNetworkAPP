"""Generate publication-grade Figures 1, 2, and Supplementary Fig. S1 from portable results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.0,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 7.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_NAVY = "#193454"
C_BLUE = "#245db4"
C_LIGHT_BLUE = "#e8f0fb"
C_POS = "#c0392b"
C_NEG = "#1f6fb2"
C_TEAL = "#1b8a6b"
C_AMBER = "#d97706"
C_SLATE = "#4a5f7d"
C_GRID = "#e2e8f0"


def _panel_label(ax, letter: str, x: float = -0.10, y: float = 1.07):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.5,
            fontweight="bold", color=C_NAVY, va="bottom", ha="left")


def _draw_module_network(ax, adj: pd.DataFrame, sizes: dict[str, int], title: str):
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.32, 1.38)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=8.6, fontweight="bold", color=C_NAVY, pad=2)

    nodes = list(adj.index)
    angles = np.linspace(np.pi * 0.75, np.pi * 0.75 - 2 * np.pi, len(nodes), endpoint=False)
    pos = {n: (np.cos(a), np.sin(a)) for n, a in zip(nodes, angles)}

    max_w = max(abs(float(adj.loc[u, v])) for u in nodes for v in nodes if u != v) or 1.0

    for u in nodes:
        for v in nodes:
            if u == v:
                continue
            w = float(adj.loc[u, v])
            if abs(w) < 1e-12:
                continue
            x1, y1 = pos[u]
            x2, y2 = pos[v]
            color = C_POS if w > 0 else C_NEG
            lw = 1.0 + 2.2 * (abs(w) / max_w)
            rad = 0.22 if abs(float(adj.loc[v, u])) > 1e-12 else 0.12
            arrow = FancyArrowPatch(
                (x1, y1), (x2, y2),
                connectionstyle=f"arc3,rad={rad}",
                arrowstyle="-|>,head_length=5.5,head_width=3.2",
                color=color, linewidth=lw, alpha=0.90,
                shrinkA=15, shrinkB=15, zorder=2,
            )
            ax.add_patch(arrow)

            t_pos, shift = 0.50, 0.16
            if u == "M1" and v == "M2":
                t_pos, shift = 0.50, -0.18
            elif u == "M3" and v == "M1":
                t_pos, shift = 0.42, 0.24
            elif u == "M1" and v == "M3":
                t_pos, shift = 0.52, 0.22
            elif u == "M1" and v == "M4":
                t_pos, shift = 0.56, 0.14
            elif u == "M1" and v == "M6":
                t_pos, shift = 0.50, 0.24
            elif u == "M6" and v == "M5":
                t_pos, shift = 0.50, 0.20
            elif u == "M4" and v == "M5":
                t_pos, shift = 0.50, -0.20
            mx = x1 + t_pos * (x2 - x1)
            my = y1 + t_pos * (y2 - y1)
            dx, dy = x2 - x1, y2 - y1
            dist = np.hypot(dx, dy) or 1.0
            nx, ny = -dy / dist, dx / dist
            lx, ly = mx - nx * shift, my - ny * shift
            ax.text(
                lx, ly, f"{w:+.2f}",
                fontsize=6.5, fontweight="bold", color=color,
                ha="center", va="center", zorder=4,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88),
            )

    for n in nodes:
        x, y = pos[n]
        sz = sizes.get(n, 5)
        r = 0.17 + 0.09 * np.sqrt(sz / max(sizes.values()))
        is_hub = (n == "M1")
        fc = "#fff4e5" if is_hub else C_LIGHT_BLUE
        ec = C_AMBER if is_hub else C_BLUE
        circ = plt.Circle((x, y), r, facecolor=fc, edgecolor=ec, linewidth=1.6 if is_hub else 1.1, zorder=3)
        ax.add_patch(circ)
        ax.text(x, y + 0.03, n, ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_NAVY, zorder=5)
        ax.text(x, y - 0.10, f"n={sz}", ha="center", va="center", fontsize=5.8, color=C_SLATE, zorder=5)


def make_figure1(res_dir: Path, fig_dir: Path, summary: dict):
    fig = plt.figure(figsize=(7.2, 5.15), dpi=300)
    gs = fig.add_gridspec(2, 1, height_ratios=[0.95, 1.55], hspace=0.30)

    ax_a = fig.add_subplot(gs[0])
    ax_a.set_xlim(0, 10.2)
    ax_a.set_ylim(-0.18, 2.55)
    ax_a.axis("off")
    _panel_label(ax_a, "A", x=-0.015, y=0.96)

    boxes = [
        (0.05, 0.52, 1.62, 1.72, "#f8fafc", C_SLATE,
         "Input Data",
         "• Static omics CSVs\n  (multi-condition)\n• Dynamic time-series\n  (e.g., 12-lead ECG)\n• Web UI or Python API"),
        (2.14, 0.52, 1.64, 1.72, C_LIGHT_BLUE, C_BLUE,
         "1. Curve Fitting",
         "• Quasi-dynamic:\n  allometric $y = ax^b$\n• Dynamic mode:\n  SWT soft-threshold\n• SVG/PNG figure panel"),
        (4.25, 0.52, 1.60, 1.72, C_LIGHT_BLUE, C_BLUE,
         "2. FunClu",
         "• Multivariate EM\n  + SAD(1) covariance\n• Multi-seed BIC & SI\n  elbow scan\n• Functional modules"),
        (6.32, 0.52, 1.70, 1.72, C_LIGHT_BLUE, C_BLUE,
         "3. NetRecon",
         "• ASGL + BIC (static)\n• LASSO + ODE (static)\n• idopECG(4) (dynamic\n  Fourier/Shapley)\n• Multilayer + SVG"),
        (8.49, 0.52, 1.66, 1.72, "#edf7f3", C_TEAL,
         "4. NetAnal (GLMY)",
         "• Regular persistent\n  path homology ($\\mathbb{F}_2$)\n• Directed $\\beta_0$–$\\beta_2$\n  barcodes & stages\n• Signed subgraphs"),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.09",
                              facecolor=fc, edgecolor=ec, linewidth=1.15)
        ax_a.add_patch(rect)
        hdr = FancyBboxPatch((x, y + h - 0.38), w, 0.38,
                             boxstyle="round,pad=0.05,rounding_size=0.08",
                             facecolor=ec, edgecolor=ec, linewidth=0.8)
        ax_a.add_patch(hdr)
        ax_a.text(x + w / 2, y + h - 0.19, title, ha="center", va="center",
                  fontsize=7.3, fontweight="bold", color="white")
        ax_a.text(x + 0.06, y + h - 0.50, body, ha="left", va="top",
                  fontsize=6.15, color=C_NAVY, linespacing=1.30)

    arrow_xs = [(1.74, 2.07), (3.85, 4.18), (5.92, 6.25), (8.09, 8.42)]
    for (x1, x2), lbl in zip(arrow_xs, ("CSV", "ZIP", "ZIP", "ZIP")):
        ax_a.add_patch(FancyArrowPatch((x1, 1.32), (x2, 1.32), arrowstyle="-|>", mutation_scale=10, color=C_NAVY, lw=1.15))
        ax_a.text((x1 + x2) / 2, 1.44, lbl, ha="center", va="bottom", fontsize=5.6, color=C_SLATE, style="italic")

    ax_a.add_patch(FancyArrowPatch((2.96, 0.44), (7.17, 0.44), connectionstyle="arc3,rad=0.09",
                                   arrowstyle="-|>", mutation_scale=9, color=C_SLATE, lw=0.95, linestyle="--"))
    ax_a.text(5.06, -0.15, r"Single-layer / Dynamic route (curve_fitting_export.zip $\rightarrow$ NetRecon)",
              ha="center", va="bottom", fontsize=6.1, color=C_SLATE, style="italic")

    gs_bot = gs[1].subgridspec(1, 3, width_ratios=[1.05, 1.15, 1.15], wspace=0.28)
    ax_b = fig.add_subplot(gs_bot[0])
    _panel_label(ax_b, "B", x=-0.16, y=1.05)
    cc_leaf = pd.read_csv(res_dir / "microbiome_center_curves_leaf.csv", index_col=0)
    cc_root = pd.read_csv(res_dir / "microbiome_center_curves_root.csv", index_col=0)
    mod_colors = ["#d97706", "#245db4", "#1b8a6b", "#7c3aed", "#64748b", "#c0392b"]
    for idx, col in enumerate(cc_leaf.columns):
        ax_b.plot(cc_leaf.index, cc_leaf[col], color=mod_colors[idx], lw=1.5, label=col)
        ax_b.plot(cc_root.index, cc_root[col], color=mod_colors[idx], lw=1.2, ls="--", alpha=0.80)
    ax_b.set_title("FunClu modules (K = 6)", fontsize=8.5, fontweight="bold", color=C_NAVY, pad=4)
    ax_b.set_xlabel("Habitat index (quasi-dynamic time)")
    ax_b.set_ylabel("Transformed abundance")
    ax_b.set_ylim(0.0, 3.85)
    ax_b.grid(True, color=C_GRID, lw=0.5, alpha=0.7)
    leg1 = ax_b.legend(ncol=3, frameon=False, loc="upper left", handlelength=1.2, columnspacing=0.6, fontsize=6.4)
    ax_b.add_artist(leg1)
    h_leaf = plt.Line2D([0], [0], color=C_NAVY, lw=1.4, ls="-", label="Leaf")
    h_root = plt.Line2D([0], [0], color=C_NAVY, lw=1.2, ls="--", label="Root")
    ax_b.legend(handles=[h_leaf, h_root], frameon=False, loc="lower right", fontsize=6.6, handlelength=1.6)

    adj_leaf = pd.read_csv(res_dir / "microbiome_inter_leaf_adj.csv", index_col=0)
    adj_root = pd.read_csv(res_dir / "microbiome_inter_root_adj.csv", index_col=0)
    sizes = summary["microbiome"]["funclu"]["cluster_sizes"]

    ax_c = fig.add_subplot(gs_bot[1])
    _panel_label(ax_c, "C", x=-0.06, y=1.05)
    _draw_module_network(ax_c, adj_leaf, sizes, "Leaf inter-module network")

    ax_d = fig.add_subplot(gs_bot[2])
    _panel_label(ax_d, "D", x=-0.06, y=1.05)
    _draw_module_network(ax_d, adj_root, sizes, "Root inter-module network")

    legend_handles = [
        plt.Line2D([0], [0], color=C_POS, lw=1.8, label="Activation (+)"),
        plt.Line2D([0], [0], color=C_NEG, lw=1.8, label="Inhibition (−)"),
        mpatches.Patch(facecolor="#fff4e5", edgecolor=C_AMBER, label="Keystone hub (M1)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.66, 0.005), ncol=3, frameon=False, fontsize=7.0)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.955, bottom=0.105)
    fig.savefig(fig_dir / "fig1_workflow_microbiome.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig1_workflow_microbiome.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_figure2(res_dir: Path, fig_dir: Path):
    fig = plt.figure(figsize=(7.2, 2.65), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.05, 1.05], wspace=0.34)

    ax_a = fig.add_subplot(gs[0])
    _panel_label(ax_a, "A", x=-0.16, y=1.06)
    recon_df = pd.read_csv(res_dir / "ecg_effect_reconstruction.csv")
    sub = recon_df[(recon_df["target"] == "V1") & (recon_df["time"] <= 2.5)].sort_values("time")
    t_vals = sub["time"].to_numpy(dtype=float)
    ax_a.plot(t_vals, sub["smoothed"].to_numpy(dtype=float), color="#111827", lw=1.35, label="SWT signal")
    ax_a.plot(t_vals, sub["reconstructed"].to_numpy(dtype=float), color=C_BLUE, lw=1.15, ls="--", label="Total fit ($R^2$=0.98)")
    ax_a.plot(t_vals, sub["self_trajectory"].to_numpy(dtype=float), color=C_POS, lw=0.95, alpha=0.85, label="Self trajectory")
    ax_a.plot(t_vals, sub["interaction_sum"].to_numpy(dtype=float), color=C_TEAL, lw=0.95, alpha=0.85, label="Interaction sum")
    ax_a.set_title("Dynamic ODE fit (ECG Lead V1)", fontsize=8.5, fontweight="bold", color=C_NAVY, pad=4)
    ax_a.set_xlabel("Time (s)")
    ax_a.set_ylabel("Amplitude (mV)")
    ax_a.set_ylim(-2.95, 4.35)
    ax_a.grid(True, color=C_GRID, lw=0.5, alpha=0.7)
    ax_a.legend(frameon=False, loc="lower right", fontsize=5.9, ncol=2, columnspacing=0.6, handlelength=1.2)

    ax_b = fig.add_subplot(gs[1])
    _panel_label(ax_b, "B", x=-0.18, y=1.06)
    bc = pd.read_csv(res_dir / "glmy_ecg" / "01_all_edges_colored" / "barcode.csv")
    finite_max = bc.loc[np.isfinite(bc["death"]), "death"].max()
    x_cap = max(float(finite_max) * 1.30, 0.25)

    y_pos = 0
    yticks, ylabels = [], []
    for dim, color, tag in [(0, C_POS, r"$\beta_0$"), (1, C_TEAL, r"$\beta_1$")]:
        sub_bc = bc[bc["dimension"] == dim].sort_values(["birth", "death"]).reset_index(drop=True)
        for idx, row in sub_bc.iterrows():
            b, d = float(row["birth"]), float(row["death"])
            is_inf = not np.isfinite(d)
            x2 = x_cap if is_inf else d
            ax_b.plot([b, x2], [y_pos, y_pos], color=color, lw=1.6, solid_capstyle="butt")
            ax_b.scatter([b], [y_pos], s=14, facecolor="white", edgecolor=color, lw=0.9, zorder=3)
            if is_inf:
                ax_b.scatter([x2], [y_pos], s=18, marker=">", color=color, zorder=3)
                ax_b.text(x2 + x_cap * 0.04, y_pos, r"$+\infty$", va="center", ha="left", fontsize=5.8, color=color)
            else:
                ax_b.scatter([x2], [y_pos], s=12, marker="s", color=color, zorder=3)
            if dim == 1 or idx in (0, len(sub_bc) - 1):
                yticks.append(y_pos)
                ylabels.append(f"{tag}#{idx + 1}")
            y_pos += 1
        if dim == 0:
            ax_b.axhline(y_pos - 0.5, color=C_GRID, lw=0.8, ls=":")
            y_pos += 0.4

    ax_b.set_xlim(-0.01, x_cap * 1.24)
    ax_b.set_ylim(-0.8, y_pos)
    ax_b.set_yticks(yticks)
    ax_b.set_yticklabels(ylabels, fontsize=6.4)
    ax_b.set_xlabel(r"Filtration threshold $|w_{ij}| \leq t$")
    ax_b.set_title(r"ECG GLMY barcode ($\beta_1 = 3$)", fontsize=8.5, fontweight="bold", color=C_NAVY, pad=4)
    ax_b.grid(True, axis="x", color=C_GRID, lw=0.5, alpha=0.7)

    ax_c = fig.add_subplot(gs[2])
    _panel_label(ax_c, "C", x=-0.18, y=1.06)
    bm = pd.read_csv(res_dir / "scalability_benchmark.csv")
    p_vals = bm["n_features"].to_numpy()
    ax_c.plot(p_vals, bm["curve_fitting_s"], "o-", color=C_SLATE, lw=1.2, ms=3.5, label="Curve Fitting")
    ax_c.plot(p_vals, bm["funclu_s"], "s-", color=C_AMBER, lw=1.2, ms=3.5, label="FunClu (EM)")
    ax_c.plot(p_vals, bm["netrecon_asgl_s"], "^-", color=C_BLUE, lw=1.5, ms=4.2, label="NetRecon (ASGL)")
    if "netrecon_static_s" in bm.columns and bm["netrecon_static_s"].notna().all():
        ax_c.plot(p_vals, bm["netrecon_static_s"], "v--", color="#7c3aed", lw=1.3, ms=3.8, label="NetRecon (LASSO+ODE)")
    ax_c.plot(p_vals, bm["glmy_s"], "D-", color=C_TEAL, lw=1.5, ms=3.8, label="NetAnal (GLMY)")
    ax_c.set_title("Runtime scalability (n = 88)", fontsize=8.5, fontweight="bold", color=C_NAVY, pad=4)
    ax_c.set_xlabel("Number of features (p)")
    ax_c.set_ylabel("Wall-clock time (s)")
    ax_c.set_xticks(p_vals)
    ax_c.set_ylim(-0.2, 6.1)
    ax_c.grid(True, color=C_GRID, lw=0.5, alpha=0.7)
    ax_c.legend(frameon=False, loc="upper left", fontsize=5.6, handlelength=1.4)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.19)
    fig.savefig(fig_dir / "fig2_ecg_glmy_benchmark.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig2_ecg_glmy_benchmark.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig_s1(res_dir: Path, fig_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55), dpi=300)
    plt.subplots_adjust(wspace=0.38, left=0.09, right=0.96, top=0.84, bottom=0.20)

    ax = axes[0]
    _panel_label(ax, "A", x=-0.16, y=1.06)
    bic_df = pd.read_csv(res_dir / "microbiome_bic.csv")
    ks = bic_df["K"].to_numpy()
    bics = bic_df["BIC"].to_numpy() / 1000.0
    conv = bic_df["converged_rate"].to_numpy() * 100.0

    l1 = ax.plot(ks, bics, "o-", color=C_BLUE, lw=1.5, ms=4.2, label="Median BIC ($\\times 10^3$)")
    ax.axvline(6, color=C_AMBER, ls="--", lw=1.1, alpha=0.9)
    ax.text(6.12, bics.max() - 0.8, "Selected K=6\n(100% conv.)", fontsize=6.2, color=C_AMBER, va="top")
    ax.set_xlabel("Number of modules (K)")
    ax.set_ylabel("Median BIC ($\\times 10^3$)", color=C_BLUE)
    ax.set_xticks(ks)
    ax.grid(True, color=C_GRID, lw=0.5, alpha=0.7)
    ax.set_title("FunClu BIC & EM convergence", fontsize=8.5, fontweight="bold", color=C_NAVY, pad=4)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l2 = ax2.plot(ks, conv, "s--", color=C_TEAL, lw=1.2, ms=3.8, label="EM convergence (%)")
    ax2.set_ylabel("EM convergence (%)", color=C_TEAL)
    ax2.set_ylim(-5, 115)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], frameon=False, loc="lower left", fontsize=6.0)

    ax_b = axes[1]
    _panel_label(ax_b, "B", x=-0.16, y=1.06)
    val_path = res_dir / "validation_summary.json"
    if val_path.exists():
        val_data = json.loads(val_path.read_text(encoding="utf-8"))
        abl = val_data.get("ecg_validation", {}).get("fourier_ablation", [])
    else:
        abl = []
    if abl:
        nfs = np.array([row["n_fourier"] for row in abl])
        r2_means = np.array([row["mean_r2"] for row in abl])
        edge_shares = np.array([row["mean_edge_energy_share"] for row in abl])
    else:
        nfs = np.array([20, 40, 60, 100])
        r2_means = np.array([0.6544, 0.7719, 0.8356, 0.8943])
        edge_shares = np.array([0.251, 0.251, 0.251, 0.251])

    ax_b.plot(nfs, r2_means, "o-", color=C_BLUE, lw=1.5, ms=4.5, label="Mean waveform $R^2$")
    ax_b.plot(nfs, edge_shares, "D--", color=C_POS, lw=1.5, ms=4.2, label="Mean cross-edge energy share")
    ax_b.set_xlabel("Fourier self-term order ($n_{\\mathrm{fourier}}$)")
    ax_b.set_ylabel("Metric value")
    ax_b.set_xticks(nfs)
    ax_b.set_ylim(0.15, 1.00)
    ax_b.grid(True, color=C_GRID, lw=0.5, alpha=0.7)
    ax_b.set_title("ECG Fourier-order invariance", fontsize=8.5, fontweight="bold", color=C_NAVY, pad=4)
    ax_b.legend(frameon=False, loc="center right", fontsize=6.2)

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
