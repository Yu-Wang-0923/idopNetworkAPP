"""Functional Clustering 可视化模块（BIC 肘部图）。"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

font_prop = None  # Set by application layer for CJK font support


def _set_chinese_axes(ax: plt.Axes) -> None:
    """让 tick 使用项目中文字体。"""
    if font_prop is None:
        return
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontproperties(font_prop)


def plot_bic_elbow(
    *,
    bic_results,  # pd.DataFrame
    best_K: Optional[int] = None,
    candidate_Ks: Optional[Sequence[int]] = None,
    auto_select_best: bool = True,
    figsize: Tuple[float, float] = (8.0, 5.0),
    dpi: int = 200,
    show_in_streamlit: bool = False,
    title: str = "BIC Elbow Plot",
    xlabel: str = "Number of clusters (K)",
    ylabel: str = "BIC",
    best_k_color: str = "#e74c3c",
    line_color: str = "#2c3e50",
    marker_color: str = "#2c3e50",
) -> Figure:
    """BIC elbow plot for choosing the optimal number of clusters.

    Plots BIC vs K as a connected line with circular markers.  The best K
    (lowest BIC) is highlighted with a distinct marker and annotation.

    Args:
        bic_results: DataFrame with columns ``K`` and ``BIC`` (from
            :func:`~idopnetwork.clustering.funclu.compute_bic_scores`).
        best_K: K value to highlight.  If *None*, auto-selected from
            the minimum BIC among converged rows.
        candidate_Ks: Optional K values to mark as checkmark-like candidates.
        auto_select_best: If False, do not auto-highlight a best K when
            ``best_K`` is None.
        figsize: Figure size in inches.
        dpi: Figure resolution.
        show_in_streamlit: If *True*, render via ``st.pyplot`` and also
            return the Figure.
        title: Plot title.
        xlabel: X-axis label.
        ylabel: Y-axis label.
        best_k_color: Color for the best-K marker and annotation.
        line_color: Color for the BIC line.
        marker_color: Fill color for the regular BIC markers.

    Returns:
        Matplotlib Figure.
    """
    df = bic_results
    df_valid = df.dropna(subset=["BIC"]).copy()
    if df_valid.empty:
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        ax.text(0.5, 0.5, "No valid BIC results", ha="center", va="center",
                transform=ax.transAxes, fontproperties=font_prop)
        if show_in_streamlit:
            import streamlit as st
            st.pyplot(fig, use_container_width=True)
        return fig

    ks = df_valid["K"].values.astype(int)
    bics = df_valid["BIC"].values

    if best_K is None and auto_select_best:
        converged = df_valid[df_valid["converged"] == True]
        if not converged.empty:
            best_K = int(converged.loc[converged["BIC"].idxmin(), "K"])
        else:
            best_K = int(ks[bics.argmin()])

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    ax.plot(ks, bics, "-o", color=line_color, markerfacecolor=marker_color,
            markersize=8, linewidth=2, zorder=2, label="BIC")

    candidate_set = {int(k) for k in (candidate_Ks or [])}
    candidate_x = [int(k) for k in ks if int(k) in candidate_set]
    candidate_y = [bics[ks.tolist().index(k)] for k in candidate_x]
    if candidate_x:
        ax.plot(
            candidate_x,
            candidate_y,
            "o",
            color=best_k_color,
            markersize=11,
            zorder=3,
            label="Checkmark candidates",
        )

    if best_K is not None and int(best_K) in ks.tolist():
        best_k_int = int(best_K)
        best_bic = bics[ks.tolist().index(best_k_int)]
        ax.plot([best_k_int], [best_bic], "o", color=best_k_color,
                markersize=14, zorder=4)
        ax.annotate(
            f"Best K={best_k_int}",
            xy=(best_k_int, best_bic),
            xytext=(best_k_int + 1.2, best_bic),
            fontsize=11,
            fontweight="bold",
            color=best_k_color,
            fontproperties=font_prop,
            arrowprops=dict(arrowstyle="->", color=best_k_color, lw=1.5),
        )

    ax.set_xlabel(xlabel, fontproperties=font_prop)
    ax.set_ylabel(ylabel, fontproperties=font_prop)
    ax.set_title(title, fontweight="bold", fontproperties=font_prop)
    ax.set_xticks(ks)
    ax.grid(True, linestyle=":", alpha=0.5)
    _set_chinese_axes(ax)

    fig.tight_layout()

    if show_in_streamlit:
        import streamlit as st
        st.pyplot(fig, use_container_width=True)
    return fig
