"""Build editable HTML matrices for multilayer networks and condition comparisons."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.resources import files

import numpy as np
import pandas as pd

from . import interactive as idop


PANEL_BORDER = "#D5DCE4"
HEADER_COLOR = "#F2F5F8"
LABEL_COLOR = "#192936"
DEFAULT_EDGE_CURVATURE_SCALE = 1.5


@dataclass(frozen=True)
class _MatrixRow:
    """Panel data and shared layout scales for one row of the overview."""

    module: str | None
    panels: list[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None]
    radius: float
    width_levels: tuple[float, float]


def _network_data(matrix, layout_key):
    frame = matrix.copy()
    frame.index = frame.index.map(lambda node: str(node).strip())
    frame.columns = frame.columns.map(lambda node: str(node).strip())
    if (
        frame.empty or not frame.index.is_unique or not frame.columns.is_unique
        or "" in frame.index or set(frame.index) != set(frame.columns)
    ):
        raise ValueError(f"{layout_key} 的邻接矩阵须为方阵，且行列使用相同的唯一节点名。")

    modules = frame.index.tolist()
    edges = idop.network_edges_from_adjacency(frame)
    return modules, edges.loc[np.isfinite(edges["weight"])]


def _prepare_panel(matrix, layout_key, max_edges):
    modules, edges = _network_data(matrix, layout_key)
    degree = idop.make_degree(edges, modules=modules)
    layout = idop._build_ring_layout(degree, layout_key, modules=modules)
    display = idop._select_display_edges(edges)
    if max_edges is not None:
        display = display.head(max_edges)
    return layout, display, edges


def _panel_node_diameters(layout: pd.DataFrame) -> dict[str, float]:
    """Return node diameters in points for a panel's shared ring layout."""
    node_scale = min(0.30, 1.15 / np.sqrt(len(layout)))
    return {
        row.module: node_scale * idop._node_diameter(row.ring_number)
        for row in layout.itertuples(index=False)
    }


def _prepare_matrix(
    inter_cluster: Mapping[str, pd.DataFrame],
    intra_cluster: Mapping[str, Mapping[str, pd.DataFrame]],
    conditions: Sequence[str] | None,
    modules: Sequence[str] | None,
    max_edges_per_panel: int | None,
) -> tuple[list[str], list[_MatrixRow]]:
    """Prepare the panel layouts and per-row shared scales for the overview."""
    available = list(dict.fromkeys([*inter_cluster, *intra_cluster]))
    columns = list(conditions) if conditions is not None else available
    if not columns or len(columns) != len(set(columns)) or set(columns) - set(available):
        raise ValueError(f"条件须互不重复且来自输入。可用条件：{', '.join(available)}")
    if max_edges_per_panel is not None and max_edges_per_panel < 1:
        raise ValueError("每格最多边数须为正整数。")

    module_names = set()
    built_modules = set()
    panel_matrix = {}
    for condition in columns:
        inter = inter_cluster.get(condition)
        if inter is not None:
            panel_matrix[(None, condition)] = inter
            module_names.update(str(node).strip() for node in inter.index)
        for module, frame in intra_cluster.get(condition, {}).items():
            module_names.add(module)
            built_modules.add(module)
            panel_matrix[(module, condition)] = frame

    rows = list(modules) if modules is not None else idop.sort_modules(built_modules)
    if len(rows) != len(set(rows)) or set(rows) - module_names:
        raise ValueError(f"模块须互不重复且来自输入。可用模块：{', '.join(idop.sort_modules(module_names))}")

    matrix = []
    for module in [None, *rows]:
        # 每行使用同一布局种子，降低跨条件比较时的无关旋转和抖动。
        key = "inter-module" if module is None else module
        panels = [
            _prepare_panel(panel_matrix[(module, condition)], key, max_edges_per_panel)
            if (module, condition) in panel_matrix else None
            for condition in columns
        ]
        present = [panel for panel in panels if panel is not None]
        bound = max(
            (panel[0][["x", "y"]].abs().to_numpy().max() for panel in present),
            default=0.0,
        )
        radius = max(4.0, 1.42 * bound)
        pooled = pd.concat([panel[2] for panel in present], ignore_index=True) if present else pd.DataFrame()
        matrix.append(_MatrixRow(module, panels, radius, idop._edge_width_levels(pooled)))
    return columns, matrix


def build_multilayer_html(
    inter_cluster: Mapping[str, pd.DataFrame],
    intra_cluster: Mapping[str, Mapping[str, pd.DataFrame]],
    *,
    conditions: Sequence[str] | None = None,
    modules: Sequence[str] | None = None,
    max_edges_per_panel: int | None = None,
    labels: Mapping[str, str] | None = None,
) -> str:
    """Render the two-layer IDOP network overview in an editable HTML matrix."""
    columns, rows = _prepare_matrix(inter_cluster, intra_cluster, conditions, modules, max_edges_per_panel)
    return _render_matrix(columns, rows, labels)


def build_condition_comparison_html(
    networks: Mapping[str, pd.DataFrame],
    *,
    labels: Mapping[str, str] | None = None,
) -> str:
    """Align shared nodes and encode all directed interactions on one weight scale."""
    if len(networks) < 2:
        raise ValueError("At least two conditions are required for comparison.")
    inputs = [_network_data(matrix, name) for name, matrix in networks.items()]
    names = list(dict.fromkeys(node for modules, _ in inputs for node in modules))
    pooled = pd.concat([edges for _, edges in inputs], ignore_index=True)
    degree = idop.make_degree(pooled, modules=names)
    layout = idop._build_ring_layout(degree, "condition-comparison", modules=names)
    radius = max(4.0, 1.42 * layout[["x", "y"]].abs().to_numpy().max())
    # One logical row keeps the scale fixed even when the HTML wraps the panels.
    panels = []
    for modules, edges in inputs:
        visible = layout.loc[layout["module"].isin(modules)]
        ordered = edges.sort_values("weight", key=abs, ascending=False)
        panels.append((visible, ordered, edges))
    row = _MatrixRow(None, panels, radius, idop._edge_width_levels(pooled))
    return _render_matrix(list(networks), [row], labels, comparison=True)


def _render_matrix(columns, rows, labels, *, comparison=False) -> str:
    payload = {
        "comparison": comparison,
        "columns": columns,
        "rows": [
            {
                "module": row.module,
                "radius": row.radius,
                "maxWeight": max(
                    (float(panel[2]["weight"].abs().max()) for panel in row.panels
                     if panel is not None and not panel[2].empty),
                    default=0.0,
                ),
                "panels": [_panel_data(panel, row.width_levels) for panel in row.panels],
            }
            for row in rows
        ],
        "colors": {
            "border": PANEL_BORDER,
            "header": HEADER_COLOR,
            "heading": LABEL_COLOR,
            "positive": idop.POSITIVE_EDGE_COLOR,
            "negative": idop.NEGATIVE_EDGE_COLOR,
            "nodeOutline": idop.NODE_EDGE_COLOR,
            "label": idop.TEXT_COLOR,
        },
        "labels": dict(labels or {}),
    }
    # Escape the HTML raw-text delimiter in uploaded condition, module and node names.
    content = json.dumps(payload, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    template = files(__package__).joinpath("multilayer_matrix.html").read_text(encoding="utf-8")
    return template.replace("__MATRIX_DATA__", content)


def _panel_data(
    panel: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None,
    width_levels: tuple[float, float],
) -> dict | None:
    """Serialize one panel's initial positions, visual encodings and directed edges."""
    if panel is None:
        return None

    layout, display, _ = panel
    diameters = _panel_node_diameters(layout)
    pairs = set(zip(display["source"], display["target"]))
    return {
        "nodes": [
            {
                "name": node.module,
                "x": float(node.x),
                "y": float(node.y),
                "radius": float(diameters[node.module] * 2 / 3),  # points of diameter to pixels of radius
                "color": idop._ring_color(node.ring_number),
            }
            for node in layout.itertuples(index=False)
        ],
        "edges": [
            {
                "source": edge.source,
                "target": edge.target,
                "weight": float(edge.weight),
                "width": 0.8 * idop._edge_width(abs(edge.weight), *width_levels),
                "curve": DEFAULT_EDGE_CURVATURE_SCALE * idop._edge_curvature(
                    edge.source, edge.target, (edge.target, edge.source) in pairs,
                ),
            }
            for edge in display.iloc[::-1].itertuples(index=False)
        ],
    }
