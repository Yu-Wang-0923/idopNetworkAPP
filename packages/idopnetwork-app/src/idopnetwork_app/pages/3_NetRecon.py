import io
import zipfile

import numpy as np
import pandas as pd
import streamlit as st

from importlib.resources import files

_ICON = str(files("idopnetwork_app.static.images") / "TSA.png")

# ========== 页面配置 ==========
st.set_page_config(
    page_title="Network Construction",
    page_icon=_ICON,
    layout="wide",
    initial_sidebar_state="auto",
)

from idopnetwork.curve_fitting.fitting import get_power_function_params
from idopnetwork.network.construction import (
    IDOPRegressor,
    align_response_to_design,
    polynomial_basis_expansion,
)
from idopnetwork.network.static_idop import StaticIDOPRegressor
from idopnetwork.network.dynamic_idop import DynamicIDOPRegressor

IDOP_ALGORITHM_ASGL = "asgl"
IDOP_ALGORITHM_STATIC = "static_idop"
IDOP_ALGORITHM_DYNAMIC = "dynamic_idop"

IDOP_ALGORITHM_LABELS = {
    IDOP_ALGORITHM_ASGL: "ASGL + BIC（默认）",
    IDOP_ALGORITHM_STATIC: "LASSO + ODE（静态 idop）",
    IDOP_ALGORITHM_DYNAMIC: "idopECG(4)（动态 / Shapley）",
}

# idopECG(4)：0 表示自动 Fourier 阶数 / 选边滑窗。
DYNAMIC_DEFAULT_FS = 100.0
DYNAMIC_DEFAULT_WINDOW = 0
DYNAMIC_DEFAULT_N_FOURIER = 0


def _make_idop_model(
    *,
    algorithm: str,
    max_order: int,
    nonneg_self: bool,
    max_interactions: int,
    lasso_alpha: float = 0.1,
    lasso_windows: int = 1,
    lasso_threshold: float = 0.5,
    n_fourier: int = DYNAMIC_DEFAULT_N_FOURIER,
    dynamic_window: int = DYNAMIC_DEFAULT_WINDOW,
    dynamic_fs: float = DYNAMIC_DEFAULT_FS,
):
    """按所选算法构造建网模型。

    三条路线：

    - ``asgl``：仓库原有路线（基函数列上沿 alpha 路径的单次 LASSO + cvxpy 约束
      分解 + max_order 的 BIC 网格）；
    - ``static_idop``：原始数据上的多窗口 LASSO（频率阈值）选出支撑集后，使用
      单调状态速率基约束求解器（带独立漂移项、逐条单调与幅度边界约束）做效应分解；
    - ``dynamic_idop``：整段数据、来源信号 Legendre 基、交互优先 Shapley 分摊，
      自身 Fourier 项拟合剩余响应，边权为带独立符号的能量份额。
    """
    if str(algorithm) == IDOP_ALGORITHM_DYNAMIC:
        return DynamicIDOPRegressor(
            n_fourier=None if int(n_fourier) == 0 else int(n_fourier),
            r_legendre=int(max_order),
            window=None if int(dynamic_window) == 0 else int(dynamic_window),
            fs=float(dynamic_fs),
            lasso_alpha=float(lasso_alpha),
            lasso_windows=None if int(lasso_windows) == 0 else int(lasso_windows),
            lasso_threshold=float(lasso_threshold),
            mix=0.5,
            nonneg_self=bool(nonneg_self),
            max_interactions=int(max_interactions),
        )
    if str(algorithm) == IDOP_ALGORITHM_STATIC:
        return StaticIDOPRegressor(
            max_order=int(max_order),
            mix=0.5,
            fix_mix=False,
            nonneg_self=bool(nonneg_self),
            max_interactions=int(max_interactions),
            adaptive_weights=False,
            lasso_alpha=float(lasso_alpha),
            lasso_windows=int(lasso_windows),
            lasso_threshold=float(lasso_threshold),
        )
    return IDOPRegressor(
        max_order=int(max_order),
        mix=0.5,
        fix_mix=False,
        nonneg_self=bool(nonneg_self),
        max_interactions=int(max_interactions),
        adaptive_weights=False,
    )
from idopnetwork.network.plot import (
    plot_effect,
    plot_adjusted_matrix_heatmap,
)
from idopnetwork_app.utils import font_prop, load_css, setup_sidebar, upload_guidance
from idopnetwork_app.i18n import t
from idopnetwork_app.multilayer_workflow import render_multilayer_overview

import streamlit.components.v1 as components


@st.cache_data(show_spinner="正在生成交互式网络图 …")
def _build_interactive_network_html(
    edges: pd.DataFrame,
    modules: tuple,
    title: str,
    renderer_revision: str,
) -> str:
    """生成单文件交互式 HTML（Hub 同心环布局）。

    缓存键包含绘图源码摘要；绘图实现更新后重新生成 HTML。
    """
    import tempfile
    from pathlib import Path

    from idopnetwork.network.interactive import plot_network as plot_network_html

    out_dir = Path(tempfile.mkdtemp(prefix="idop_net_html_"))
    plot_network_html(
        edges,
        str(out_dir / "network.html"),
        title=title,
        group_name=title or "network",
        group_dir=str(out_dir),
        modules=list(modules),
    )
    return (out_dir / "network.html").read_text(encoding="utf-8")


def _render_interactive_network(
    adj_df,
    *,
    key: str,
    target_node: str = "",
    top_edges: int | None = 60,
    title: str | None = None,
) -> None:
    """渲染新版环形布局交互式 HTML 网络图（已取代原静态 matplotlib 网络图）。

    交互式版自带弱边 slider、节点/标签/边缩放与透明度，以及与弱边过滤**严格同步**
    的 in/out-degree 面板，因此不再需要另出静态图。
    """
    from idopnetwork.network.interactive import network_edges_from_adjacency
    from idopnetwork.network import interactive
    from hashlib import sha256
    from pathlib import Path

    edges = network_edges_from_adjacency(
        adj_df, target_node=target_node, top_edges=top_edges,
    )
    if edges.empty:
        st.warning("没有可绘制的边（目标节点可能没有入边，或边权全为 0）。")
        return

    try:
        html = _build_interactive_network_html(
            edges,
            tuple(str(v) for v in adj_df.index),
            title or "network",
            renderer_revision=sha256(Path(interactive.__file__).read_bytes()).hexdigest(),
        )
    except Exception as exc:  # noqa: BLE001
        st.error(f"生成交互式网络图失败：{exc}")
        return

    st.download_button(
        "Download interactive HTML",
        data=html,
        file_name=f"{key}_network.html",
        mime="text/html",
        key=f"{key}_dl",
    )
    components.html(html, height=950, scrolling=True)


# ========== 加载 CSS ==========
load_css()
setup_sidebar()

# ========== 登录门禁 ==========
if not st.session_state.get("logged_in", False):
    st.warning(t("auth.login_required"))
    st.stop()

# ========== 页面标题 ==========
st.title("Network Construction")

# ========== Backend Functions ==========
def _load_netrecon_inputs_from_zip(
    zip_bytes: bytes,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """从 curve_fitting_export.zip 读取 quasi_dynamic 与 curve_sample。"""
    quasi_map: dict[str, pd.DataFrame] = {}
    curve_map: dict[str, pd.DataFrame] = {}
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for name in zf.namelist():
            if name.endswith("quasi_dynamic.csv"):
                cond = name.rsplit("/", 1)[0] if "/" in name else name
                with zf.open(name) as f:
                    quasi_map[cond] = pd.read_csv(f, index_col=0)
            elif name.endswith("curve_sample.csv"):
                cond = name.rsplit("/", 1)[0] if "/" in name else name
                with zf.open(name) as f:
                    curve_map[cond] = pd.read_csv(f, index_col=0)
    return dict(sorted(quasi_map.items())), dict(sorted(curve_map.items()))


def _load_funclu_export_from_zip(
    zip_bytes: bytes,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    dict[str, pd.DataFrame],
    dict[str, pd.DataFrame],
    dict[str, dict[str, pd.DataFrame]],
    dict[str, dict[str, pd.DataFrame]],
]:
    """从 funclu_k_export.zip 读取多层曲线与响应变量。"""
    labels_df: pd.DataFrame | None = None
    cluster_sizes_df: pd.DataFrame | None = None
    centers: dict[str, pd.DataFrame] = {}
    center_responses: dict[str, pd.DataFrame] = {}
    members: dict[str, dict[str, pd.DataFrame]] = {}
    member_responses: dict[str, dict[str, pd.DataFrame]] = {}

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for name in zf.namelist():
            if name.endswith("/"):
                continue
            parts = name.split("/")
            with zf.open(name) as f:
                if name == "labels.csv":
                    labels_df = pd.read_csv(f)
                elif name == "cluster_sizes.csv":
                    cluster_sizes_df = pd.read_csv(f)
                elif (
                    len(parts) == 3
                    and parts[0] == "cluster_centers"
                    and parts[2] == "cluster_center_curve_sample.csv"
                ):
                    centers[parts[1]] = pd.read_csv(f, index_col=0)
                elif (
                    len(parts) == 3
                    and parts[0] == "cluster_centers"
                    and parts[2] == "cluster_center_quasi_dynamic.csv"
                ):
                    center_responses[parts[1]] = pd.read_csv(f, index_col=0)
                elif (
                    len(parts) == 3
                    and parts[0] == "cluster_members"
                    and parts[2].endswith("_curve_sample.csv")
                ):
                    cluster_name = parts[2].removesuffix("_curve_sample.csv")
                    members.setdefault(parts[1], {})[cluster_name] = pd.read_csv(
                        f, index_col=0
                    )
                elif (
                    len(parts) == 3
                    and parts[0] == "cluster_members"
                    and parts[2].endswith("_quasi_dynamic.csv")
                ):
                    cluster_name = parts[2].removesuffix("_quasi_dynamic.csv")
                    member_responses.setdefault(parts[1], {})[
                        cluster_name
                    ] = pd.read_csv(f, index_col=0)

    if labels_df is None:
        raise ValueError("FunClu-K export ZIP 缺少 labels.csv")
    if cluster_sizes_df is None:
        cluster_sizes_df = pd.DataFrame()
    if not centers:
        raise ValueError("FunClu-K export ZIP 缺少 cluster center curve_sample")
    if not center_responses:
        raise ValueError("FunClu-K export ZIP 缺少 cluster center quasi_dynamic")
    if not members:
        raise ValueError("FunClu-K export ZIP 缺少 cluster member curve_sample")
    if not member_responses:
        raise ValueError("FunClu-K export ZIP 缺少 cluster member quasi_dynamic")

    sorted_centers = dict(sorted(centers.items()))
    sorted_center_responses = dict(sorted(center_responses.items()))
    sorted_members = {
        cond: dict(sorted(cluster_map.items()))
        for cond, cluster_map in sorted(members.items())
    }
    sorted_member_responses = {
        cond: dict(sorted(cluster_map.items()))
        for cond, cluster_map in sorted(member_responses.items())
    }
    return (
        labels_df,
        cluster_sizes_df,
        sorted_centers,
        sorted_center_responses,
        sorted_members,
        sorted_member_responses,
    )


def _observed_for_plot(model, fallback: pd.DataFrame) -> pd.DataFrame:
    """取**与预测同网格**的观测序列（实现见 idopnetwork.network.dynamic_idop）。

    动态路线使用模型保存的整段物理时间网格，保证观测、预测与效应逐点对齐。
    """
    from idopnetwork.network.dynamic_idop import observed_for_plot

    return observed_for_plot(model, fallback)


def _fit_idop_network_from_curve_sample(
    curve_sample_df: pd.DataFrame,
    response_df: pd.DataFrame,
    *,
    max_order: int,
    nonneg_self: bool,
    max_interactions: int,
    adjacency_aggregation: str,
    power_function_params: pd.DataFrame,
    algorithm: str = IDOP_ALGORITHM_ASGL,
    lasso_alpha: float = 0.1,
    lasso_windows: int = 1,
    lasso_threshold: float = 0.5,
    n_fourier: int = DYNAMIC_DEFAULT_N_FOURIER,
    dynamic_window: int = DYNAMIC_DEFAULT_WINDOW,
    dynamic_fs: float = DYNAMIC_DEFAULT_FS,
) -> dict:
    """复用单层 IdopNetwork 流程：curve_sample 做设计矩阵，response_df 做响应。"""
    if curve_sample_df.shape[1] < 2:
        raise ValueError("至少需要 2 条曲线才能构建交互网络")
    response_df = response_df.loc[:, list(curve_sample_df.columns)]

    model = _make_idop_model(
        algorithm=str(algorithm),
        max_order=int(max_order),
        nonneg_self=bool(nonneg_self),
        max_interactions=int(max_interactions),
        lasso_alpha=float(lasso_alpha),
        lasso_windows=int(lasso_windows),
        lasso_threshold=float(lasso_threshold),
        n_fourier=int(n_fourier),
        dynamic_window=int(dynamic_window),
        dynamic_fs=float(dynamic_fs),
    )
    model.fit(
        curve_sample_df,
        response_df,
        power_function_params=power_function_params,
    )
    predicted_df = model.predict(curve_sample_df)
    effect_df_list = model.effect(curve_sample_df)
    adj_df = model.adjacency_matrix(
        curve_sample_df,
        aggregation=str(adjacency_aggregation),
    )
    design_X = model._design(curve_sample_df)
    observed_df = _observed_for_plot(model, response_df)
    response_Y = align_response_to_design(observed_df, design_X.index)
    return {
        "model": model,
        "quasi_dynamic_df": observed_df,
        "curve_sample_df": curve_sample_df,
        "design_X": design_X,
        "response_Y": response_Y,
        "predicted_df": predicted_df,
        "effect_df_list": effect_df_list,
        "adj_df": adj_df,
        "adjacency_aggregation": str(adjacency_aggregation),
    }


def _adjacency_to_from_to(adj_df: pd.DataFrame, *, eps: float = 1e-12) -> pd.DataFrame:
    """将邻接矩阵转换为边表（保留自环，忽略绝对值很小的权重）。

    Direction rule:
        adj_df.loc[source, target] = source -> target
    """
    rows: list[dict[str, str | float]] = []

    for from_node in adj_df.index:
        for to_node in adj_df.columns:
            weight = float(adj_df.loc[from_node, to_node])
            if abs(weight) < eps:
                continue
            rows.append(
                {
                    "from": str(from_node),
                    "to": str(to_node),
                    "weight": weight,
                    "type": "+" if weight > 0 else "-",
                }
            )

    if not rows:
        return pd.DataFrame(columns=["from", "to", "weight", "type"])

    return pd.DataFrame(rows, columns=["from", "to", "weight", "type"])

def _params_to_df(params: dict[str, object]) -> pd.DataFrame:
    """参数字典转 param-value 两列表格。"""
    return pd.DataFrame(
        [{"param": key, "value": value} for key, value in params.items()],
        columns=["param", "value"],
    )


def _to_csv_utf8_sig_bytes(df: pd.DataFrame, *, index: bool) -> bytes:
    """DataFrame 导出为 UTF-8-SIG 编码的 CSV 字节串。"""
    return df.to_csv(index=index).encode("utf-8-sig")


def _collect_network_export_artifacts(
    network: dict,
    *,
    extra_params: dict[str, object] | None = None,
) -> dict[str, object]:
    """统一提取一个网络导出的 adjacency/effect/from_to/params。"""
    adj_df: pd.DataFrame = network["adj_df"]
    effect_df_list: list[pd.DataFrame] = network["effect_df_list"]
    model: IDOPRegressor = network["model"]

    effect_map = {
        str(target): effect_df
        for target, effect_df in zip(adj_df.index, effect_df_list)
    }
    from_to_df = _adjacency_to_from_to(adj_df)

    params: dict[str, object] = {
        "max_order": int(model.max_order),
        "alpha": float(model.alpha),
        "mix": float(model.mix),
        "nonneg_self": bool(model.nonneg_self),
        "max_interactions": int(model.max_interactions),
        "basis_type": model.basis_type,
        "ebic_gamma": float(model.ebic_gamma),
        "enforce_effect_constraints": bool(model.enforce_effect_constraints),
        "mse": float(model.mse_) if model.mse_ is not None else np.nan,
        "n_nodes": int(adj_df.shape[0]),
        "n_edges_nonzero": int(from_to_df.shape[0]),
    }
    if hasattr(model, "settings_"):
        params.update(model.settings_)
        params.update({"solver_version": model.solver_version_, "edge_weight": "sign * energy_share",
                       "alpha_ratio": model.lasso_alpha, "support_window": model.window,
                       "support_stride": model.lasso_windows, "support_threshold": model.lasso_threshold})
    if extra_params:
        params.update(extra_params)

    return {
        "adj_df": adj_df,
        "effect_map": effect_map,
        "from_to_df": from_to_df,
        "params_df": _params_to_df(params),
        "dynamic_tables": getattr(model, "ecg_exports_", {}),
    }


def _build_singlelayer_export_zip(result: dict) -> bytes:
    """打包单层 IdopNetwork 导出 ZIP。"""
    artifacts = _collect_network_export_artifacts(
        result,
        extra_params={
            "condition": result.get("condition", ""),
            "adjacency_aggregation": result.get("adjacency_aggregation", "mean"),
        },
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "adjacency_matrix.csv",
            _to_csv_utf8_sig_bytes(artifacts["adj_df"], index=True),
        )
        zf.writestr(
            "from_to.csv",
            _to_csv_utf8_sig_bytes(artifacts["from_to_df"], index=False),
        )
        zf.writestr(
            "params.csv",
            _to_csv_utf8_sig_bytes(artifacts["params_df"], index=False),
        )
        for name, table in artifacts["dynamic_tables"].items():
            zf.writestr(f"dynamic/{name}.csv", _to_csv_utf8_sig_bytes(table, index=False))
        for target_name, effect_df in artifacts["effect_map"].items():
            zf.writestr(
                f"effect/{target_name}.csv",
                _to_csv_utf8_sig_bytes(effect_df, index=True),
            )
    return buffer.getvalue()


def _build_multilayer_export_zip(
    *,
    result: dict,
    labels_df: pd.DataFrame,
    cluster_sizes_df: pd.DataFrame,
) -> bytes:
    """把 Multi-Layer IdopNetwork 邻接矩阵与元数据打包为 ZIP。"""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "metadata/labels.csv",
            _to_csv_utf8_sig_bytes(labels_df, index=False),
        )
        if not cluster_sizes_df.empty:
            zf.writestr(
                "metadata/cluster_sizes.csv",
                _to_csv_utf8_sig_bytes(cluster_sizes_df, index=False),
            )

        for cond_name, network in result["inter_cluster"].items():
            artifacts = _collect_network_export_artifacts(
                network,
                extra_params={
                    "layer": "inter_cluster",
                    "condition": cond_name,
                    "cluster": "",
                    "adjacency_aggregation": network.get("adjacency_aggregation", "mean"),
                },
            )
            base_dir = f"inter_cluster/{cond_name}"
            zf.writestr(
                f"{base_dir}/adjacency_matrix.csv",
                _to_csv_utf8_sig_bytes(artifacts["adj_df"], index=True),
            )
            zf.writestr(
                f"{base_dir}/from_to.csv",
                _to_csv_utf8_sig_bytes(artifacts["from_to_df"], index=False),
            )
            zf.writestr(
                f"{base_dir}/params.csv",
                _to_csv_utf8_sig_bytes(artifacts["params_df"], index=False),
            )
            for name, table in artifacts["dynamic_tables"].items():
                zf.writestr(f"{base_dir}/dynamic/{name}.csv", _to_csv_utf8_sig_bytes(table, index=False))
            for target_name, effect_df in artifacts["effect_map"].items():
                zf.writestr(
                    f"{base_dir}/effect/{target_name}.csv",
                    _to_csv_utf8_sig_bytes(effect_df, index=True),
                )

        for cond_name, cluster_map in result["intra_cluster"].items():
            for cluster_name, network in cluster_map.items():
                artifacts = _collect_network_export_artifacts(
                    network,
                    extra_params={
                        "layer": "intra_cluster",
                        "condition": cond_name,
                        "cluster": cluster_name,
                        "adjacency_aggregation": network.get(
                            "adjacency_aggregation", "mean"
                        ),
                    },
                )
                base_dir = f"intra_cluster/{cond_name}/{cluster_name}"
                zf.writestr(
                    f"{base_dir}/adjacency_matrix.csv",
                    _to_csv_utf8_sig_bytes(artifacts["adj_df"], index=True),
                )
                zf.writestr(
                    f"{base_dir}/from_to.csv",
                    _to_csv_utf8_sig_bytes(artifacts["from_to_df"], index=False),
                )
                zf.writestr(
                    f"{base_dir}/params.csv",
                    _to_csv_utf8_sig_bytes(artifacts["params_df"], index=False),
                )
                for name, table in artifacts["dynamic_tables"].items():
                    zf.writestr(f"{base_dir}/dynamic/{name}.csv", _to_csv_utf8_sig_bytes(table, index=False))
                for target_name, effect_df in artifacts["effect_map"].items():
                    zf.writestr(
                        f"{base_dir}/effect/{target_name}.csv",
                        _to_csv_utf8_sig_bytes(effect_df, index=True),
                    )

        skipped_df = pd.DataFrame(result.get("skipped", []))
        if not skipped_df.empty:
            zf.writestr(
                "metadata/skipped_networks.csv",
                _to_csv_utf8_sig_bytes(skipped_df, index=False),
            )

    return buffer.getvalue()


def _has_legacy_dynamic_result(value) -> bool:
    """Reject old window-based dynamic models after this solver upgrade."""
    if isinstance(value, dict):
        return any(_has_legacy_dynamic_result(item) for item in value.values())
    return (type(value).__name__ == "DynamicIDOPRegressor"
            and getattr(value, "solver_version_", None) != "idopECG4_interaction_first_shapley")


for result_key in ("netrecon_result", "netrecon_multilayer_result"):
    if _has_legacy_dynamic_result(st.session_state.get(result_key)):
        st.session_state[result_key] = None
        st.info("动态求解器已升级为 idopECG(4)，请重新运行建网以生成新版结果。")


# ========== Session State Initialization ==========
if "netrecon_quasi_dynamic" not in st.session_state:
    st.session_state.netrecon_quasi_dynamic = {}
if "netrecon_curve_sample" not in st.session_state:
    st.session_state.netrecon_curve_sample = {}
if "netrecon_uploaded_zip_name" not in st.session_state:
    st.session_state.netrecon_uploaded_zip_name = None
if "netrecon_result" not in st.session_state:
    st.session_state.netrecon_result = None
if "netrecon_funclu_labels" not in st.session_state:
    st.session_state.netrecon_funclu_labels = pd.DataFrame()
if "netrecon_funclu_cluster_sizes" not in st.session_state:
    st.session_state.netrecon_funclu_cluster_sizes = pd.DataFrame()
if "netrecon_funclu_centers" not in st.session_state:
    st.session_state.netrecon_funclu_centers = {}
if "netrecon_funclu_center_responses" not in st.session_state:
    st.session_state.netrecon_funclu_center_responses = {}
if "netrecon_funclu_members" not in st.session_state:
    st.session_state.netrecon_funclu_members = {}
if "netrecon_funclu_member_responses" not in st.session_state:
    st.session_state.netrecon_funclu_member_responses = {}
if "netrecon_funclu_uploaded_zip_name" not in st.session_state:
    st.session_state.netrecon_funclu_uploaded_zip_name = None
if "netrecon_multilayer_result" not in st.session_state:
    st.session_state.netrecon_multilayer_result = None

# ========== Tabs ==========
tab1, tab2 = st.tabs(["IdopNetwork", "Multi-Layer IdopNetwork"])

# ==========================================
# ========== Tab 1 IdopNetwork ==========
# ==========================================
with tab1:
    uploaded_zip = st.file_uploader(
        label="Please upload curve_fitting_export.zip",
        type=["zip"],
        accept_multiple_files=False,
        help="Input comes directly from Curve Fitting -> Export ZIP",
        key="netrecon_single_upload"
    )

    if uploaded_zip is not None and st.session_state.netrecon_uploaded_zip_name != uploaded_zip.name:
        try:
            quasi_map, curve_map = _load_netrecon_inputs_from_zip(uploaded_zip.getvalue())
            st.session_state.netrecon_quasi_dynamic = quasi_map
            st.session_state.netrecon_curve_sample = curve_map
            st.session_state.netrecon_uploaded_zip_name = uploaded_zip.name
            st.session_state.netrecon_result = None
        except Exception as e:
            st.error(f"读取 ZIP 失败：{e}")
            st.session_state.netrecon_quasi_dynamic = {}
            st.session_state.netrecon_curve_sample = {}
            st.session_state.netrecon_uploaded_zip_name = None
            st.session_state.netrecon_result = None

    quasi_map = st.session_state.netrecon_quasi_dynamic
    curve_map = st.session_state.netrecon_curve_sample
    common_conditions = [k for k in quasi_map if k in curve_map]

    tab1_1, tab1_2, tab1_3 = st.tabs(["Data Overview", "IdopNetwork Construction", "Export"])

    # ========== Tab 1_1 Data Overview ==========
    with tab1_1:
        if not common_conditions:
            upload_guidance(
                "pages/1_Curve Fitting.py", "Curve Fitting", "curve_fitting_export.zip",
                t("netrecon.single.step1"),
            )
        else:
            default_condition = common_conditions[0]
            selected_condition = st.selectbox(
                "Condition (single-layer default picks the first one)",
                options=common_conditions,
                index=0,
                key="tab1_condition_select"
            )

            quasi_dynamic_df = quasi_map[selected_condition]
            curve_sample_df = curve_map[selected_condition]

            st.markdown(f"当前 Condition: `{selected_condition}`")
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**quasi_dynamic preview**")
                st.dataframe(quasi_dynamic_df.head(), width="stretch")
            with col2:
                st.markdown("**curve_sample preview**")
                st.dataframe(curve_sample_df.head(), width="stretch")

    # ========== Tab 1_2 IdopNetwork Construction ==========
    with tab1_2:
        if not common_conditions:
            st.info("Waiting for data upload...")
        else:
            # 使用在 Tab 1_1 中选择的条件
            selected_condition = st.session_state.get("tab1_condition_select", common_conditions[0])
            quasi_dynamic_df = quasi_map[selected_condition]
            curve_sample_df = curve_map[selected_condition]

            with st.expander("IdopNetwork parameter settings", expanded=True):
                idop_algorithm = st.radio(
                    "建网算法 / Construction algorithm",
                    options=[
                        IDOP_ALGORITHM_ASGL,
                        IDOP_ALGORITHM_STATIC,
                        IDOP_ALGORITHM_DYNAMIC,
                    ],
                    format_func=lambda key: IDOP_ALGORITHM_LABELS.get(key, key),
                    horizontal=True,
                    key="netrecon_idop_algorithm",
                    help=(
                        "• ASGL + BIC：仓库原有路线（基函数列上沿 alpha 路径的单次 "
                        "LASSO + cvxpy 约束分解 + max_order 的 BIC 网格）。\n"
                        "• LASSO + ODE：与上一条**共用同一套求解流程**，只把交叉边选边器"
                        "换成原始数据上的多窗口 LASSO（频率阈值）——仅仅支撑集不同。\n"
                        "• idopECG(4)：动态数据路线，自效应用积分 Fourier 基、"
                        "交叉效应用来源信号的 Legendre 基，整段序列上做交互项优先的正交化与 Shapley 分摊"
                        "（无 cvxpy），按能量份额计算边权。适用于「曲线拟合」页 Dynamic 模式"
                        "（SWT 去噪）产出的波形。"
                    ),
                )
                with st.form(key="netrecon_form_single"):
                    c1, c2, c3, c4 = st.columns(4)
                    with c1:
                        max_order = st.number_input(
                            "max_order",
                            min_value=1,
                            max_value=100,
                            value=3 if idop_algorithm == IDOP_ALGORITHM_DYNAMIC else 1,
                            step=1,
                            help=(
                                "ASGL：BIC 在 1..该值 之间选 max_order。"
                                "LASSO + ODE：作为基函数阶数 basis_order（每源 "
                                "basis_order+1 个积分 Legendre 基）。动态路线为来源信号 Legendre 阶数，默认 3。"
                            ),
                        )
                    with c2:
                        nonneg_self = st.checkbox("nonneg_self", value=idop_algorithm != IDOP_ALGORITHM_DYNAMIC, disabled=idop_algorithm == IDOP_ALGORITHM_DYNAMIC)
                    with c3:
                        top_k = st.number_input(
                            "max_interactions (Top-K)",
                            disabled=idop_algorithm == IDOP_ALGORITHM_DYNAMIC,
                            min_value=0,
                            max_value=100,
                            value=0,
                            step=1,
                        )
                    with c4:
                        adjacency_aggregation = st.selectbox(
                            "adjacency_aggregation",
                            options=["energy_share"] if idop_algorithm == IDOP_ALGORITHM_DYNAMIC else ["mean", "integral"],
                            index=0,
                            help="动态路线固定为 sign × 能量份额；原始 weight 与独立 sign 一并导出。静态路线保留 mean/integral。",
                        )

                    if idop_algorithm == IDOP_ALGORITHM_STATIC:
                        st.markdown("**LASSO + ODE 参数**")
                        lasso_c1, lasso_c2, lasso_c3 = st.columns(3)
                        with lasso_c1:
                            lasso_alpha = st.number_input(
                                "LASSO alpha",
                                min_value=1e-6,
                                value=0.1,
                                step=0.01,
                                format="%.4f",
                                key="netrecon_lasso_alpha",
                                help="LASSO 正则强度；越大选出的边越少。",
                            )
                        with lasso_c2:
                            lasso_windows = st.number_input(
                                "LASSO windows (k)",
                                min_value=1,
                                max_value=50,
                                value=1,
                                step=1,
                                key="netrecon_lasso_k",
                                help="把样本切成多少个窗口分别做 LASSO；k=1 即全样本一次。",
                            )
                        with lasso_c3:
                            lasso_threshold = st.number_input(
                                "Support threshold",
                                min_value=0.0,
                                max_value=1.0,
                                value=0.5,
                                step=0.05,
                                format="%.2f",
                                key="netrecon_lasso_threshold",
                                help="source 需在超过该比例的窗口中非零，才进入该 target 的支撑集。",
                            )
                        n_fourier = DYNAMIC_DEFAULT_N_FOURIER
                        dynamic_window = DYNAMIC_DEFAULT_WINDOW
                        dynamic_fs = DYNAMIC_DEFAULT_FS
                    elif idop_algorithm == IDOP_ALGORITHM_DYNAMIC:
                        st.caption("idopECG(4)：整段拟合；来源信号 Legendre 基 → 交互优先 Shapley 分摊 → 自身 Fourier 拟合。边权为能量份额，符号独立估计。")
                        a, b, c = st.columns(3)
                        n_fourier = a.number_input("Fourier 阶数（0 = 自动 10 Hz）", min_value=0,
                            max_value=2000, value=0, step=1, key="netrecon_ecg4_n_fourier")
                        dynamic_window = b.number_input("LASSO 滑窗点数（0 = 自动）", min_value=0,
                            max_value=1000000, value=0, step=1, key="netrecon_ecg4_window",
                            help="自动为 max(4, N // 5)；仅用于选边，求解始终使用整段数据。")
                        dynamic_fs = c.number_input("采样率 (Hz)", min_value=1.0,
                            max_value=10000.0, value=DYNAMIC_DEFAULT_FS, step=1.0, key="netrecon_ecg4_fs")
                        a, b, c = st.columns(3)
                        lasso_alpha = a.number_input("LASSO alpha_ratio", min_value=1e-6,
                            max_value=1.0, value=0.1, step=0.01, format="%.4f", key="netrecon_ecg4_alpha_ratio",
                            help="每个滑窗使用 alpha_ratio × alpha_max，x/y 同时标准化。")
                        lasso_windows = b.number_input("LASSO 滑动步长（0 = 自动）", min_value=0,
                            max_value=1000000, value=0, step=1, key="netrecon_ecg4_stride",
                            help="自动为 max(1, window_size // 4)。")
                        lasso_threshold = c.number_input("Support threshold", min_value=0.0,
                            max_value=1.0, value=0.9, step=0.05, format="%.2f", key="netrecon_ecg4_threshold")
                    else:
                        lasso_alpha, lasso_windows, lasso_threshold = 0.1, 1, 0.5
                        n_fourier = DYNAMIC_DEFAULT_N_FOURIER
                        dynamic_window = DYNAMIC_DEFAULT_WINDOW
                        dynamic_fs = DYNAMIC_DEFAULT_FS

                    submit_run = st.form_submit_button("Run IdopNetwork")

            if submit_run:
                try:
                    with st.status(
                        f"Building IdopNetwork for `{selected_condition}`...",
                        expanded=True,
                    ) as sl_status:
                        progress_bar = st.progress(0, text="Starting...")
                        log = st.empty()

                        progress_bar.progress(10, text="Estimating power-function parameters...")
                        log.write("Estimating power-function parameters...")
                        power_function_params = (pd.DataFrame() if idop_algorithm == IDOP_ALGORITHM_DYNAMIC else get_power_function_params(quasi_dynamic_df))

                        progress_bar.progress(20, text="Initializing network model...")
                        log.write(
                            "Initializing model "
                            f"({IDOP_ALGORITHM_LABELS.get(idop_algorithm, idop_algorithm)})..."
                        )
                        model = _make_idop_model(
                            algorithm=str(idop_algorithm),
                            max_order=int(max_order),
                            nonneg_self=bool(nonneg_self),
                            max_interactions=int(top_k),
                            lasso_alpha=float(lasso_alpha),
                            lasso_windows=int(lasso_windows),
                            lasso_threshold=float(lasso_threshold),
                            n_fourier=int(n_fourier),
                            dynamic_window=int(dynamic_window),
                            dynamic_fs=float(dynamic_fs),
                        )

                        progress_bar.progress(35, text="Fitting model and enforcing effect constraints...")
                        log.write("Fitting model (this may take a while)...")
                        model.fit(
                            curve_sample_df,
                            quasi_dynamic_df,
                            power_function_params=power_function_params,
                        )

                        for note in getattr(model, "adaptation_notes_", []):
                            st.warning(note)
                        if hasattr(model, "solver_version_"):
                            st.caption(f"{model.solver_version_} · 整段 {len(model.observed())} 点拟合 · Fourier 阶数 {model.n_fourier} · 边权 sign × energy share")
                            st.dataframe(model.diagnostics_, width="stretch")

                        progress_bar.progress(70, text="Generating prediction curves...")
                        log.write("Generating prediction curves...")
                        predicted_df = model.predict(curve_sample_df)

                        progress_bar.progress(80, text="Computing effect decomposition...")
                        log.write("Computing effect decomposition...")
                        effect_df_list = model.effect(curve_sample_df)

                        progress_bar.progress(90, text="Building adjacency matrix...")
                        log.write("Building adjacency matrix...")
                        adj_df = model.adjacency_matrix(
                            curve_sample_df,
                            aggregation=str(adjacency_aggregation),
                        )

                        progress_bar.progress(95, text="Finalizing...")
                        log.write("Preparing model diagnostics...")
                        design_X = model._design(curve_sample_df)
                        observed_df = _observed_for_plot(model, quasi_dynamic_df)
                        response_Y = align_response_to_design(observed_df, design_X.index)
                except Exception as e:
                    st.error(f"IdopNetwork 运行失败：{e}")
                    st.session_state.netrecon_result = None
                else:
                    st.session_state.netrecon_result = {
                        "condition": selected_condition,
                        "model": model,
                        "quasi_dynamic_df": observed_df,
                        "curve_sample_df": curve_sample_df,
                        "design_X": design_X,
                        "response_Y": response_Y,
                        "predicted_df": predicted_df,
                        "effect_df_list": effect_df_list,
                        "adj_df": adj_df,
                        "adjacency_aggregation": str(adjacency_aggregation),
                    }
                    # 重置所有子 Tab 的渲染标记，避免新结果自动触发旧绘图
                    st.session_state["single_effect_plot_render"] = False
                    st.session_state["single_adj_heatmap_render"] = False
                    st.session_state["single_network_plot_mode"] = None
                    sl_status.update(
                        label=f"IdopNetwork for `{selected_condition}` completed.",
                        state="complete",
                    )

            result = st.session_state.netrecon_result
            if result is not None:
                # 嵌套 Tab 展示结果
                tab1_2_1, tab1_2_2, tab1_2_3 = st.tabs(["Network", "Effect Decomposition", "Adjacency Matrix"])

                # ========== Tab 1_2_1 Network ==========
                with tab1_2_1:
                    st.markdown("### Interaction Network")

                    with st.form(key="single_network_form"):
                        target_node = st.selectbox(
                            "Target node filter",
                            options=[""] + list(result["adj_df"].columns),
                            format_func=lambda x: "ALL" if x == "" else x,
                            key="netrecon_target_node",
                        )
                        top_edges_for_plot = st.number_input(
                            "Top edges for plot",
                            min_value=1,
                            max_value=500,
                            value=60,
                            step=1,
                            key="single_top_edges_for_plot",
                        )
                        cplot1, cplot2 = st.columns(2)
                        with cplot1:
                            run_network_plot = st.form_submit_button(
                                "Run Network Plot",
                            )
                        with cplot2:
                            run_network_degree_plot = st.form_submit_button(
                                "Run Network + Degree Plot",
                            )

                    if st.button("Clear Plot", key="clear_single_network_plot_btn"):
                        st.session_state["single_network_plot_mode"] = None

                    if run_network_plot:
                        st.session_state["single_network_plot_mode"] = "network_only"
                        st.session_state["single_network_target"] = target_node
                        st.session_state["single_network_top_edges"] = int(top_edges_for_plot)

                    if run_network_degree_plot:
                        st.session_state["single_network_plot_mode"] = "network_degree"
                        st.session_state["single_network_target"] = target_node
                        st.session_state["single_network_top_edges"] = int(top_edges_for_plot)

                    single_network_plot_mode = st.session_state.get("single_network_plot_mode", None)

                    if single_network_plot_mode in ("network_only", "network_degree"):
                        # 交互式 HTML 始终包含与弱边过滤同步的 in/out-degree 面板，
                        # 因此 network_only / network_degree 两种模式渲染结果一致。
                        _render_interactive_network(
                            result["adj_df"],
                            key="single_network",
                            target_node=st.session_state.get("single_network_target", ""),
                            top_edges=st.session_state.get("single_network_top_edges", 60),
                            title="Single network",
                        )
                    else:
                        st.info("点击 `Run Network Plot` 或 `Run Network + Degree Plot` 渲染交互式网络图。")
                # ========== Tab 1_2_2 Effect Decomposition ==========
                with tab1_2_2:
                    st.markdown("### Effect Decomposition")

                    if isinstance(result["model"], DynamicIDOPRegressor):
                        from idopnetwork_app.ecg_visualization import render_ecg_effects
                        render_ecg_effects(result["model"], key="single_ecg_effect")
                    else:
                        with st.form(key="single_effect_form"):
                            ceff1, ceff2, ceff3, ceff4 = st.columns(4)

                            with ceff1:
                                run_effect_plot = st.form_submit_button(
                                    "Run Effect Decomposition Plot",
                                )

                            with ceff2:
                                st.write("")

                            with ceff3:
                                single_effect_ncols = st.number_input(
                                    "Subplot cols",
                                    min_value=1,
                                    max_value=12,
                                    value=4,
                                    step=1,
                                    key="single_effect_ncols",
                                )

                            with ceff4:
                                single_effect_max_vars = st.number_input(
                                    "Max variables (0=all)",
                                    min_value=0,
                                    max_value=500,
                                    value=0,
                                    step=1,
                                    key="single_effect_max_vars",
                                    help="限制显示的目标变量数量；0 表示绘制全部变量。",
                                )

                        clear_effect_plot = st.button(
                            "Clear Effect Plot",
                            key="clear_single_effect_plot_btn",
                        )

                        if run_effect_plot:
                            st.session_state["single_effect_plot_render"] = True

                        if clear_effect_plot:
                            st.session_state["single_effect_plot_render"] = False

                        if st.session_state.get("single_effect_plot_render", False):
                            fig = plot_effect(
                                quasi_dynamic_df=result["quasi_dynamic_df"],
                                curve_df=result["predicted_df"],
                                effect_df_list=result["effect_df_list"],
                                intercept=result["model"].coef_.loc["intercept"],
                                plot_ncols=st.session_state.get("single_effect_ncols", 4),
                                plot_max_vars=st.session_state.get("single_effect_max_vars", 0),
                            )
                            st.pyplot(fig)
                        else:
                            st.info("Click `Run Effect Decomposition Plot` to render effect curves.")

                # ========== Tab 1_2_3 Adjacency Matrix ==========
                # ========== Tab 1_2_3 Adjacency Matrix ==========
                with tab1_2_3:
                    st.markdown("### Adjacency Matrix")
                    st.dataframe(result["adj_df"], width="stretch")

                    st.markdown("### Adjusted Matrix Heatmap")

                    with st.form(key="single_heatmap_form"):
                        hcol1, hcol2, hcol3 = st.columns(3)
                        with hcol1:
                            show_single_heatmap_values = st.checkbox(
                                "Show values",
                                value=False,
                                key="show_single_adj_heatmap_values",
                                help="节点数较多时不建议显示数值。",
                            )
                        with hcol2:
                            normalize_single_heatmap = st.checkbox(
                                "Normalize",
                                value=True,
                                key="normalize_single_adj_heatmap",
                                help="勾选后分别归一化非对角线边权和对角线自身效应；取消后显示原始量级。",
                            )
                        with hcol3:
                            run_single_heatmap = st.form_submit_button("Run Heatmap")

                    if st.button("Clear Heatmap", key="clear_single_adj_heatmap_btn"):
                        st.session_state["single_adj_heatmap_render"] = False

                    if run_single_heatmap:
                        st.session_state["single_adj_heatmap_render"] = True

                    if st.session_state.get("single_adj_heatmap_render", False):
                        fig = plot_adjusted_matrix_heatmap(
                            result["adj_df"],
                            title="Adjusted Matrix Heatmap",
                            show_values=bool(show_single_heatmap_values),
                            normalize=bool(normalize_single_heatmap),
                        )
                        st.pyplot(fig)
                    else:
                        st.info("点击 `Run Heatmap` 渲染热力图。")
    # ========== Tab 1_3 Export ==========
    with tab1_3:
        result = st.session_state.netrecon_result
        if result is not None:
            try:
                export_zip = _build_singlelayer_export_zip(result)
            except Exception as e:
                st.error(f"Single-layer export failed: {e}")
            else:
                st.markdown("**Export contents**")
                st.write(
                    "- `adjacency_matrix.csv`: 邻接矩阵。\n"
                    "- `from_to.csv`: 边表（`from,to,weight,type`，包含自环，`type` 为 `+/-`）。\n"
                    "- `params.csv`: 本次网络拟合参数与统计量。\n"
                    "- `effect/*.csv`: 每个目标节点一个 effect 分解表。"
                )
                st.download_button(
                    label="Download Single-Layer IdopNetwork ZIP",
                    data=export_zip,
                    file_name="single_layer_idopnetwork_export.zip",
                    mime="application/zip",
                    key="netrecon_single_export_download",
                )
        else:
            st.info("Please run IdopNetwork Construction first.")


# =======================================================
# ========== Tab 2 Multi-Layer IdopNetwork ==========
# =======================================================
with tab2:
    uploaded_funclu_zip = st.file_uploader(
        label="Please upload funclu_k_export.zip",
        type=["zip"],
        accept_multiple_files=False,
        help="Input comes from Functional Clustering -> FunClu-K -> Export",
        key="netrecon_funclu_export_upload",
    )

    if (
        uploaded_funclu_zip is not None
        and st.session_state.netrecon_funclu_uploaded_zip_name
        != uploaded_funclu_zip.name
    ):
        st.session_state.pop("ml_overview_render", None)
        try:
            (
                labels_df,
                cluster_sizes_df,
                centers,
                center_responses,
                members,
                member_responses,
            ) = _load_funclu_export_from_zip(uploaded_funclu_zip.getvalue())
        except Exception as e:
            st.error(f"读取 FunClu-K ZIP 失败：{e}")
            st.session_state.netrecon_funclu_labels = pd.DataFrame()
            st.session_state.netrecon_funclu_cluster_sizes = pd.DataFrame()
            st.session_state.netrecon_funclu_centers = {}
            st.session_state.netrecon_funclu_center_responses = {}
            st.session_state.netrecon_funclu_members = {}
            st.session_state.netrecon_funclu_member_responses = {}
            st.session_state.netrecon_funclu_uploaded_zip_name = None
            st.session_state.netrecon_multilayer_result = None
        else:
            st.session_state.netrecon_funclu_labels = labels_df
            st.session_state.netrecon_funclu_cluster_sizes = cluster_sizes_df
            st.session_state.netrecon_funclu_centers = centers
            st.session_state.netrecon_funclu_center_responses = center_responses
            st.session_state.netrecon_funclu_members = members
            st.session_state.netrecon_funclu_member_responses = member_responses
            st.session_state.netrecon_funclu_uploaded_zip_name = uploaded_funclu_zip.name
            st.session_state.netrecon_multilayer_result = None

    labels_df = st.session_state.netrecon_funclu_labels
    cluster_sizes_df = st.session_state.netrecon_funclu_cluster_sizes
    centers = st.session_state.netrecon_funclu_centers
    center_responses = st.session_state.netrecon_funclu_center_responses
    members = st.session_state.netrecon_funclu_members
    member_responses = st.session_state.netrecon_funclu_member_responses

    tab2_1, tab2_2, tab2_3 = st.tabs(["Data Overview", "Multi-Layer IdopNetwork Construction", "Export"])

    # ========== Tab 2_1 Data Overview ==========
    with tab2_1:
        if not centers:
            upload_guidance(
                "pages/2_FunClu.py", "FunClu", "funclu_k_export.zip",
                t("netrecon.multi.step1"),
            )
        else:
            condition_names = list(centers.keys())
            cluster_names = sorted(
                {
                    cluster_name
                    for cluster_map in members.values()
                    for cluster_name in cluster_map
                }
            )

            st.markdown("### FunClu-K Export Overview")
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("n_conditions", len(condition_names))
            with c2:
                st.metric("n_clusters", len(cluster_names))
            with c3:
                st.metric("n_features", len(labels_df))

            overview_rows = []
            for cond_name in condition_names:
                center_df = centers[cond_name]
                center_response_df = center_responses.get(cond_name)
                member_response_count = len(member_responses.get(cond_name, {}))
                overview_rows.append(
                    {
                        "condition": cond_name,
                        "center_shape": str(center_df.shape),
                        "center_response_shape": (
                            str(center_response_df.shape)
                            if center_response_df is not None
                            else "missing"
                        ),
                        "member_clusters": len(members.get(cond_name, {})),
                        "member_response_clusters": member_response_count,
                    }
                )
            st.dataframe(pd.DataFrame(overview_rows), width="stretch")

            with st.expander("FunClu labels and cluster sizes", expanded=False):
                left_col, right_col = st.columns(2)
                with left_col:
                    st.markdown("**labels.csv**")
                    st.dataframe(labels_df, width="stretch")
                with right_col:
                    st.markdown("**cluster_sizes.csv**")
                    if cluster_sizes_df.empty:
                        st.caption("No cluster_sizes.csv found in ZIP.")
                    else:
                        st.dataframe(cluster_sizes_df, width="stretch")

    # ========== Tab 2_2 IdopNetwork Construction ==========
    with tab2_2:
        if not centers:
            st.info("Waiting for data upload...")
        else:
            condition_names = list(centers.keys())
            _ml_algorithms = [
                IDOP_ALGORITHM_ASGL,
                IDOP_ALGORITHM_STATIC,
                IDOP_ALGORITHM_DYNAMIC,
            ]
            _ml_default = st.session_state.get(
                "netrecon_idop_algorithm", IDOP_ALGORITHM_ASGL
            )

            def _cluster_order(name: str) -> tuple[int, str]:
                digits = "".join(ch for ch in str(name) if ch.isdigit())
                return (int(digits) if digits else 10**6, str(name))

            cluster_names_ml = sorted(
                {name for cmap in members.values() for name in cmap},
                key=_cluster_order,
            )
            cluster_sizes_ml: dict[str, int] = {}
            for _cmap in members.values():
                for _name, _frame in _cmap.items():
                    cluster_sizes_ml[_name] = max(
                        cluster_sizes_ml.get(_name, 0), int(_frame.shape[1])
                    )

            with st.expander("Multi-Layer IdopNetwork parameter settings", expanded=True):
                ml_algorithm = st.radio(
                    "建网算法 / Construction algorithm（多层）",
                    options=_ml_algorithms,
                    index=_ml_algorithms.index(_ml_default),
                    format_func=lambda key: IDOP_ALGORITHM_LABELS.get(key, key),
                    horizontal=True,
                    key="netrecon_ml_algorithm",
                )
                with st.form(key="netrecon_form_multilayer"):
                    mc1, mc2, mc3, mc4, mc5 = st.columns(5)
                    with mc1:
                        ml_max_order = st.number_input(
                            "max_order_upper (BIC)",
                            min_value=1,
                            max_value=100,
                            value=3 if ml_algorithm == IDOP_ALGORITHM_DYNAMIC else 1,
                            step=1,
                            key="netrecon_ml_max_order",
                            help="ASGL uses BIC to select max_order from 1..this value.",
                        )
                    with mc2:
                        ml_nonneg_self = st.checkbox(
                            "nonneg_self",
                            value=ml_algorithm != IDOP_ALGORITHM_DYNAMIC,
                            disabled=ml_algorithm == IDOP_ALGORITHM_DYNAMIC,
                            key="netrecon_ml_nonneg_self",
                        )
                    with mc3:
                        ml_top_k = st.number_input(
                            "max_interactions (Top-K)",
                            disabled=ml_algorithm == IDOP_ALGORITHM_DYNAMIC,
                            min_value=0,
                            max_value=100,
                            value=0,
                            step=1,
                            key="netrecon_ml_top_k",
                        )
                    with mc4:
                        ml_adjacency_aggregation = st.selectbox(
                            "adjacency_aggregation",
                            options=["energy_share"] if ml_algorithm == IDOP_ALGORITHM_DYNAMIC else ["mean", "integral"],
                            index=0,
                            key="netrecon_ml_adjacency_aggregation",
                            help="动态路线固定为 sign × 能量份额；原始 weight 与独立 sign 一并导出。静态路线保留 mean/integral。",
                        )
                    with mc5:
                        submit_multilayer = st.form_submit_button("Run Multi-Layer IdopNetwork")
                    scope_col, pick_col, cap_col = st.columns([2, 3, 1])
                    with scope_col:
                        ml_scope = st.selectbox(
                            "Network scope",
                            options=["all", "inter", "intra"],
                            format_func={
                                "all": "All (inter + intra)",
                                "inter": "Inter-cluster only",
                                "intra": "Intra-cluster only",
                            }.get,
                            index=0,
                            key="netrecon_ml_scope",
                            help="Inter-cluster only is fastest; intra-cluster layers can be picked per cluster.",
                        )
                    with pick_col:
                        ml_clusters = st.multiselect(
                            "Intra-cluster networks (pick clusters)",
                            options=cluster_names_ml,
                            default=cluster_names_ml,
                            format_func=lambda c: (
                                f"{c}（{cluster_sizes_ml.get(c, 0)} 个成员）"
                            ),
                            key="netrecon_ml_clusters",
                            disabled=ml_scope == "inter",
                            help="Used when the scope includes intra-cluster layers.",
                        )
                    with cap_col:
                        ml_member_cap = st.number_input(
                            "Member cap per cluster (0 = no limit)",
                            min_value=0,
                            max_value=50000,
                            value=0,
                            step=100,
                            key="netrecon_ml_member_cap",
                            disabled=ml_scope == "inter",
                            help="Clusters with more members than this are skipped to avoid huge fits.",
                        )
                    if ml_algorithm == IDOP_ALGORITHM_STATIC:
                        st.markdown("**LASSO + ODE 参数（多层）**")
                        lc1, lc2, lc3 = st.columns(3)
                        with lc1:
                            ml_lasso_alpha = st.number_input(
                                "LASSO alpha",
                                min_value=1e-6,
                                max_value=10.0,
                                value=float(st.session_state.get("netrecon_lasso_alpha", 0.1)),
                                step=0.01,
                                format="%.4f",
                                key="netrecon_ml_lasso_alpha",
                                help="LASSO 正则强度；越大选出的边越少。",
                            )
                        with lc2:
                            ml_lasso_windows = st.number_input(
                                "LASSO windows (k)",
                                min_value=1,
                                max_value=50,
                                value=int(st.session_state.get("netrecon_lasso_k", 1)),
                                step=1,
                                key="netrecon_ml_lasso_windows",
                                help="把样本切成多少个窗口分别做 LASSO；k=1 即全样本一次。",
                            )
                        with lc3:
                            ml_lasso_threshold = st.number_input(
                                "Support threshold",
                                min_value=0.0,
                                max_value=1.0,
                                value=float(st.session_state.get("netrecon_lasso_threshold", 0.5)),
                                step=0.05,
                                format="%.2f",
                                key="netrecon_ml_lasso_threshold",
                                help="source 需在超过该比例的窗口中非零，才进入该 target 的支撑集。",
                            )
                    elif ml_algorithm == IDOP_ALGORITHM_DYNAMIC:
                        st.caption(
                            "idopECG(4)：动态路线沿用单层设置里的 Fourier 阶数 / 滑窗点数 / 采样率与 LASSO 参数。"
                        )

            if submit_multilayer:
                st.session_state.pop("ml_overview_render", None)
                params = {
                    "max_order": int(ml_max_order),
                    "nonneg_self": bool(ml_nonneg_self),
                    "max_interactions": int(ml_top_k),
                    "adjacency_aggregation": str(ml_adjacency_aggregation),
                    # 多层建网使用本面板自己的算法；非静态路线再沿用单层 LASSO 参数
                    "algorithm": str(ml_algorithm),
                    "lasso_alpha": float(
                        ml_lasso_alpha
                        if ml_algorithm == IDOP_ALGORITHM_STATIC
                        else st.session_state.get("netrecon_lasso_alpha", 0.1)
                    ),
                    "lasso_windows": int(
                        ml_lasso_windows
                        if ml_algorithm == IDOP_ALGORITHM_STATIC
                        else st.session_state.get("netrecon_lasso_k", 1)
                    ),
                    "lasso_threshold": float(
                        ml_lasso_threshold
                        if ml_algorithm == IDOP_ALGORITHM_STATIC
                        else st.session_state.get("netrecon_lasso_threshold", 0.5)
                    ),
                    # 动态求解器参数（同为单层表单里的 widget）
                    "n_fourier": int(
                        st.session_state.get(
                            "netrecon_ecg4_n_fourier", DYNAMIC_DEFAULT_N_FOURIER
                        )
                    ),
                    "dynamic_window": int(
                        st.session_state.get(
                            "netrecon_ecg4_window", DYNAMIC_DEFAULT_WINDOW
                        )
                    ),
                    "dynamic_fs": float(
                        st.session_state.get("netrecon_ecg4_fs", DYNAMIC_DEFAULT_FS)
                    ),
                }
                if params["algorithm"] == IDOP_ALGORITHM_DYNAMIC:
                    params.update(lasso_alpha=float(st.session_state.get("netrecon_ecg4_alpha_ratio", 0.1)),
                                  lasso_windows=int(st.session_state.get("netrecon_ecg4_stride", 0)),
                                  lasso_threshold=float(st.session_state.get("netrecon_ecg4_threshold", 0.9)))
                inter_cluster: dict[str, dict] = {}
                intra_cluster: dict[str, dict[str, dict]] = {}
                skipped: list[dict[str, str | int]] = []
                selected_clusters = set(ml_clusters)
                build_inter = ml_scope in {"all", "inter"}
                build_intra = ml_scope in {"all", "intra"}
                member_cap = int(ml_member_cap)

                def _selected_members(cond_name: str) -> dict:
                    return {
                        name: frame
                        for name, frame in members.get(cond_name, {}).items()
                        if name in selected_clusters
                        and frame.shape[1] >= 2
                        and (member_cap <= 0 or frame.shape[1] <= member_cap)
                    }

                if build_intra and member_cap > 0:
                    for _cond in condition_names:
                        for _name, _frame in members.get(_cond, {}).items():
                            if _name in selected_clusters and _frame.shape[1] > member_cap:
                                skipped.append(
                                    {
                                        "layer": "intra_cluster",
                                        "condition": _cond,
                                        "cluster": _name,
                                        "n_nodes": int(_frame.shape[1]),
                                        "reason": f"n_nodes exceeds member cap ({member_cap})",
                                    }
                                )

                total_jobs = 0
                if build_inter:
                    total_jobs += len(condition_names)
                if build_intra:
                    total_jobs += sum(len(_selected_members(c)) for c in condition_names)
                total_jobs = max(total_jobs, 1)
                completed_jobs = 0

                def _update_multilayer_progress(message: str) -> None:
                    """更新多层网络构建进度条。"""
                    progress = min(completed_jobs / total_jobs, 1.0)
                    progress_bar.progress(progress, text=message)
                    status_log.write(f"`[{progress:.0%}]` {message}")

                try:
                    with st.status(
                        "Preparing Multi-Layer IdopNetwork...",
                        expanded=True,
                    ) as ml_status:
                        status_log = st.empty()
                        progress_bar = st.progress(0, text="Preparing...")
                        for cond_name in condition_names:
                            center_df = centers[cond_name]
                            if cond_name not in center_responses:
                                if build_inter:
                                    skipped.append(
                                        {
                                            "layer": "condition",
                                            "condition": cond_name,
                                            "cluster": "",
                                            "n_nodes": int(center_df.shape[1]),
                                            "reason": (
                                                "missing cluster_center_quasi_dynamic "
                                                "in FunClu-K export"
                                            ),
                                        }
                                    )
                                    completed_jobs += 1
                                    _update_multilayer_progress(
                                        f"Skipped condition `{cond_name}`: missing center response."
                                    )
                                continue
                            center_response_df = center_responses[cond_name]
                            if build_inter:
                                _update_multilayer_progress(
                                    f"Building inter-cluster network: `{cond_name}`..."
                                )
                                try:
                                    inter_cluster[cond_name] = _fit_idop_network_from_curve_sample(
                                        center_df,
                                        center_response_df,
                                        **params,
                                        power_function_params=get_power_function_params(
                                            center_response_df
                                        ),
                                    )
                                except Exception as e:
                                    skipped.append(
                                        {
                                            "layer": "inter_cluster",
                                            "condition": cond_name,
                                            "cluster": "",
                                            "n_nodes": int(center_df.shape[1]),
                                            "reason": str(e),
                                        }
                                    )
                                completed_jobs += 1
                                _update_multilayer_progress(
                                    f"Finished inter-cluster network: `{cond_name}`."
                                )

                            if not build_intra:
                                continue
                            intra_cluster[cond_name] = {}
                            for cluster_name, member_df in _selected_members(cond_name).items():
                                _update_multilayer_progress(
                                    "Building intra-cluster network: "
                                    f"`{cond_name}` / `{cluster_name}`..."
                                )
                                try:
                                    member_response_df = member_responses.get(
                                        cond_name, {}
                                    )[cluster_name]
                                    intra_cluster[cond_name][cluster_name] = (
                                        _fit_idop_network_from_curve_sample(
                                            member_df,
                                            member_response_df,
                                            **params,
                                            power_function_params=get_power_function_params(
                                                member_response_df
                                            ),
                                        )
                                    )
                                except Exception as e:
                                    skipped.append(
                                        {
                                            "layer": "intra_cluster",
                                            "condition": cond_name,
                                            "cluster": cluster_name,
                                            "n_nodes": int(member_df.shape[1]),
                                            "reason": str(e),
                                        }
                                    )
                                completed_jobs += 1
                                _update_multilayer_progress(
                                    "Finished intra-cluster network: "
                                    f"`{cond_name}` / `{cluster_name}`."
                                )
                except Exception as e:
                    ml_status.update(
                        label="Multi-Layer IdopNetwork failed.",
                        state="error",
                    )
                    st.error(f"Multi-Layer IdopNetwork 运行失败：{e}")
                    st.session_state.netrecon_multilayer_result = None
                else:
                    st.session_state.netrecon_multilayer_result = {
                        "params": params,
                        "scope": {
                            "layers": ml_scope,
                            "clusters": sorted(selected_clusters, key=_cluster_order),
                            "member_cap": member_cap,
                        },
                        "inter_cluster": inter_cluster,
                        "intra_cluster": intra_cluster,
                        "skipped": skipped,
                    }
                    # 重置所有子 Tab 的渲染标记，避免新结果自动触发旧绘图
                    st.session_state["ml_inter_network_plot_request"] = None
                    st.session_state["ml_intra_network_plot_request"] = None
                    st.session_state["ml_effect_plot_request"] = None
                    st.session_state["ml_inter_heatmap_request"] = None
                    st.session_state["ml_intra_heatmap_request"] = None
                    ml_status.update(
                        label=f"Multi-Layer IdopNetwork completed ({completed_jobs}/{total_jobs} jobs).",
                        state="complete",
                    )

            multilayer_result = st.session_state.netrecon_multilayer_result
            if multilayer_result is not None:
                available_intra = {
                    cond_name: cluster_map
                    for cond_name, cluster_map in multilayer_result["intra_cluster"].items()
                    if cluster_map
                }
                # 嵌套 Tab 展示结果
                tab2_2_1, multilayer_overview_tab, tab2_2_2, tab2_2_3 = st.tabs(
                    ["Network", t("netrecon.multilayer_overview.tab"), "Effect Decomposition", "Adjacency Matrix"]
                )

                with multilayer_overview_tab:
                    render_multilayer_overview(multilayer_result)

                # ========== Tab 2_2_1 Network ==========
                with tab2_2_1:
                    st.markdown("### Multi-Layer Network Summary")
                    summary_rows = []
                    for cond_name, network in multilayer_result["inter_cluster"].items():
                        adj_df = network["adj_df"]
                        summary_rows.append(
                            {
                                "layer": "inter_cluster",
                                "condition": cond_name,
                                "cluster": "",
                                "n_nodes": int(adj_df.shape[0]),
                                "mse": network["model"].mse_,
                                "status": "built",
                            }
                        )
                    for cond_name, cluster_map in multilayer_result["intra_cluster"].items():
                        for cluster_name, network in cluster_map.items():
                            adj_df = network["adj_df"]
                            summary_rows.append(
                                {
                                    "layer": "intra_cluster",
                                    "condition": cond_name,
                                    "cluster": cluster_name,
                                    "n_nodes": int(adj_df.shape[0]),
                                    "mse": network["model"].mse_,
                                    "status": "built",
                                }
                            )
                    for row in multilayer_result.get("skipped", []):
                        summary_rows.append({**row, "mse": np.nan, "status": "skipped"})
                    st.dataframe(pd.DataFrame(summary_rows), width="stretch")

                    if multilayer_result["inter_cluster"]:
                        st.markdown("### Inter-Cluster Network")

                        with st.form(key="ml_inter_network_form"):
                            inter_condition = st.selectbox(
                                "Inter-cluster condition",
                                options=list(multilayer_result["inter_cluster"].keys()),
                                key="netrecon_ml_inter_condition",
                            )
                            inter_adj_df = multilayer_result["inter_cluster"][inter_condition]["adj_df"]
                            inter_target_node = st.selectbox(
                                "Inter-cluster target node filter",
                                options=[""] + list(inter_adj_df.columns),
                                format_func=lambda x: "ALL" if x == "" else x,
                                key="netrecon_ml_inter_target_node",
                            )
                            inter_top_edges_for_plot = st.number_input(
                                "Top edges",
                                min_value=1,
                                max_value=500,
                                value=60,
                                step=1,
                                key="ml_inter_top_edges_for_plot",
                            )
                            c1, c2 = st.columns(2)
                            with c1:
                                run_inter_network_plot = st.form_submit_button("Run Inter Network")
                            with c2:
                                run_inter_network_degree_plot = st.form_submit_button("Run Inter Network + Degree")

                        clear_inter_network_plot = st.button(
                            "Clear Inter Plot",
                            key="clear_ml_inter_network_plot_btn",
                        )

                        if run_inter_network_plot:
                            st.session_state["ml_inter_network_plot_request"] = {
                                "condition": inter_condition,
                                "target_node": inter_target_node,
                                "top_edges": int(inter_top_edges_for_plot),
                                "show_degree_panel": False,
                            }

                        if run_inter_network_degree_plot:
                            st.session_state["ml_inter_network_plot_request"] = {
                                "condition": inter_condition,
                                "target_node": inter_target_node,
                                "top_edges": int(inter_top_edges_for_plot),
                                "show_degree_panel": True,
                            }

                        if clear_inter_network_plot:
                            st.session_state["ml_inter_network_plot_request"] = None

                        inter_plot_request = st.session_state.get("ml_inter_network_plot_request", None)

                        if (
                            inter_plot_request is not None
                            and inter_plot_request.get("condition") == inter_condition
                            and inter_plot_request.get("target_node") == inter_target_node
                            and int(inter_plot_request.get("top_edges", 60)) == int(inter_top_edges_for_plot)
                        ):
                            _render_interactive_network(
                                inter_adj_df,
                                key="ml_inter_network",
                                target_node=inter_target_node,
                                top_edges=int(inter_plot_request["top_edges"]),
                                title="Inter-cluster network",
                            )
                        else:
                            st.info("Click `Run Inter Network` or `Run Inter Network + Degree` to render.")
                    else:
                        st.warning("No inter-cluster network was built.")

                    if available_intra:
                        st.markdown("### Intra-Cluster Network")

                        with st.form(key="ml_intra_network_form"):
                            intra_condition = st.selectbox(
                                "Intra-cluster condition",
                                options=list(available_intra.keys()),
                                key="netrecon_ml_intra_condition",
                            )

                            intra_cluster_name = st.selectbox(
                                "Cluster",
                                options=list(available_intra[intra_condition].keys()),
                                key="netrecon_ml_intra_cluster",
                            )

                            intra_adj_df = available_intra[intra_condition][intra_cluster_name]["adj_df"]

                            intra_target_node = st.selectbox(
                                "Intra-cluster target node filter",
                                options=[""] + list(intra_adj_df.columns),
                                format_func=lambda x: "ALL" if x == "" else x,
                                key="netrecon_ml_intra_target_node",
                            )

                            with st.expander("Intra-cluster plot controls", expanded=True):
                                c1, c2, c3 = st.columns(3)

                                with c1:
                                    intra_top_edges_for_plot = st.number_input(
                                        "Top edges",
                                        min_value=1,
                                        max_value=500,
                                        value=60,
                                        step=1,
                                        key="ml_intra_top_edges_for_plot",
                                    )

                                with c2:
                                    run_intra_network_plot = st.form_submit_button(
                                        "Run Intra Network",
                                    )

                                with c3:
                                    run_intra_network_degree_plot = st.form_submit_button(
                                        "Run Intra Network + Degree",
                                    )

                        clear_intra_network_plot = st.button(
                            "Clear Intra Plot",
                            key="clear_ml_intra_network_plot_btn",
                        )

                        if run_intra_network_plot:
                            st.session_state["ml_intra_network_plot_request"] = {
                                "condition": intra_condition,
                                "cluster": intra_cluster_name,
                                "target_node": intra_target_node,
                                "top_edges": int(intra_top_edges_for_plot),
                                "show_degree_panel": False,
                            }

                        if run_intra_network_degree_plot:
                            st.session_state["ml_intra_network_plot_request"] = {
                                "condition": intra_condition,
                                "cluster": intra_cluster_name,
                                "target_node": intra_target_node,
                                "top_edges": int(intra_top_edges_for_plot),
                                "show_degree_panel": True,
                            }

                        if clear_intra_network_plot:
                            st.session_state["ml_intra_network_plot_request"] = None

                        intra_plot_request = st.session_state.get("ml_intra_network_plot_request", None)

                        if (
                            intra_plot_request is not None
                            and intra_plot_request.get("condition") == intra_condition
                            and intra_plot_request.get("cluster") == intra_cluster_name
                            and intra_plot_request.get("target_node") == intra_target_node
                            and int(intra_plot_request.get("top_edges", 60)) == int(intra_top_edges_for_plot)
                        ):
                            _render_interactive_network(
                                intra_adj_df,
                                key="ml_intra_network",
                                target_node=intra_target_node,
                                top_edges=int(intra_plot_request["top_edges"]),
                                title="Intra-cluster network",
                            )
                        else:
                            st.info("Click `Run Intra Network` or `Run Intra Network + Degree` to render.")
                    else:
                        st.warning("No intra-cluster network was built.")

                # ========== Tab 2_2_2 Effect Decomposition ==========
                with tab2_2_2:
                    has_inter = bool(multilayer_result["inter_cluster"])
                    has_intra = bool(available_intra)
                    layer_options = []
                    if has_inter:
                        layer_options.append("inter_cluster")
                    if has_intra:
                        layer_options.append("intra_cluster")

                    if not layer_options:
                        st.warning("No built network available for effect decomposition.")
                    else:
                        effect_layer = st.selectbox(
                            "Layer",
                            options=layer_options,
                            key="netrecon_ml_effect_layer",
                        )
                        if effect_layer == "inter_cluster":
                            effect_condition = st.selectbox(
                                "Condition",
                                options=list(multilayer_result["inter_cluster"].keys()),
                                key="netrecon_ml_effect_inter_condition",
                            )
                            effect_network = multilayer_result["inter_cluster"][effect_condition]
                            st.markdown(f"当前网络: `inter_cluster / {effect_condition}`")
                        else:
                            effect_condition = st.selectbox(
                                "Condition",
                                options=list(available_intra.keys()),
                                key="netrecon_ml_effect_intra_condition",
                            )
                            effect_cluster = st.selectbox(
                                "Cluster",
                                options=list(available_intra[effect_condition].keys()),
                                key="netrecon_ml_effect_intra_cluster",
                            )
                            effect_network = available_intra[effect_condition][effect_cluster]
                            st.markdown(
                                f"当前网络: `intra_cluster / {effect_condition} / {effect_cluster}`"
                            )

                        if isinstance(effect_network["model"], DynamicIDOPRegressor):
                            from idopnetwork_app.ecg_visualization import render_ecg_effects
                            render_ecg_effects(effect_network["model"], key=f"multi_ecg_effect_{effect_layer}_{effect_condition}_{effect_cluster if effect_layer != 'inter_cluster' else 'all'}")
                        else:
                            with st.form(key="ml_effect_form"):
                                ce1, ce2, ce3, ce4 = st.columns(4)

                                with ce1:
                                    run_ml_effect_plot = st.form_submit_button(
                                        "Run Multi-Layer Effect Plot",
                                    )
                                with ce2:
                                    st.write("")

                                with ce3:
                                    effect_ncols = st.number_input(
                                        "Subplot cols",
                                        min_value=1,
                                        max_value=12,
                                        value=4,
                                        step=1,
                                        key="ml_effect_ncols",
                                    )
                                with ce4:
                                    effect_max_vars = st.number_input(
                                        "Max variables (0=all)",
                                        min_value=0,
                                        max_value=500,
                                        value=0,
                                        step=1,
                                        key="ml_effect_max_vars",
                                        help="限制显示的目标变量数量；0 表示绘制全部变量。",
                                    )

                            clear_ml_effect_plot = st.button(
                                "Clear Multi-Layer Effect Plot",
                                key="clear_ml_effect_plot_btn",
                            )

                            if run_ml_effect_plot:
                                if effect_layer == "inter_cluster":
                                    st.session_state["ml_effect_plot_request"] = {
                                        "layer": effect_layer,
                                        "condition": effect_condition,
                                        "cluster": "",
                                        "ncols": int(effect_ncols),
                                        "max_vars": int(effect_max_vars),
                                    }
                                else:
                                    st.session_state["ml_effect_plot_request"] = {
                                        "layer": effect_layer,
                                        "condition": effect_condition,
                                        "cluster": effect_cluster,
                                        "ncols": int(effect_ncols),
                                        "max_vars": int(effect_max_vars),
                                    }

                            if clear_ml_effect_plot:
                                st.session_state["ml_effect_plot_request"] = None

                            effect_plot_request = st.session_state.get("ml_effect_plot_request", None)

                            if effect_layer == "inter_cluster":
                                current_effect_key = {
                                    "layer": effect_layer,
                                    "condition": effect_condition,
                                    "cluster": "",
                                    "ncols": int(effect_ncols),
                                    "max_vars": int(effect_max_vars),
                                }
                            else:
                                current_effect_key = {
                                    "layer": effect_layer,
                                    "condition": effect_condition,
                                    "cluster": effect_cluster,
                                    "ncols": int(effect_ncols),
                                    "max_vars": int(effect_max_vars),
                                }

                            if effect_plot_request == current_effect_key:
                                fig = plot_effect(
                                    quasi_dynamic_df=effect_network["quasi_dynamic_df"],
                                    curve_df=effect_network["predicted_df"],
                                    effect_df_list=effect_network["effect_df_list"],
                                    intercept=effect_network["model"].coef_.loc["intercept"],
                                    plot_ncols=int(effect_plot_request.get("ncols", 4)),
                                    plot_max_vars=int(effect_plot_request.get("max_vars", 0)),
                                )
                                st.pyplot(fig)
                            else:
                                st.info("Click `Run Multi-Layer Effect Plot` to render effect curves.")

                # ========== Tab 2_2_3 Adjacency Matrix ==========
                # ========== Tab 2_2_3 Adjacency Matrix ==========
                with tab2_2_3:
                    if multilayer_result["inter_cluster"]:
                        st.markdown(
                            f"### Inter-Cluster Adjacency Matrix "
                            f"({st.session_state.get('netrecon_ml_inter_condition', '')})"
                        )

                        inter_conditions = list(multilayer_result["inter_cluster"].keys())

                        inter_adj_condition = st.selectbox(
                            "Inter-cluster adjacency condition",
                            options=inter_conditions,
                            key="netrecon_ml_adj_inter_condition",
                        )

                        inter_adj_for_table = multilayer_result["inter_cluster"][inter_adj_condition]["adj_df"]

                        st.caption("Direction rule: rows are source nodes, columns are target nodes.")
                        st.dataframe(inter_adj_for_table, width="stretch")

                        st.markdown("#### Inter-Cluster Heatmap")

                        with st.form(key="ml_inter_heatmap_form"):
                            ih1, ih2, ih3 = st.columns(3)

                            with ih1:
                                run_inter_heatmap = st.form_submit_button(
                                    "Run Inter Heatmap",
                                )

                            with ih2:
                                show_inter_heatmap_values = st.checkbox(
                                    "Show values",
                                    value=False,
                                    key="show_ml_inter_heatmap_values",
                                )
                            with ih3:
                                normalize_inter_heatmap = st.checkbox(
                                    "Normalize",
                                    value=True,
                                    key="normalize_ml_inter_heatmap",
                                    help="勾选后分别归一化非对角线边权和对角线自身效应；取消后显示原始量级。",
                                )

                        clear_inter_heatmap = st.button(
                            "Clear Inter Heatmap",
                            key="clear_ml_inter_heatmap_btn",
                        )

                        if run_inter_heatmap:
                            st.session_state["ml_inter_heatmap_request"] = {
                                "condition": inter_adj_condition,
                            }

                        if clear_inter_heatmap:
                            st.session_state["ml_inter_heatmap_request"] = None

                        inter_heatmap_request = st.session_state.get("ml_inter_heatmap_request", None)

                        if (
                            inter_heatmap_request is not None
                            and inter_heatmap_request.get("condition") == inter_adj_condition
                        ):
                            fig = plot_adjusted_matrix_heatmap(
                                inter_adj_for_table,
                                title=f"Inter-Cluster Heatmap: {inter_adj_condition}",
                                show_values=bool(show_inter_heatmap_values),
                                normalize=bool(normalize_inter_heatmap),
                            )
                            st.pyplot(fig)
                        else:
                            st.info("Click `Run Inter Heatmap` to render inter-cluster heatmap.")

                    if available_intra:
                        st.markdown(
                            f"### Intra-Cluster Adjacency Matrix "
                            f"({st.session_state.get('netrecon_ml_intra_condition', '')} - "
                            f"{st.session_state.get('netrecon_ml_intra_cluster', '')})"
                        )

                        intra_adj_condition = st.selectbox(
                            "Intra-cluster adjacency condition",
                            options=list(available_intra.keys()),
                            key="netrecon_ml_adj_intra_condition",
                        )

                        intra_adj_cluster = st.selectbox(
                            "Intra-cluster adjacency cluster",
                            options=list(available_intra[intra_adj_condition].keys()),
                            key="netrecon_ml_adj_intra_cluster",
                        )

                        intra_adj_for_table = available_intra[intra_adj_condition][intra_adj_cluster]["adj_df"]

                        st.caption("Direction rule: rows are source nodes, columns are target nodes.")
                        st.dataframe(intra_adj_for_table, width="stretch")

                        st.markdown("#### Intra-Cluster Heatmap")

                        with st.form(key="ml_intra_heatmap_form"):
                            ah1, ah2, ah3 = st.columns(3)

                            with ah1:
                                run_intra_heatmap = st.form_submit_button(
                                    "Run Intra Heatmap",
                                )

                            with ah2:
                                show_intra_heatmap_values = st.checkbox(
                                    "Show values",
                                    value=False,
                                    key="show_ml_intra_heatmap_values",
                                )
                            with ah3:
                                normalize_intra_heatmap = st.checkbox(
                                    "Normalize",
                                    value=True,
                                    key="normalize_ml_intra_heatmap",
                                    help="勾选后分别归一化非对角线边权和对角线自身效应；取消后显示原始量级。",
                                )

                        clear_intra_heatmap = st.button(
                            "Clear Intra Heatmap",
                            key="clear_ml_intra_heatmap_btn",
                        )

                        if run_intra_heatmap:
                            st.session_state["ml_intra_heatmap_request"] = {
                                "condition": intra_adj_condition,
                                "cluster": intra_adj_cluster,
                            }

                        if clear_intra_heatmap:
                            st.session_state["ml_intra_heatmap_request"] = None

                        intra_heatmap_request = st.session_state.get("ml_intra_heatmap_request", None)

                        if (
                            intra_heatmap_request is not None
                            and intra_heatmap_request.get("condition") == intra_adj_condition
                            and intra_heatmap_request.get("cluster") == intra_adj_cluster
                        ):
                            fig = plot_adjusted_matrix_heatmap(
                                intra_adj_for_table,
                                title=f"Intra-Cluster Heatmap: {intra_adj_condition} / {intra_adj_cluster}",
                                show_values=bool(show_intra_heatmap_values),
                                normalize=bool(normalize_intra_heatmap),
                            )
                            st.pyplot(fig)
                        else:
                            st.info("Click `Run Intra Heatmap` to render intra-cluster heatmap.")

    # ========== Tab 2_3 Export ==========
    with tab2_3:
        multilayer_result = st.session_state.netrecon_multilayer_result
        if multilayer_result is not None:
            try:
                export_zip = _build_multilayer_export_zip(
                    result=multilayer_result,
                    labels_df=labels_df,
                    cluster_sizes_df=cluster_sizes_df,
                )
            except Exception as e:
                st.error(f"Multi-layer export failed: {e}")
            else:
                st.markdown("**Export contents**")
                st.write(
                    "- `metadata/labels.csv`, `metadata/cluster_sizes.csv`, `metadata/skipped_networks.csv`.\n"
                    "- `inter_cluster/<condition>/adjacency_matrix.csv`.\n"
                    "- `inter_cluster/<condition>/from_to.csv`.\n"
                    "- `inter_cluster/<condition>/params.csv`.\n"
                    "- `inter_cluster/<condition>/effect/*.csv`.\n"
                    "- `intra_cluster/<condition>/<cluster>/adjacency_matrix.csv`.\n"
                    "- `intra_cluster/<condition>/<cluster>/from_to.csv`.\n"
                    "- `intra_cluster/<condition>/<cluster>/params.csv`.\n"
                    "- `intra_cluster/<condition>/<cluster>/effect/*.csv`."
                )
                st.download_button(
                    label="Download Multi-Layer IdopNetwork ZIP",
                    data=export_zip,
                    file_name="multi_layer_idopnetwork_export.zip",
                    mime="application/zip",
                    key="netrecon_ml_export_download",
                )
        else:
            st.info("Please run Multi-Layer IdopNetwork Construction first.")
