"""可选静态建网算法：多窗口 LASSO 选边 + 单调状态基效应分解求解器。

工作流程
--------
1. :func:`select_edges_lasso` —— 在原始拟动态观测数据上跑多窗口 LASSO，按跨窗口
   出现频率筛选稀疏有向支撑集（与 ``IDOPRegressor`` 的 ASGL 路径相互独立，
   原有 ``IDOPRegressor`` / ASGL 路线完整保留）；
2. :class:`StaticIDOPRegressor` —— 基于支撑集，调用
   :func:`~idopnetwork.network._monotone_solver.solve_effects` 在观测时间点拟合
   带单调性与幅度上界约束的状态空间积分速率基模型（含独立漂移项 ``drift``），
   当 ``max_order > 1`` 时通过 BIC 在 ``1..max_order`` 中自动选择最优阶数；
3. :func:`fit_static_idop_network` —— 按页面约定产出 network 字典，保持
   ``predict`` / ``effect`` / ``adjacency_matrix`` 与 ``IDOPRegressor``
   完全一致的下游数据结构与方向约定（``adj_df.loc[source, target] = source -> target``）。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso

from idopnetwork.network._monotone_solver import solve_effects
from idopnetwork.network.construction import (
    _include_self_initial,
    align_response_to_design,
    tiger_lop_basis_expansion,
)

__all__ = [
    "StaticIDOPRegressor",
    "fit_static_idop_network",
    "select_edges_lasso",
]


def select_edges_lasso(
    data_ecg: pd.DataFrame,
    alpha: float = 0.1,
    k: int = 10,
    threshold: float = 0.9,
    standardize_y: bool = True,
) -> pd.DataFrame:
    """多窗口 LASSO：按「跨窗口出现频率」恢复稀疏有向支撑集。

    把样本切成 ``k`` 个窗口；每个窗口内对每个 target 做一次逐列 z-score 后的
    LASSO；系数还原回原始尺度后，**在超过 ``threshold`` 比例的窗口里都非零**的
    source 才进入该 target 的支撑集。

    Parameters
    ----------
    data_ecg:
        拟动态数据（样本 × 特征）；若含 ``time`` 列会被排除在特征之外。
    alpha:
        LASSO 正则强度。
    k:
        窗口数；``k=1`` 即全样本一次。
    threshold:
        出现频率阈值，取值 ``[0, 1]``。
    standardize_y:
        是否同时标准化 y。``True``（默认，静态 idop 版口径）把 LASSO 目标尺度压到
        O(1)；``False`` 与 ``idopECG.edge_select`` 一致。

    Returns
    -------
    pd.DataFrame
        ``["target", "source"]``，``source`` 形如 ``"{a,b}"``。
    """
    lead_columns = [column for column in data_ecg.columns if column != "time"]
    if len(lead_columns) < 2:
        raise ValueError("data_ecg must contain at least two lead columns")
    if alpha <= 0:
        raise ValueError("alpha must be greater than 0")
    if k < 1:
        raise ValueError("k must be at least 1")
    if k > len(data_ecg):
        raise ValueError("k cannot exceed the number of time points")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1]")

    windows = np.array_split(data_ecg[lead_columns].to_numpy(dtype=float), k, axis=0)
    edge_counts = {
        target: {source: 0 for source in lead_columns if source != target}
        for target in lead_columns
    }

    for window in windows:
        for target_idx, target in enumerate(lead_columns):
            source_indices = [i for i in range(len(lead_columns)) if i != target_idx]
            x = window[:, source_indices]
            y = window[:, target_idx]

            x_mean = x.mean(axis=0)
            x_scale = x.std(axis=0)
            x_scale[x_scale == 0] = 1.0
            x_std = (x - x_mean) / x_scale

            if standardize_y:
                y_mean = float(y.mean())
                y_scale = float(y.std())
                if y_scale == 0.0:
                    y_scale = 1.0
                y_target = (y - y_mean) / y_scale
            else:
                y_scale = 1.0
                y_target = y

            model = Lasso(
                alpha=alpha, fit_intercept=True, max_iter=100_000, tol=1e-5,
            )
            model.fit(x_std, y_target)

            coefficients = model.coef_ * (y_scale / x_scale)
            for local_idx, coefficient in enumerate(coefficients):
                if coefficient != 0.0:
                    source = lead_columns[source_indices[local_idx]]
                    edge_counts[target][source] += 1

    rows = []
    for target in lead_columns:
        selected = [
            source
            for source in lead_columns
            if source != target and edge_counts[target][source] / k > threshold
        ]
        rows.append({"target": target, "source": "{" + ",".join(selected) + "}"})

    return pd.DataFrame(rows, columns=["target", "source"])


def _parse_support_sets(
    edge_supports: pd.DataFrame,
    features: list[str],
) -> dict[str, set[str]]:
    """``{"a,b"}`` → ``{target: {source, ...}}``（只保留已知特征）。"""
    support_sets: dict[str, set[str]] = {}
    for _, row in edge_supports.iterrows():
        target = str(row["target"])
        inner = str(row["source"]).strip().strip("{}")
        support_sets[target] = {
            s.strip() for s in inner.split(",") if s.strip() and s.strip() in features
        }
    return support_sets


def _cap_support_by_correlation(
    quasi_dynamic_df: pd.DataFrame,
    support_names: dict[str, set[str]],
    features: list[str],
    max_interactions: int,
) -> dict[str, set[str]]:
    """Apply Top-K incoming source cap per target using absolute correlation."""
    if max_interactions <= 0:
        return support_names
    capped: dict[str, set[str]] = {}
    for target, sources in support_names.items():
        if len(sources) <= max_interactions:
            capped[target] = set(sources)
            continue
        y = quasi_dynamic_df[target].to_numpy(dtype=float)
        y_centered = y - float(np.mean(y))
        y_norm = float(np.linalg.norm(y_centered))
        scored: list[tuple[str, float]] = []
        for src in features:
            if src not in sources or src == target:
                continue
            x = quasi_dynamic_df[src].to_numpy(dtype=float)
            x_centered = x - float(np.mean(x))
            denom = float(np.linalg.norm(x_centered)) * y_norm
            corr = abs(float(np.dot(x_centered, y_centered)) / denom) if denom > 0 else 0.0
            scored.append((src, corr))
        scored.sort(key=lambda item: item[1], reverse=True)
        capped[target] = {src for src, _ in scored[: int(max_interactions)]}
    return capped


def _interpolate_frame(frame: pd.DataFrame, target_index: pd.Index) -> pd.DataFrame:
    """Interpolate fitted curve DataFrame onto ``target_index`` when indices differ."""
    if frame.index.equals(target_index):
        return frame.copy()
    x_src = frame.index.to_numpy(dtype=float)
    x_dst = target_index.to_numpy(dtype=float)
    data = {
        col: np.interp(x_dst, x_src, frame[col].to_numpy(dtype=float))
        for col in frame.columns
    }
    return pd.DataFrame(data, index=target_index, columns=frame.columns)


class StaticIDOPRegressor:
    """静态 idop 建网求解器：多窗口 LASSO 支撑集 + 单调状态基效应分解。

    保持与 :class:`~idopnetwork.network.construction.IDOPRegressor` 一致的外部
    接口（``fit`` / ``predict`` / ``effect`` / ``adjacency_matrix`` / ``_design`` /
    ``coef_`` / ``mse_``），内部将交叉边选边替换为 :func:`select_edges_lasso`，
    并将效应分解求解更新为基于状态归一化积分速率基与逐条单调约束的新求解器
    （:func:`~idopnetwork.network._monotone_solver.solve_effects`）。
    """

    def __init__(
        self,
        *,
        max_order: int = 1,
        mix: float = 0.5,
        fix_mix: bool = False,
        nonneg_self: bool = True,
        max_interactions: int = 0,
        adaptive_weights: bool = False,
        basis_type: str = "monotone_state",
        ebic_gamma: float = 0.0,
        enforce_effect_constraints: bool = True,
        lasso_alpha: float = 0.1,
        lasso_windows: int = 1,
        lasso_threshold: float = 0.5,
        ridge: float = 1e-6,
        abs_floor: float = 0.0,
        span_fraction: float = 0.0,
        self_order: int | None = None,
        cross_order: int | None = None,
    ):
        self.max_order = int(max_order)
        self.mix = float(mix)
        self.fix_mix = bool(fix_mix)
        self.nonneg_self = bool(nonneg_self)
        self.max_interactions = int(max_interactions)
        self.adaptive_weights = bool(adaptive_weights)
        self.basis_type = str(basis_type)
        self.ebic_gamma = float(ebic_gamma)
        self.enforce_effect_constraints = bool(enforce_effect_constraints)
        self.lasso_alpha = float(lasso_alpha)
        self.lasso_windows = int(lasso_windows)
        self.lasso_threshold = float(lasso_threshold)
        self.alpha = float(lasso_alpha)
        self.ridge = float(ridge)
        self.abs_floor = float(abs_floor)
        self.span_fraction = float(span_fraction)
        self.self_order = self_order
        self.cross_order = cross_order

        self.edge_supports_: pd.DataFrame | None = None
        self._support_names_: dict[str, set[str]] = {}
        self._feature_names_: list[str] = []
        self._target_names_: list[str] = []
        self.coef_: pd.DataFrame | None = None
        self.mse_: float | None = None
        self.selected_order_: int | None = None
        self.bic_: float | None = None
        self.bic_table_: pd.DataFrame | None = None
        self.target_infos_: dict[str, dict[str, Any]] = {}
        self._fitted_knots_: pd.Index | None = None
        self._fitted_predicted_: pd.DataFrame | None = None
        self._fitted_effects_: list[pd.DataFrame] | None = None

    def _design(self, power_function_sample_df: pd.DataFrame) -> pd.DataFrame:
        order = self.selected_order_ or max(1, int(self.max_order))
        basis_df = tiger_lop_basis_expansion(power_function_sample_df, order)
        design = pd.concat(
            [pd.Series(1.0, index=basis_df.index, name="intercept"), basis_df],
            axis=1,
        )
        return design

    def _select_lasso_cross_support(
        self,
        basis: np.ndarray,
        y_adj: np.ndarray,
        groups: list[np.ndarray],
        target_idx: int,
    ) -> list[int]:
        """返回所选特征对应的 1-based 组编号列表。"""
        if target_idx >= len(self._target_names_):
            return []
        target = self._target_names_[target_idx]
        wanted = self._support_names_.get(target, set())
        if not wanted:
            return []

        selected = [
            index + 1
            for index, name in enumerate(self._feature_names_)
            if name != target and name in wanted
        ]
        if not selected:
            return []

        if self.max_interactions > 0 and len(selected) > self.max_interactions:
            residual = y_adj - float(np.mean(y_adj))
            scored = [
                (gi, float(np.linalg.norm(basis[:, groups[gi] - 1].T @ residual)))
                for gi in selected
            ]
            scored.sort(key=lambda item: item[1], reverse=True)
            selected = [gi for gi, _ in scored[: int(self.max_interactions)]]

        return selected

    def _solve_for_order(
        self,
        curve_sample_df: pd.DataFrame,
        quasi_dynamic_df: pd.DataFrame,
        support_map: dict[str, list[str]],
        order: int,
        *,
        self_order: int | None = None,
        cross_order: int | None = None,
    ) -> dict[str, Any]:
        features = list(curve_sample_df.columns)
        targets = list(quasi_dynamic_df.columns)
        n_obs = len(quasi_dynamic_df)
        predicted = pd.DataFrame(index=curve_sample_df.index)
        effects: list[pd.DataFrame] = []
        intercepts: dict[str, float] = {}
        infos: dict[str, dict[str, Any]] = {}
        rss_total = 0.0
        df_total = 0

        for target in targets:
            table, info = solve_effects(
                quasi_dynamic_df,
                curve_sample_df,
                support_map,
                target,
                order=order,
                self_order=self_order,
                cross_order=cross_order,
                ridge=self.ridge,
                abs_floor=self.abs_floor,
                span_fraction=self.span_fraction,
            )
            initial = float(info["initial"])
            intercepts[target] = initial
            predicted[target] = table["Predicted"].to_numpy(dtype=float)

            eff_data: dict[str, np.ndarray] = {}
            for src in features:
                if src == target:
                    eff_data[src] = table["Self + intercept"].to_numpy(dtype=float) - initial
                elif src in info["retained"]:
                    eff_data[src] = table[f"from:{src}"].to_numpy(dtype=float)
                else:
                    eff_data[src] = np.zeros(len(curve_sample_df), dtype=float)
            effects.append(
                pd.DataFrame(eff_data, index=curve_sample_df.index, columns=features)
            )
            infos[target] = info
            rss_total += float(info["rmse"]) ** 2 * n_obs
            s_ord = int(info["self_order"])
            c_ord = int(info["cross_order"])
            df_total += 1 + s_ord + len(info["retained"]) * c_ord

        n_targets = max(len(targets), 1)
        rss_floor = 1e-12 * max(n_obs, 1) * n_targets
        bic = max(n_obs, 1) * n_targets * float(
            np.log(max(rss_total, rss_floor) / max(n_obs * n_targets, 1))
        ) + df_total * float(np.log(max(n_obs, 2)))
        mse = rss_total / max(n_obs * n_targets, 1)

        return {
            "order": int(order),
            "predicted": predicted,
            "effects": effects,
            "intercepts": intercepts,
            "infos": infos,
            "rss": rss_total,
            "df": df_total,
            "bic": bic,
            "mse": mse,
        }

    def fit(
        self,
        power_function_sample_df: pd.DataFrame,
        quasi_dynamic_df: pd.DataFrame,
        *,
        power_function_params: pd.DataFrame | None = None,
        intercept_values: np.ndarray | None = None,
    ) -> "StaticIDOPRegressor":
        """用 LASSO 选取稀疏支撑集，再用单调状态基求解器拟合全网效应。"""
        del power_function_params, intercept_values
        curves = power_function_sample_df.copy()
        curves.columns = curves.columns.map(str)
        obs = quasi_dynamic_df.copy()
        obs.columns = obs.columns.map(str)

        features = list(curves.columns)
        obs = obs.loc[:, features]

        self._feature_names_ = features
        self._target_names_ = list(obs.columns)

        self.edge_supports_ = select_edges_lasso(
            obs,
            alpha=self.lasso_alpha,
            k=self.lasso_windows,
            threshold=self.lasso_threshold,
        )
        raw_support = _parse_support_sets(self.edge_supports_, features)
        self._support_names_ = _cap_support_by_correlation(
            obs, raw_support, features, self.max_interactions
        )
        support_map = {
            target: [src for src in features if src != target and src in self._support_names_.get(target, set())]
            for target in self._target_names_
        }

        if self.self_order is not None or self.cross_order is not None or self.max_order <= 1:
            candidate_orders = [max(1, int(self.max_order))]
        else:
            candidate_orders = list(range(1, int(self.max_order) + 1))

        best_fit: dict[str, Any] | None = None
        bic_rows: list[dict[str, float | int]] = []
        last_exc: Exception | None = None
        for ord_val in candidate_orders:
            try:
                cand = self._solve_for_order(
                    curves,
                    obs,
                    support_map,
                    ord_val,
                    self_order=self.self_order,
                    cross_order=self.cross_order,
                )
            except Exception as exc:
                last_exc = exc
                continue
            bic_rows.append(
                {
                    "order": int(ord_val),
                    "bic": float(cand["bic"]),
                    "rss": float(cand["rss"]),
                    "df": int(cand["df"]),
                    "mse": float(cand["mse"]),
                }
            )
            if best_fit is None or cand["bic"] < best_fit["bic"]:
                best_fit = cand

        if best_fit is None:
            raise last_exc if last_exc is not None else RuntimeError("StaticIDOPRegressor fit failed")

        self.selected_order_ = int(best_fit["order"])
        self.bic_ = float(best_fit["bic"])
        self.bic_table_ = pd.DataFrame(bic_rows)
        self.mse_ = float(best_fit["mse"])
        self.target_infos_ = best_fit["infos"]
        self._fitted_knots_ = curves.index
        self._fitted_predicted_ = best_fit["predicted"]
        self._fitted_effects_ = best_fit["effects"]

        design = self._design(curves)
        coef_df = pd.DataFrame(0.0, index=design.columns, columns=self._target_names_)
        for target, val in best_fit["intercepts"].items():
            coef_df.loc["intercept", target] = float(val)
        self.coef_ = coef_df
        return self

    def predict(self, power_function_sample_df: pd.DataFrame) -> pd.DataFrame:
        """返回与 ``power_function_sample_df`` 索引对齐的预测曲线矩阵。"""
        if self._fitted_predicted_ is None:
            raise RuntimeError("call fit before predict")
        return _interpolate_frame(self._fitted_predicted_, power_function_sample_df.index)

    def effect(self, power_function_sample_df: pd.DataFrame) -> list[pd.DataFrame]:
        """返回每个目标节点的分解效应 DataFrame 列表。"""
        if self._fitted_effects_ is None:
            raise RuntimeError("call fit before effect")
        return [
            _interpolate_frame(eff_df, power_function_sample_df.index)
            for eff_df in self._fitted_effects_
        ]

    def adjacency_matrix(
        self,
        power_function_sample_df: pd.DataFrame,
        aggregation: str = "mean",
    ) -> pd.DataFrame:
        """按均值或梯形积分聚合各节点效应，自环包含初始值。

        Direction rule:
            ``adj_df.loc[source, target] = source -> target``
        """
        if self._fitted_effects_ is None:
            raise RuntimeError("call fit before adjacency_matrix")
        if aggregation not in ("mean", "integral"):
            raise ValueError("aggregation 必须为 'mean' 或 'integral'")

        effects = self.effect(power_function_sample_df)
        features = list(self._feature_names_)
        targets = list(self._target_names_)
        x_axis = power_function_sample_df.index.to_numpy(dtype=float, copy=False)
        mat = np.zeros((len(features), len(targets)), dtype=float)
        for j, eff_df in enumerate(effects):
            for i, src in enumerate(features):
                vals = eff_df[src].to_numpy(dtype=float, copy=False)
                if aggregation == "integral":
                    trapezoid = getattr(np, "trapezoid", None) or np.trapz
                    mat[i, j] = float(trapezoid(vals, x=x_axis))
                else:
                    mat[i, j] = float(np.mean(vals))
        return _include_self_initial(
            pd.DataFrame(mat, index=features, columns=targets),
            self.coef_.loc["intercept"], x_axis, aggregation,
        )


def fit_static_idop_network(
    curve_sample_df: pd.DataFrame,
    response_df: pd.DataFrame,
    *,
    max_order: int = 1,
    nonneg_self: bool = True,
    max_interactions: int = 0,
    adjacency_aggregation: str = "mean",
    power_function_params: pd.DataFrame | None = None,
    lasso_alpha: float = 0.1,
    lasso_windows: int = 1,
    lasso_threshold: float = 0.5,
) -> dict[str, Any]:
    """按页面 ``_fit_idop_network_from_curve_sample`` 的约定产出 network 字典。"""
    if curve_sample_df.shape[1] < 2:
        raise ValueError("至少需要 2 条曲线才能构建交互网络")
    features = [str(c) for c in curve_sample_df.columns]
    response_df = response_df.loc[:, features]

    model = StaticIDOPRegressor(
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
    model.fit(
        curve_sample_df,
        response_df,
        power_function_params=power_function_params,
    )

    design_X = model._design(curve_sample_df)
    return {
        "model": model,
        "quasi_dynamic_df": response_df,
        "curve_sample_df": curve_sample_df,
        "design_X": design_X,
        "response_Y": align_response_to_design(response_df, design_X.index),
        "predicted_df": model.predict(curve_sample_df),
        "effect_df_list": model.effect(curve_sample_df),
        "adj_df": model.adjacency_matrix(
            curve_sample_df,
            aggregation=str(adjacency_aggregation),
        ),
        "adjacency_aggregation": str(adjacency_aggregation),
    }
