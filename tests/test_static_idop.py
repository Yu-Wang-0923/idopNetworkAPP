"""可选建网算法（多窗口 LASSO + 单调状态基效应分解求解器）的回归测试。

重点覆盖：

1. ``select_edges_lasso`` 的行为与参数校验；
2. ``StaticIDOPRegressor`` 保持与 ``IDOPRegressor`` 完全一致的外部契约
   （效应分解、预测、邻接矩阵的格式与 ``intercept + Σ effects == predicted``）；
3. 新版单调状态基求解器的核心不变量（逐条单调性、可选 ``power_function_params``、
   ``max_order > 1`` BIC 选阶、``max_interactions`` Top-K 限制及积分聚合）；
4. ``fit_static_idop_network`` 产出页面约定的 network 字典。
"""

import numpy as np
import pandas as pd
import pytest

from idopnetwork.curve_fitting import get_power_function_params, get_power_function_sample
from idopnetwork.network.construction import IDOPRegressor, _build_groups
from idopnetwork.network.static_idop import (
    StaticIDOPRegressor,
    fit_static_idop_network,
    select_edges_lasso,
)


def _static_data(n_samples: int = 26, n_features: int = 5, seed: int = 7):
    rng = np.random.default_rng(seed)
    base = rng.normal(0.0, 1.0, size=(n_samples, 1))
    return pd.DataFrame(
        {
            f"M{i}": base[:, 0] * (0.7 if i % 2 else -0.5)
            + rng.normal(0.0, 0.25, size=n_samples) + i + 2.0
            for i in range(n_features)
        },
        index=[f"s{i}" for i in range(n_samples)],
    ).clip(lower=0.05)


def _network_inputs(n_samples: int = 26, n_features: int = 5):
    static = _static_data(n_samples, n_features)
    row_sum = static.sum(axis=1)
    order = np.argsort(row_sum.to_numpy(), kind="stable")
    quasi = static.iloc[order].copy()
    quasi.index = pd.Index(
        np.log1p(row_sum.to_numpy(dtype=float)[order]), name="quasi time"
    )
    quasi = quasi.iloc[int(0.05 * len(quasi)):]

    params = get_power_function_params(quasi)
    samples = get_power_function_sample(quasi, n_samples=30)
    return quasi, samples, params


def _repo_model(max_order: int = 1) -> IDOPRegressor:
    return IDOPRegressor(
        max_order=max_order, mix=0.5, fix_mix=False, nonneg_self=True,
        max_interactions=0, adaptive_weights=False,
    )


def _static_model(max_order: int = 1) -> StaticIDOPRegressor:
    return StaticIDOPRegressor(
        max_order=max_order, mix=0.5, fix_mix=False, nonneg_self=True,
        max_interactions=0, adaptive_weights=False,
        lasso_alpha=0.05, lasso_windows=1, lasso_threshold=0.5,
    )


# ── 选边器 ───────────────────────────────────────────────────────────────────

def test_select_edges_lasso_returns_target_source_frame():
    supports = select_edges_lasso(_static_data(), alpha=0.05, k=1, threshold=0.5)
    assert list(supports.columns) == ["target", "source"]
    assert set(supports["target"]) == {"M0", "M1", "M2", "M3", "M4"}


def test_select_edges_lasso_rejects_bad_parameters():
    with pytest.raises(ValueError):
        select_edges_lasso(_static_data(), alpha=0.0)
    with pytest.raises(ValueError):
        select_edges_lasso(_static_data(), threshold=1.5)
    with pytest.raises(ValueError):
        select_edges_lasso(_static_data(), k=0)


def test_higher_threshold_selects_fewer_or_equal_sources():
    data = _static_data(n_samples=60)
    loose = select_edges_lasso(data, alpha=0.05, k=3, threshold=0.0)
    strict = select_edges_lasso(data, alpha=0.05, k=3, threshold=0.99)
    def _count(frame):
        return sum(
            len([s for s in str(row["source"]).strip("{}").split(",") if s.strip()])
            for _, row in frame.iterrows()
        )
    assert _count(strict) <= _count(loose)


# ── 与仓库路线的一致性（本文件的核心） ────────────────────────────────────────

def test_effect_decomposition_format_matches_repo():
    """效应分解的索引/列/形状必须与仓库路线一致 —— 这是「像之前一样」的契约。"""
    quasi, samples, params = _network_inputs()
    repo = _repo_model().fit(samples, quasi, power_function_params=params)
    static = _static_model().fit(samples, quasi, power_function_params=params)

    repo_effects = repo.effect(samples)
    static_effects = static.effect(samples)

    assert len(repo_effects) == len(static_effects)
    for expected, actual in zip(repo_effects, static_effects):
        assert list(actual.columns) == list(expected.columns)
        assert actual.index.equals(expected.index)
        assert actual.shape == expected.shape


def test_effect_identity_holds_for_both_routes():
    """``intercept + Σ effects == predicted`` 两条路线都必须成立。"""
    quasi, samples, params = _network_inputs()
    for model in (
        _repo_model().fit(samples, quasi, power_function_params=params),
        _static_model().fit(samples, quasi, power_function_params=params),
    ):
        effects = model.effect(samples)
        predicted = model.predict(samples).to_numpy(dtype=float)
        intercept = model.coef_.loc["intercept"].to_numpy(dtype=float)
        total = np.column_stack([
            intercept[j]
            + sum(effects[j][c].to_numpy(dtype=float) for c in effects[j].columns)
            for j in range(len(effects))
        ])
        assert np.allclose(total, predicted, atol=1e-8)


def test_effect_curves_start_at_zero_like_repo():
    """基函数首点为 0，因此每条效应曲线都应从 0 起步（两条路线一致）。"""
    quasi, samples, params = _network_inputs()
    for model in (
        _repo_model().fit(samples, quasi, power_function_params=params),
        _static_model().fit(samples, quasi, power_function_params=params),
    ):
        for effect in model.effect(samples):
            assert np.allclose(effect.to_numpy(dtype=float)[0, :], 0.0, atol=1e-12)


@pytest.mark.parametrize("factory", [_repo_model, _static_model])
def test_adjacency_aggregates_full_independent_effect_only_on_self_loops(factory):
    quasi, samples, params = _network_inputs(n_features=3)
    model = factory().fit(samples, quasi, power_function_params=params)
    # An irregular grid with a non-unit span distinguishes mean and integral.
    grid = samples.iloc[[0, 3, 17, -1]]
    effects = model.effect(grid)
    intercept = model.coef_.loc["intercept"]
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    for aggregation in ("mean", "integral"):
        adj = model.adjacency_matrix(grid, aggregation=aggregation)
        for target, effect in zip(adj.columns, effects):
            for source in adj.index:
                values = effect[source].to_numpy()
                if source == target:
                    values = values + intercept[target]
                expected = values.mean() if aggregation == "mean" else trapezoid(values, x=grid.index)
                assert adj.at[source, target] == pytest.approx(expected, abs=1e-10)
        pd.testing.assert_frame_equal(adj, model.adjacency_matrix(grid, aggregation=aggregation))
    for before, after in zip(effects, model.effect(grid)):
        pd.testing.assert_frame_equal(before, after)


def test_zero_increment_keeps_initial_value_and_matches_target_by_name():
    samples = pd.DataFrame({"M15": [1., 2., 3.], "M7": [3., 2., 1.]}, index=[2., 3., 5.])
    model = _repo_model()
    model.coef_ = pd.DataFrame(0., index=model._design(samples).columns, columns=["M7", "M15"])
    model.coef_.loc["intercept"] = [1.25, 0.564447]
    adj = model.adjacency_matrix(samples)
    assert adj.at["M15", "M15"] == pytest.approx(0.564447)
    assert adj.at["M7", "M7"] == pytest.approx(1.25)
    assert adj.at["M7", "M15"] == adj.at["M15", "M7"] == 0.
    assert model.adjacency_matrix(samples, "integral").at["M15", "M15"] == pytest.approx(3 * 0.564447)


def test_adjacency_matrix_format_matches_repo():
    quasi, samples, params = _network_inputs()
    repo = _repo_model().fit(samples, quasi, power_function_params=params)
    static = _static_model().fit(samples, quasi, power_function_params=params)

    repo_adj = repo.adjacency_matrix(samples)
    static_adj = static.adjacency_matrix(samples)
    assert list(static_adj.index) == list(repo_adj.index)
    assert list(static_adj.columns) == list(repo_adj.columns)
    assert static_adj.shape == repo_adj.shape


def test_cross_support_comes_from_new_selector():
    """覆写生效：交叉边支撑集必须来自 select_edges_lasso，而不是父类的 alpha 路径。"""
    quasi, samples, params = _network_inputs()
    model = _static_model().fit(samples, quasi, power_function_params=params)

    assert model.edge_supports_ is not None
    basis = model._design(samples).values[:, 1:]
    groups = _build_groups(len(samples.columns), model.max_order)
    cross_ids = model._select_lasso_cross_support(
        basis, np.zeros(len(samples)), groups, 0
    )

    target = model._target_names_[0]
    expected = {
        index + 1
        for index, name in enumerate(model._feature_names_)
        if name != target and name in model._support_names_[target]
    }
    assert set(cross_ids) == expected


def test_selector_override_actually_changes_results():
    """两套选边器在同一份数据上应给出不同的支撑集（否则这个可选项没有意义）。"""
    quasi, samples, params = _network_inputs()
    repo = _repo_model().fit(samples, quasi, power_function_params=params)
    static = _static_model().fit(samples, quasi, power_function_params=params)
    repo_nnz = int((repo.adjacency_matrix(samples).to_numpy(dtype=float) != 0).sum())
    static_nnz = int((static.adjacency_matrix(samples).to_numpy(dtype=float) != 0).sum())
    assert repo_nnz != static_nnz


# ── 页面契约 ─────────────────────────────────────────────────────────────────

def test_fit_static_idop_network_matches_page_contract():
    quasi, samples, params = _network_inputs()
    network = fit_static_idop_network(
        samples, quasi,
        max_order=1,
        nonneg_self=True,
        max_interactions=0,
        adjacency_aggregation="mean",
        power_function_params=params,
        lasso_alpha=0.05,
    )

    assert set(network) == {
        "model", "quasi_dynamic_df", "curve_sample_df", "design_X",
        "response_Y", "predicted_df", "effect_df_list", "adj_df",
        "adjacency_aggregation",
    }
    features = list(samples.columns)
    assert list(network["adj_df"].index) == features
    assert list(network["adj_df"].columns) == features
    assert network["predicted_df"].shape == (len(samples), len(features))
    assert len(network["effect_df_list"]) == len(features)
    assert network["design_X"].index.equals(samples.index)

    model = network["model"]
    assert isinstance(model, StaticIDOPRegressor)
    # 导出逻辑会读这些属性
    assert isinstance(model.mse_, float) and np.isfinite(model.mse_)
    assert list(model.coef_.loc["intercept"].index) == features


def test_monotone_effect_trajectories_and_optional_power_params():
    """新版求解器不依赖 power_function_params，且每条效应轨迹保持单调。"""
    quasi, samples, _ = _network_inputs()
    model = _static_model(max_order=1).fit(samples, quasi)
    assert model.selected_order_ == 1
    assert model.basis_type == "monotone_state"
    assert isinstance(model.mse_, float) and np.isfinite(model.mse_)

    effects = model.effect(samples)
    for j, eff_df in enumerate(effects):
        tol = 1e-7 * max(1.0, float(np.ptp(quasi.iloc[:, j].to_numpy(dtype=float))))
        for col in eff_df.columns:
            delta = np.diff(eff_df[col].to_numpy(dtype=float))
            assert min(max(0.0, -float(delta.min())), max(0.0, float(delta.max()))) <= tol


def test_higher_order_bic_selection_and_top_k_and_integral():
    """max_order > 1 时执行 BIC 选阶，且 max_interactions 与 integral 聚合正常生效。"""
    quasi, samples, _ = _network_inputs()
    model = StaticIDOPRegressor(
        max_order=2,
        nonneg_self=True,
        max_interactions=2,
        lasso_alpha=0.01,
        lasso_windows=1,
        lasso_threshold=0.0,
    ).fit(samples, quasi)

    assert model.selected_order_ in {1, 2}
    assert model.bic_table_ is not None and not model.bic_table_.empty
    for info in model.target_infos_.values():
        assert len(info["retained"]) <= 2

    adj_integral = model.adjacency_matrix(samples, aggregation="integral")
    assert adj_integral.shape == (len(samples.columns), len(samples.columns))
    assert np.isfinite(adj_integral.to_numpy(dtype=float)).all()

