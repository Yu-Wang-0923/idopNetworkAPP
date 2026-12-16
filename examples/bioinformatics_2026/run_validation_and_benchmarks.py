"""Rigorous validation suite addressing peer-review requirements:
1. Plant-level bootstrap stability (B=20) on Boechera stricta Leaf vs Root inter-module networks
   + StaticIDOPRegressor (LASSO+ODE) denser network check for GLMY beta_1.
2. Synthetic coupled dynamic ODE ground-truth recovery benchmark for idopECG(4) vs. LASSO-VAR.
3. Full scalability benchmark (p=10, 20, 40, 84 single-layer with fixed StaticIDOPRegressor +
   p=500 real OTUs via FunClu + Multilayer NetRecon + GLMY).
"""
from __future__ import annotations

import io
import json
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from sklearn.linear_model import LassoCV
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

REPO_ROOT = Path("/Users/yu/research/aliECS/idopNetworkAPP")
sys.path.insert(0, str(REPO_ROOT / "packages" / "idopnetwork" / "src"))
sys.path.insert(0, str(REPO_ROOT / "packages" / "idopnetwork-app" / "src"))

from idopnetwork.analysis.regular_glmy.workflow import run_regular_glmy
from idopnetwork.clustering.funclu import FunClu
from idopnetwork.curve_fitting.fitting import get_power_function_params, power_fitting
from idopnetwork.network.construction import IDOPRegressor
from idopnetwork.network.dynamic_idop import DynamicIDOPRegressor
from idopnetwork.network.static_idop import StaticIDOPRegressor
from idopnetwork_app.curve_fitting_workflow import fit_uploaded_csv

MANUSCRIPT_DIR = Path("/Users/yu/research/aliECS/manuscript")
DATA_DIR = MANUSCRIPT_DIR / "data"
RES_DIR = DATA_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def _adj_to_edges(adj: pd.DataFrame, *, drop_self: bool = False) -> pd.DataFrame:
    rows = []
    for src in adj.index:
        for dst in adj.columns:
            if drop_self and src == dst:
                continue
            w = float(adj.loc[src, dst])
            if np.isfinite(w) and abs(w) > 1e-12:
                rows.append({"from": str(src), "to": str(dst), "weight": w})
    return pd.DataFrame(rows, columns=["from", "to", "weight"])


def run_microbiome_bootstrap_and_lasso_ode(n_boot: int = 20) -> dict:
    print(f"=== 1. Microbiome Bootstrap Stability (B={n_boot}) & LASSO+ODE Comparison ===")
    leaf_df = pd.read_csv(DATA_DIR / "boechera_leaf_84otu.csv", index_col=0)
    root_df = pd.read_csv(DATA_DIR / "boechera_root_84otu.csv", index_col=0)
    labels = pd.read_csv(RES_DIR / "microbiome_labels.csv", index_col=0)["cluster"]
    center_names = [f"M{k + 1}" for k in range(6)]

    # Check denser StaticIDOPRegressor (LASSO+ODE) on the 6-module Leaf & Root center curves
    lasso_ode_summary = {}
    for cond_name, raw_df in (("Leaf", leaf_df), ("Root", root_df)):
        fit_res = fit_uploaded_csv(
            raw_df.to_csv().encode(), data_mode="quasi_dynamic", n_samples=30, trim_percent=1.0
        )
        cs, qd = fit_res["curve_sample"], fit_res["quasi_dynamic"]
        cc_df = pd.read_csv(RES_DIR / f"microbiome_center_curves_{cond_name.lower()}.csv", index_col=0)
        center_qd = pd.DataFrame(index=qd.index)
        for k, mname in enumerate(center_names):
            cols_k = list(labels[labels == k].index)
            center_qd[mname] = qd[cols_k].mean(axis=1)
        pf = get_power_function_params(center_qd)
        st_model = StaticIDOPRegressor(
            max_order=1, nonneg_self=True, lasso_alpha=0.05, lasso_windows=1, lasso_threshold=0.0
        ).fit(cc_df, center_qd, power_function_params=pf)
        st_adj = st_model.adjacency_matrix(cc_df, aggregation="mean")
        edges_cross = _adj_to_edges(st_adj, drop_self=True)
        glmy = run_regular_glmy(_adj_to_edges(st_adj), mode="all_edges_colored", export_vector=False)
        bc = pd.read_csv(io.BytesIO(glmy["artifacts"]["01_all_edges_colored/barcode.csv"]))
        b1_count = int((bc["dimension"] == 1).sum()) if "dimension" in bc.columns else 0
        b2_count = int((bc["dimension"] == 2).sum()) if "dimension" in bc.columns else 0
        lasso_ode_summary[cond_name] = {
            "n_cross_edges": int(len(edges_cross)),
            "n_pos": int((edges_cross["weight"] > 0).sum()) if not edges_cross.empty else 0,
            "n_neg": int((edges_cross["weight"] < 0).sum()) if not edges_cross.empty else 0,
            "beta1_intervals": b1_count,
            "beta2_intervals": b2_count,
        }

    # Bootstrap plant resampling (fixed module membership M1..M6 from full dataset)
    rng = np.random.default_rng(2026)
    n_plants = len(leaf_df)
    boot_stats = {
        "Leaf": {"M1_out_ge3": 0, "M3_to_M1_pos": 0, "M3_to_M1_neg": 0, "M1_to_M3_neg": 0, "M1_intra_pos_frac": []},
        "Root": {"M1_out_ge3": 0, "M3_to_M1_pos": 0, "M3_to_M1_neg": 0, "M1_to_M3_neg": 0, "M1_intra_pos_frac": []},
    }
    m1_cols = list(labels[labels == 0].index)

    for b in range(n_boot):
        idx = rng.integers(0, n_plants, size=n_plants)
        for cond_name, raw_df in (("Leaf", leaf_df), ("Root", root_df)):
            sub_raw = raw_df.iloc[idx].copy()
            sub_raw.index = [f"s{i}" for i in range(n_plants)]
            fit_res = fit_uploaded_csv(
                sub_raw.to_csv().encode(), data_mode="quasi_dynamic", n_samples=30, trim_percent=1.0
            )
            cs, qd = fit_res["curve_sample"], fit_res["quasi_dynamic"]
            center_qd = pd.DataFrame(index=qd.index)
            for k, mname in enumerate(center_names):
                cols_k = list(labels[labels == k].index)
                center_qd[mname] = qd[cols_k].mean(axis=1)
            _, center_cs = power_fitting(center_qd, n_samples=30)
            pf = get_power_function_params(center_qd)
            try:
                model = IDOPRegressor(max_order=1, nonneg_self=True).fit(
                    center_cs, center_qd, power_function_params=pf
                )
            except ValueError:
                continue
            adj = model.adjacency_matrix(center_cs, aggregation="mean")
            boot_stats[cond_name]["n_valid"] = boot_stats[cond_name].get("n_valid", 0) + 1
            m1_out = int((adj.loc["M1"].drop("M1").abs() > 1e-12).sum())
            if m1_out >= 3:
                boot_stats[cond_name]["M1_out_ge3"] += 1
            if float(adj.loc["M3", "M1"]) > 1e-12:
                boot_stats[cond_name]["M3_to_M1_pos"] += 1
            elif float(adj.loc["M3", "M1"]) < -1e-12:
                boot_stats[cond_name]["M3_to_M1_neg"] += 1
            if float(adj.loc["M1", "M3"]) < -1e-12:
                boot_stats[cond_name]["M1_to_M3_neg"] += 1

            # Intra-M1 positive edge fraction
            try:
                sub_pf = get_power_function_params(qd[m1_cols])
                sub_mod = IDOPRegressor(max_order=1, nonneg_self=True).fit(
                    cs[m1_cols], qd[m1_cols], power_function_params=sub_pf
                )
                sub_adj = sub_mod.adjacency_matrix(cs[m1_cols], aggregation="mean")
                sub_cross = _adj_to_edges(sub_adj, drop_self=True)
                pos_frac = float((sub_cross["weight"] > 0).mean()) if not sub_cross.empty else np.nan
                boot_stats[cond_name]["M1_intra_pos_frac"].append(pos_frac)
            except ValueError:
                pass

    out_boot = {}
    for cond_name in ("Leaf", "Root"):
        s = boot_stats[cond_name]
        denom = max(1, s.get("n_valid", 0))
        arr = np.asarray(s["M1_intra_pos_frac"], dtype=float)
        out_boot[cond_name] = {
            "n_boot_attempted": n_boot,
            "n_boot_valid": denom,
            "M1_hub_rate_ge3_out": s["M1_out_ge3"] / denom,
            "M3_to_M1_pos_rate": s["M3_to_M1_pos"] / denom,
            "M3_to_M1_neg_rate": s["M3_to_M1_neg"] / denom,
            "M1_to_M3_neg_rate": s["M1_to_M3_neg"] / denom,
            "M1_intra_pos_frac_mean": float(np.nanmean(arr)) if arr.size else np.nan,
            "M1_intra_pos_frac_sd": float(np.nanstd(arr)) if arr.size else np.nan,
            "M1_intra_pos_frac_iqr": [float(np.nanpercentile(arr, 25)), float(np.nanpercentile(arr, 75))] if arr.size else [np.nan, np.nan],
        }
    return {"lasso_ode_6mod": lasso_ode_summary, "bootstrap": out_boot}


def run_synthetic_dynamic_ode_benchmark() -> dict:
    print("=== 2. Synthetic Coupled Dynamic ODE Ground-Truth Benchmark (idopECG(4) vs LASSO-VAR) ===")
    # 6-node coupled oscillatory ODE with known directed signed adjacency matrix:
    # Contains a ground-truth directed 3-cycle X1 -> X2 -> X3 -> X1 plus feed-forward X3 -> X4 -> X5 and X6 -> X4 (neg).
    names = [f"X{i}" for i in range(1, 7)]
    # Ground truth A_true[src, dst] (row=source, col=target, matching idopNetwork convention)
    A_true = np.zeros((6, 6), dtype=float)
    true_edges = [
        (0, 1, +2.4),  # X1 -> X2 (+)
        (1, 2, +2.2),  # X2 -> X3 (+)
        (2, 0, -2.1),  # X3 -> X1 (-)  -> directed 3-cycle!
        (2, 3, +2.0),  # X3 -> X4 (+)
        (3, 4, -2.3),  # X4 -> X5 (-)
        (5, 3, -1.9),  # X6 -> X4 (-)
        (4, 5, +2.1),  # X5 -> X6 (+)  -> second directed cycle X4->X5->X6->X4!
    ]
    for src, dst, w in true_edges:
        A_true[src, dst] = w

    fs = 100.0
    n_pts = 1000
    t_eval = np.arange(n_pts) / fs
    # Distinct self-driving frequencies + mild damping so signals are rich and non-collinear
    freqs = np.array([1.1, 1.7, 2.3, 2.9, 3.4, 4.1])
    phases = np.array([0.0, 0.7, 1.4, 2.1, 0.4, 1.9])
    damping = np.array([2.2, 2.4, 2.1, 2.5, 2.3, 2.0])

    def rhs(t, y):
        self_drive = 2.8 * np.sin(2 * np.pi * freqs * t + phases) - damping * y
        # Cross coupling uses linear + mild cubic Legendre-like nonlinearity
        coupling = np.zeros(6)
        for src, dst, w in true_edges:
            coupling[dst] += w * (y[src] + 0.15 * np.tanh(y[src]))
        return self_drive + coupling

    sol = solve_ivp(rhs, (t_eval[0], t_eval[-1]), np.zeros(6), t_eval=t_eval, method="RK45", rtol=1e-7, atol=1e-9)
    Y_clean = sol.y.T  # (1000, 6)

    rng = np.random.default_rng(42)
    noise_sd = 0.05 * np.std(Y_clean, axis=0)
    Y_noisy = Y_clean + rng.normal(0.0, noise_sd, size=Y_clean.shape)
    noisy_df = pd.DataFrame(Y_noisy, index=pd.Index(t_eval, name="time"), columns=names)

    # SWT denoise via idopnetwork_app workflow
    fit_res = fit_uploaded_csv(noisy_df.to_csv().encode(), data_mode="dynamic", swt_wavelet="rbio3.9", swt_level=2, swt_alpha=0.5)
    Y_swt = fit_res["curve_sample"]

    # Method A: idopECG(4) (DynamicIDOPRegressor)
    t0 = time.perf_counter()
    dyn = DynamicIDOPRegressor(fs=fs, r_legendre=3, lasso_alpha=0.12, lasso_threshold=0.75).fit(Y_swt)
    t_dyn = time.perf_counter() - t0
    adj_dyn = dyn.adjacency_matrix(Y_swt).to_numpy(dtype=float)

    # Evaluate off-diagonal binary recovery, AUROC, and sign accuracy
    mask_off = ~np.eye(6, dtype=bool)
    y_true_bin = (np.abs(A_true[mask_off]) > 0).astype(int)
    y_true_sign = np.sign(A_true[mask_off])

    scores_dyn = np.abs(adj_dyn[mask_off])
    pred_dyn = (scores_dyn > 1e-12).astype(int)
    prec_d, rec_d, f1_d, _ = precision_recall_fscore_support(y_true_bin, pred_dyn, average="binary", zero_division=0)
    auroc_d = float(roc_auc_score(y_true_bin, scores_dyn))
    tp_mask_d = (y_true_bin == 1) & (pred_dyn == 1)
    sign_acc_d = float(np.mean(np.sign(adj_dyn[mask_off][tp_mask_d]) == y_true_sign[tp_mask_d])) if tp_mask_d.any() else 0.0

    # GLMY on idopECG(4) recovered graph
    glmy_dyn = run_regular_glmy(_adj_to_edges(dyn.adjacency_matrix(Y_swt)), mode="all_edges_colored", export_vector=False)
    bc_dyn = pd.read_csv(io.BytesIO(glmy_dyn["artifacts"]["01_all_edges_colored/barcode.csv"]))
    b1_dyn = int((bc_dyn["dimension"] == 1).sum()) if "dimension" in bc_dyn.columns else 0

    # Method B: Baseline lag-1 LASSO-VAR (standard time-series Granger-LASSO)
    t0 = time.perf_counter()
    X_lag = Y_swt.iloc[:-1].to_numpy(dtype=float)
    dY = np.diff(Y_swt.to_numpy(dtype=float), axis=0) * fs
    adj_var = np.zeros((6, 6), dtype=float)
    for dst in range(6):
        lcv = LassoCV(cv=5, random_state=42, max_iter=5000).fit(X_lag, dY[:, dst])
        adj_var[:, dst] = lcv.coef_
    t_var = time.perf_counter() - t0
    scores_var = np.abs(adj_var[mask_off])
    # Threshold LASSO-VAR at 10% of max |coef| to avoid tiny noise edges
    thr_var = 0.10 * float(np.max(scores_var)) if np.max(scores_var) > 0 else 1e-6
    pred_var = (scores_var >= thr_var).astype(int)
    prec_v, rec_v, f1_v, _ = precision_recall_fscore_support(y_true_bin, pred_var, average="binary", zero_division=0)
    auroc_v = float(roc_auc_score(y_true_bin, scores_var))
    tp_mask_v = (y_true_bin == 1) & (pred_var == 1)
    sign_acc_v = float(np.mean(np.sign(adj_var[mask_off][tp_mask_v]) == y_true_sign[tp_mask_v])) if tp_mask_v.any() else 0.0

    # Save synthetic ground-truth vs recovered adjacency matrices for plotting
    pd.DataFrame(A_true, index=names, columns=names).to_csv(RES_DIR / "synthetic_true_adj.csv")
    dyn.adjacency_matrix(Y_swt).to_csv(RES_DIR / "synthetic_idopecg_adj.csv")
    pd.DataFrame(adj_var, index=names, columns=names).to_csv(RES_DIR / "synthetic_var_adj.csv")

    return {
        "n_nodes": 6,
        "n_true_edges": len(true_edges),
        "n_true_cycles_beta1": 2,
        "idopECG4": {
            "precision": round(float(prec_d), 4),
            "recall": round(float(rec_d), 4),
            "f1": round(float(f1_d), 4),
            "auroc": round(auroc_d, 4),
            "sign_accuracy": round(sign_acc_d, 4),
            "mean_r2": round(float(dyn.diagnostics_["r_squared"].mean()), 4),
            "glmy_beta1": b1_dyn,
            "runtime_s": round(t_dyn, 3),
        },
        "lasso_var_baseline": {
            "precision": round(float(prec_v), 4),
            "recall": round(float(rec_v), 4),
            "f1": round(float(f1_v), 4),
            "auroc": round(auroc_v, 4),
            "sign_accuracy": round(sign_acc_v, 4),
            "runtime_s": round(t_var, 3),
        },
    }


def run_updated_scalability_and_p500() -> dict:
    print("=== 3. Updated Scalability Benchmark (p=10,20,40,84 + p=500 Multilayer) ===")
    leaf_84 = pd.read_csv(DATA_DIR / "boechera_leaf_84otu.csv", index_col=0)
    rows = []
    for p in (10, 20, 40, 84):
        sub_df = leaf_84.iloc[:, :p]
        sub_bytes = sub_df.to_csv().encode("utf-8")

        def _measure(fn):
            tracemalloc.start()
            t0 = time.perf_counter()
            res = fn()
            dt = time.perf_counter() - t0
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return res, round(dt, 3), round(peak / (1024 * 1024), 2)

        fit_res, t_cf, mem_cf = _measure(
            lambda: fit_uploaded_csv(sub_bytes, data_mode="quasi_dynamic", n_samples=30, trim_percent=1.0)
        )
        cs, qd = fit_res["curve_sample"], fit_res["quasi_dynamic"]
        pf = get_power_function_params(qd)

        k_clu = min(4, max(2, p // 5))
        _, t_fc, mem_fc = _measure(lambda: FunClu(n_components=k_clu, random_state=42).fit([cs]))

        asgl_model, t_asgl, mem_asgl = _measure(
            lambda: IDOPRegressor(max_order=1, nonneg_self=True).fit(cs, qd, power_function_params=pf)
        )
        asgl_adj = asgl_model.adjacency_matrix(cs, aggregation="mean")

        _, t_static, mem_static = _measure(
            lambda: StaticIDOPRegressor(
                max_order=1, nonneg_self=True, max_interactions=5, lasso_alpha=0.1
            ).fit(cs, qd, power_function_params=pf)
        )

        edges = _adj_to_edges(asgl_adj, drop_self=True)
        if len(edges) > 60:
            edges = edges.reindex(edges["weight"].abs().sort_values(ascending=False).index[:60])
        _, t_glmy, mem_glmy = _measure(
            lambda: run_regular_glmy(edges, mode="all_edges_colored", export_vector=False)
        )

        row = {
            "n_features": p,
            "n_samples": int(len(sub_df)),
            "curve_fitting_s": t_cf,
            "curve_fitting_mb": mem_cf,
            "funclu_s": t_fc,
            "funclu_mb": mem_fc,
            "netrecon_asgl_s": t_asgl,
            "netrecon_asgl_mb": mem_asgl,
            "netrecon_static_s": t_static,
            "netrecon_static_mb": mem_static,
            "glmy_s": t_glmy,
            "glmy_mb": mem_glmy,
            "glmy_edges": int(len(edges)),
        }
        print(row)
        rows.append(row)

    pd.DataFrame(rows).to_csv(RES_DIR / "scalability_benchmark.csv", index=False)

    # High-dimensional p=500 real microbiome OTUs via FunClu (K=10) + Multilayer inter-module NetRecon + GLMY
    leaf_500_bytes = (DATA_DIR / "boechera_leaf_500otu.csv").read_bytes()
    t0 = time.perf_counter()
    fit500 = fit_uploaded_csv(leaf_500_bytes, data_mode="quasi_dynamic", n_samples=30, trim_percent=1.0)
    t500_cf = round(time.perf_counter() - t0, 3)

    cs500, qd500 = fit500["curve_sample"], fit500["quasi_dynamic"]
    valid_cols = cs500.columns[np.isfinite(cs500.to_numpy(dtype=float)).all(axis=0)]
    cs500, qd500 = cs500[valid_cols], qd500[valid_cols]

    t0 = time.perf_counter()
    fc500 = FunClu(n_components=10, random_state=42).fit([cs500])
    t500_fc = round(time.perf_counter() - t0, 3)
    lbl500 = pd.Series(fc500.labels, index=fc500.common_cols)

    t0 = time.perf_counter()
    times500, curves500 = fc500.get_cluster_curves(0)
    m_names = [f"M{k+1}" for k in range(10)]
    cc500 = pd.DataFrame(curves500.T, index=times500, columns=m_names)
    cqd500 = pd.DataFrame({f"M{k+1}": qd500[list(lbl500[lbl500 == k].index)].mean(axis=1) for k in range(10)}, index=qd500.index)
    pf500 = get_power_function_params(cqd500)
    mod500 = IDOPRegressor(max_order=1, nonneg_self=True).fit(cc500, cqd500, power_function_params=pf500)
    adj500 = mod500.adjacency_matrix(cc500, aggregation="mean")
    t500_inter = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    run_regular_glmy(_adj_to_edges(adj500), mode="all_edges_colored", export_vector=False)
    t500_glmy = round(time.perf_counter() - t0, 3)

    p500_summary = {
        "n_features_valid": int(len(valid_cols)),
        "n_samples": 88,
        "n_modules": 10,
        "curve_fitting_s": t500_cf,
        "funclu_k10_s": t500_fc,
        "inter_module_asgl_s": t500_inter,
        "inter_module_glmy_s": t500_glmy,
        "total_multilayer_s": round(t500_cf + t500_fc + t500_inter + t500_glmy, 3),
    }
    print("p=500 multilayer:", p500_summary)
    return {"single_layer": rows, "p500_multilayer": p500_summary}


def main():
    out = {
        "microbiome_validation": run_microbiome_bootstrap_and_lasso_ode(n_boot=20),
        "synthetic_dynamic_ode": run_synthetic_dynamic_ode_benchmark(),
        "scalability": run_updated_scalability_and_p500(),
    }
    (RES_DIR / "validation_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== VALIDATION SUMMARY ===")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
