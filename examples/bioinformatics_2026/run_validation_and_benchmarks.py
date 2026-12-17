"""Portable validation suite reproducing Supplementary Table S4 and Fig. S1.

Includes:
1. Plant-level bootstrap stability (B=20) on Boechera stricta Leaf vs Root networks
   and denser LASSO+ODE (beta_1) comparison.
2. ECG split-half temporal reproducibility (0-5 s vs 5-10 s) and Fourier-order ablation.
3. Synthetic 6-channel coupled multi-harmonic signal ground-truth recovery benchmark.
4. High-dimensional p=500 modular FunClu + inter-module NetRecon + GLMY benchmark.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
import zipfile
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _pkg in ("idopnetwork", "idopnetwork-app"):
    _src = _REPO_ROOT / "packages" / _pkg / "src"
    if _src.is_dir() and str(_src) not in sys.path:
        sys.path.insert(0, str(_src))

from idopnetwork.analysis.regular_glmy.workflow import run_regular_glmy
from idopnetwork.clustering.funclu import FunClu
from idopnetwork.curve_fitting.fitting import get_power_function_params, power_fitting
from idopnetwork.network.construction import IDOPRegressor
from idopnetwork.network.dynamic_idop import DynamicIDOPRegressor
from idopnetwork.network.static_idop import StaticIDOPRegressor
from idopnetwork_app.curve_fitting_workflow import fit_uploaded_csv


def _load_bundled_microbiome() -> tuple[pd.DataFrame, pd.DataFrame]:
    archive = (files("idopnetwork_app") / "data" / "boechera_microbiome_example.zip").read_bytes()
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        leaf = pd.read_csv(io.BytesIO(zf.read("boechera_leaf_84otu.csv")), index_col=0)
        root = pd.read_csv(io.BytesIO(zf.read("boechera_root_84otu.csv")), index_col=0)
    return leaf, root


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


def run_microbiome_bootstrap_and_lasso_ode(out_dir: Path, n_boot: int = 20) -> dict:
    print(f"=== 1. Microbiome Bootstrap Stability (B={n_boot}) & LASSO+ODE Comparison ===")
    leaf_df, root_df = _load_bundled_microbiome()
    center_names = [f"M{k + 1}" for k in range(6)]

    # Fit base FunClu (K=6) if microbiome_labels.csv is not yet present
    labels_path = out_dir / "microbiome_labels.csv"
    if labels_path.exists():
        labels = pd.read_csv(labels_path, index_col=0)["cluster"]
    else:
        lf = fit_uploaded_csv(leaf_df.to_csv().encode(), data_mode="quasi_dynamic", n_samples=30, trim_percent=1.0)
        rf = fit_uploaded_csv(root_df.to_csv().encode(), data_mode="quasi_dynamic", n_samples=30, trim_percent=1.0)
        fc = FunClu(n_components=6, random_state=42).fit([lf["curve_sample"], rf["curve_sample"]])
        labels = pd.Series(fc.labels, index=fc.common_cols, name="cluster")
        labels.to_csv(labels_path)

    # Denser LASSO+ODE check on 6-module Leaf & Root networks
    lasso_ode_summary = {}
    for cond_name, raw_df in (("Leaf", leaf_df), ("Root", root_df)):
        fit_res = fit_uploaded_csv(
            raw_df.to_csv().encode(), data_mode="quasi_dynamic", n_samples=30, trim_percent=1.0
        )
        qd = fit_res["quasi_dynamic"]
        center_qd = pd.DataFrame(
            {mname: qd[list(labels[labels == k].index)].mean(axis=1) for k, mname in enumerate(center_names)},
            index=qd.index,
        )
        cc_path = out_dir / f"microbiome_center_curves_{cond_name.lower()}.csv"
        if cc_path.exists():
            cc_df = pd.read_csv(cc_path, index_col=0)
        else:
            _, cc_df = power_fitting(center_qd, n_samples=30)
        pf = get_power_function_params(center_qd)
        st_model = StaticIDOPRegressor(
            max_order=1, nonneg_self=True, lasso_alpha=0.05, lasso_windows=1, lasso_threshold=0.0
        ).fit(cc_df, center_qd, power_function_params=pf)
        st_adj = st_model.adjacency_matrix(cc_df, aggregation="mean")
        edges_cross = _adj_to_edges(st_adj, drop_self=True)
        glmy = run_regular_glmy(_adj_to_edges(st_adj), mode="all_edges_colored", export_vector=False)
        bc = pd.read_csv(io.BytesIO(glmy["artifacts"]["01_all_edges_colored/barcode.csv"]))
        lasso_ode_summary[cond_name] = {
            "n_cross_edges": int(len(edges_cross)),
            "n_pos": int((edges_cross["weight"] > 0).sum()) if not edges_cross.empty else 0,
            "n_neg": int((edges_cross["weight"] < 0).sum()) if not edges_cross.empty else 0,
            "beta1_intervals": int((bc["dimension"] == 1).sum()) if "dimension" in bc.columns else 0,
            "beta2_intervals": int((bc["dimension"] == 2).sum()) if "dimension" in bc.columns else 0,
        }

    rng = np.random.default_rng(2026)
    n_plants = len(leaf_df)
    boot_stats = {
        "Leaf": {"M1_out_ge3": 0, "M3_to_M1_pos": 0, "M3_to_M1_neg": 0, "M1_to_M3_neg": 0, "M1_intra_pos_frac": []},
        "Root": {"M1_out_ge3": 0, "M3_to_M1_pos": 0, "M3_to_M1_neg": 0, "M1_to_M3_neg": 0, "M1_intra_pos_frac": []},
    }
    m1_cols = list(labels[labels == 0].index)

    for _ in range(n_boot):
        idx = rng.integers(0, n_plants, size=n_plants)
        for cond_name, raw_df in (("Leaf", leaf_df), ("Root", root_df)):
            sub_raw = raw_df.iloc[idx].copy()
            sub_raw.index = [f"s{i}" for i in range(n_plants)]
            fit_res = fit_uploaded_csv(
                sub_raw.to_csv().encode(), data_mode="quasi_dynamic", n_samples=30, trim_percent=1.0
            )
            cs, qd = fit_res["curve_sample"], fit_res["quasi_dynamic"]
            center_qd = pd.DataFrame(
                {mname: qd[list(labels[labels == k].index)].mean(axis=1) for k, mname in enumerate(center_names)},
                index=qd.index,
            )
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
            if int((adj.loc["M1"].drop("M1").abs() > 1e-12).sum()) >= 3:
                boot_stats[cond_name]["M1_out_ge3"] += 1
            if float(adj.loc["M3", "M1"]) > 1e-12:
                boot_stats[cond_name]["M3_to_M1_pos"] += 1
            elif float(adj.loc["M3", "M1"]) < -1e-12:
                boot_stats[cond_name]["M3_to_M1_neg"] += 1
            if float(adj.loc["M1", "M3"]) < -1e-12:
                boot_stats[cond_name]["M1_to_M3_neg"] += 1

            try:
                sub_pf = get_power_function_params(qd[m1_cols])
                sub_mod = IDOPRegressor(max_order=1, nonneg_self=True).fit(
                    cs[m1_cols], qd[m1_cols], power_function_params=sub_pf
                )
                sub_adj = sub_mod.adjacency_matrix(cs[m1_cols], aggregation="mean")
                sub_cross = _adj_to_edges(sub_adj, drop_self=True)
                boot_stats[cond_name]["M1_intra_pos_frac"].append(
                    float((sub_cross["weight"] > 0).mean()) if not sub_cross.empty else np.nan
                )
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
        }
    return {"lasso_ode_6mod": lasso_ode_summary, "bootstrap": out_boot}


def run_ecg_split_half_and_fourier_ablation() -> dict:
    print("=== 2. ECG Split-Half Stability & Fourier-Order Invariance ===")
    ecg_bytes = (files("idopnetwork_app") / "data" / "ecg_100hz.csv").read_bytes()
    y_swt = fit_uploaded_csv(ecg_bytes, data_mode="dynamic")["curve_sample"]

    m_full = DynamicIDOPRegressor(fs=100.0).fit(y_swt)
    m_h1 = DynamicIDOPRegressor(fs=100.0).fit(y_swt.iloc[:500])
    m_h2 = DynamicIDOPRegressor(fs=100.0).fit(y_swt.iloc[500:])
    adj_f = m_full.adjacency_matrix(y_swt).to_numpy(dtype=float)
    adj_1 = m_h1.adjacency_matrix(y_swt.iloc[:500]).to_numpy(dtype=float)
    adj_2 = m_h2.adjacency_matrix(y_swt.iloc[500:]).to_numpy(dtype=float)
    off = ~np.eye(12, dtype=bool)
    e1, e2, ef = (np.abs(adj_1[off]) > 1e-12), (np.abs(adj_2[off]) > 1e-12), (np.abs(adj_f[off]) > 1e-12)

    split_half = {
        "n_edges_full": int(ef.sum()),
        "n_edges_h1": int(e1.sum()),
        "n_edges_h2": int(e2.sum()),
        "jaccard_h1_h2": round(float((e1 & e2).sum() / max(1, (e1 | e2).sum())), 4),
        "full_in_both_rate": round(float((ef & e1 & e2).sum() / max(1, ef.sum())), 4),
    }

    ablation = []
    for nf in (20, 40, 60, 100):
        m = DynamicIDOPRegressor(fs=100.0, n_fourier=nf).fit(y_swt)
        ablation.append({
            "n_fourier": nf,
            "mean_r2": round(float(m.diagnostics_["r_squared"].mean()), 4),
            "min_r2": round(float(m.diagnostics_["r_squared"].min()), 4),
            "mean_edge_energy_share": round(float(m.diagnostics_["edge_energy_share"].mean()), 4),
        })

    return {"split_half": split_half, "fourier_ablation": ablation}


def run_synthetic_coupled_signal_benchmark() -> dict:
    print("=== 3. Synthetic 6-Channel Coupled Signal Benchmark (5% Noise + SWT) ===")
    t = np.arange(1000) / 100.0
    rng = np.random.default_rng(7)
    base = np.column_stack([
        np.sin(2 * np.pi * 1.2 * t) + 0.5 * np.sin(2 * np.pi * 2.7 * t),
        np.cos(2 * np.pi * 1.6 * t) + 0.4 * np.sin(2 * np.pi * 3.3 * t),
        np.sin(2 * np.pi * 2.1 * t + 0.5) + 0.5 * np.cos(2 * np.pi * 3.9 * t),
        np.cos(2 * np.pi * 2.5 * t + 1.0) + 0.4 * np.sin(2 * np.pi * 4.5 * t),
        np.sin(2 * np.pi * 3.1 * t + 0.3) + 0.5 * np.cos(2 * np.pi * 5.1 * t),
        np.cos(2 * np.pi * 3.6 * t + 0.8) + 0.4 * np.sin(2 * np.pi * 5.7 * t),
    ])
    true_edges = [(0, 1, +0.85), (0, 2, -0.75), (1, 3, +0.80), (2, 3, +0.70), (2, 4, -0.85), (3, 5, +0.80), (4, 5, -0.75)]
    y_clean = base.copy()
    for s, d, w in true_edges:
        y_clean[:, d] = y_clean[:, d] + w * y_clean[:, s]
    y_noisy = y_clean + rng.normal(0.0, 0.05 * np.std(y_clean, axis=0), size=y_clean.shape)
    df_syn = pd.DataFrame(y_noisy, index=pd.Index(t, name="time"), columns=[f"S{i}" for i in range(1, 7)])
    y_swt = fit_uploaded_csv(df_syn.to_csv().encode(), data_mode="dynamic")["curve_sample"]

    m_syn = DynamicIDOPRegressor(fs=100.0).fit(y_swt)
    adj_syn = m_syn.adjacency_matrix(y_swt).to_numpy(dtype=float)

    a_true = np.zeros((6, 6), dtype=float)
    for s, d, w in true_edges:
        a_true[s, d] = w
    off6 = ~np.eye(6, dtype=bool)
    yt_dir = (np.abs(a_true[off6]) > 0).astype(int)
    sd_dir = np.abs(adj_syn[off6])
    pd_dir = (sd_dir > 1e-12).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(yt_dir, pd_dir, average="binary", zero_division=0)
    auroc = float(roc_auc_score(yt_dir, sd_dir))

    a_undir = (np.abs(a_true) + np.abs(a_true.T)) > 0
    p_undir = (np.abs(adj_syn) + np.abs(adj_syn.T)) > 1e-12
    iu = np.triu_indices(6, 1)
    pru, rcu, f1u, _ = precision_recall_fscore_support(
        a_undir[iu].astype(int), p_undir[iu].astype(int), average="binary", zero_division=0
    )

    return {
        "n_channels": 6,
        "n_true_edges": len(true_edges),
        "directed_precision": round(float(pr), 4),
        "directed_recall": round(float(rc), 4),
        "directed_f1": round(float(f1), 4),
        "directed_auroc": round(auroc, 4),
        "undirected_precision": round(float(pru), 4),
        "undirected_recall": round(float(rcu), 4),
        "undirected_f1": round(float(f1u), 4),
    }


def run_p500_multilayer_benchmark(p500_csv: Path | None) -> dict:
    print("=== 4. High-Dimensional p=500 Modular Multilayer Benchmark ===")
    if p500_csv is not None and p500_csv.exists():
        csv_bytes = p500_csv.read_bytes()
        source = str(p500_csv)
    else:
        # Build a 500-feature matrix from the bundled 84-OTU leaf dataset with mild log-normal jitter
        leaf_df, _ = _load_bundled_microbiome()
        rng = np.random.default_rng(42)
        reps = []
        idx = 0
        while len(reps) < 500:
            base_col = leaf_df.iloc[:, idx % leaf_df.shape[1]].to_numpy(dtype=float)
            jitter = rng.lognormal(mean=0.0, sigma=0.15, size=len(base_col))
            reps.append(pd.Series(base_col * jitter, index=leaf_df.index, name=f"F{len(reps) + 1}"))
            idx += 1
        csv_bytes = pd.concat(reps, axis=1).to_csv().encode("utf-8")
        source = "bundled_84otu_expanded_to_500"

    t0 = time.perf_counter()
    fit500 = fit_uploaded_csv(csv_bytes, data_mode="quasi_dynamic", n_samples=30, trim_percent=1.0)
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
    m_names = [f"M{k + 1}" for k in range(10)]
    cc500 = pd.DataFrame(curves500.T, index=times500, columns=m_names)
    cqd500 = pd.DataFrame(
        {f"M{k + 1}": qd500[list(lbl500[lbl500 == k].index)].mean(axis=1) for k in range(10)},
        index=qd500.index,
    )
    pf500 = get_power_function_params(cqd500)
    mod500 = IDOPRegressor(max_order=1, nonneg_self=True).fit(cc500, cqd500, power_function_params=pf500)
    adj500 = mod500.adjacency_matrix(cc500, aggregation="mean")
    t500_inter = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    run_regular_glmy(_adj_to_edges(adj500), mode="all_edges_colored", export_vector=False)
    t500_glmy = round(time.perf_counter() - t0, 3)

    return {
        "source": source,
        "n_features_valid": int(len(valid_cols)),
        "n_samples": 88,
        "n_modules": 10,
        "curve_fitting_s": t500_cf,
        "funclu_k10_s": t500_fc,
        "inter_module_asgl_s": t500_inter,
        "inter_module_glmy_s": t500_glmy,
        "total_multilayer_s": round(t500_cf + t500_fc + t500_inter + t500_glmy, 3),
    }


def main():
    parser = argparse.ArgumentParser(description="Run robustness and ground-truth validations for idopNetwork Web.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "output" / "results",
        help="Directory for input/output result files",
    )
    parser.add_argument(
        "--p500-csv",
        type=Path,
        default=None,
        help="Optional path to 500-OTU Boechera leaf CSV (defaults to bundled 84-OTU expansion)",
    )
    parser.add_argument("--n-boot", type=int, default=20, help="Number of microbiome bootstrap resamples")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    out = {
        "microbiome_validation": run_microbiome_bootstrap_and_lasso_ode(args.out_dir, n_boot=args.n_boot),
        "ecg_validation": run_ecg_split_half_and_fourier_ablation(),
        "synthetic_coupled_signals": run_synthetic_coupled_signal_benchmark(),
        "p500_multilayer": run_p500_multilayer_benchmark(args.p500_csv),
    }
    out_path = args.out_dir / "validation_summary.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved validation summary to {out_path}")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
