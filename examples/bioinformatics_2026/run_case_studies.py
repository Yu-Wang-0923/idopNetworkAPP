"""Reproducible case-study and scalability benchmark runner for idopNetwork Web.

Loads the bundled Boechera stricta leaf/root microbiome ZIP and 12-lead 100 Hz ECG
CSV directly from ``idopnetwork_app.data`` (no external local paths required).
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
import tracemalloc
import zipfile
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _pkg in ("idopnetwork", "idopnetwork-app"):
    _src = _REPO_ROOT / "packages" / _pkg / "src"
    if _src.is_dir() and str(_src) not in sys.path:
        sys.path.insert(0, str(_src))

from idopnetwork.analysis.regular_glmy.workflow import run_regular_glmy
from idopnetwork.clustering.funclu import FunClu, compute_bic_scores
from idopnetwork.curve_fitting.fitting import get_power_function_params
from idopnetwork.network.construction import IDOPRegressor
from idopnetwork.network.dynamic_idop import DynamicIDOPRegressor
from idopnetwork.network.static_idop import StaticIDOPRegressor
from idopnetwork_app.curve_fitting_workflow import fit_uploaded_csv


def load_bundled_microbiome() -> tuple[bytes, bytes]:
    """Return (leaf_csv_bytes, root_csv_bytes) from the bundled microbiome ZIP."""
    archive = (files("idopnetwork_app") / "data" / "boechera_microbiome_example.zip").read_bytes()
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        return zf.read("boechera_leaf_84otu.csv"), zf.read("boechera_root_84otu.csv")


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


def _r2_per_col(obs: pd.DataFrame, pred: pd.DataFrame) -> dict[str, float]:
    common = [c for c in obs.columns if c in pred.columns]
    r2s = {}
    for col in common:
        y = obs[col].to_numpy(dtype=float)
        if len(pred) != len(obs):
            yhat = np.interp(
                obs.index.to_numpy(dtype=float),
                pred.index.to_numpy(dtype=float),
                pred[col].to_numpy(dtype=float),
            )
        else:
            yhat = pred[col].to_numpy(dtype=float)
        ss_res = float(np.sum((y - yhat) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2s[col] = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return r2s


def _barcode_summary(artifacts: dict[str, bytes], folder: str = "01_all_edges_colored") -> dict:
    for cand in (f"{folder}/barcode.csv", f"{folder}/homology_representative_barcode.csv"):
        if cand in artifacts:
            df = pd.read_csv(io.BytesIO(artifacts[cand]))
            out = {}
            for dim in (0, 1, 2):
                sub = df[df["dimension"] == dim] if "dimension" in df.columns else pd.DataFrame()
                finite = sub[np.isfinite(sub["death"])] if not sub.empty else pd.DataFrame()
                out[f"beta{dim}_total"] = int(len(sub))
                out[f"beta{dim}_essential"] = int((~np.isfinite(sub["death"])).sum()) if not sub.empty else 0
                out[f"beta{dim}_finite"] = int(len(finite))
                out[f"beta{dim}_max_pers"] = (
                    float((finite["death"] - finite["birth"]).max()) if not finite.empty else 0.0
                )
            return out
    return {}


def run_microbiome_case_study(out_dir: Path) -> dict:
    print("=== Case Study 1: Boechera stricta Leaf vs Root Microbiome (88 x 84 OTUs) ===")
    leaf_bytes, root_bytes = load_bundled_microbiome()

    t0 = time.perf_counter()
    leaf_fit = fit_uploaded_csv(
        leaf_bytes,
        data_mode="quasi_dynamic",
        first_transform="Z_min_add1",
        second_transform="Log10_1p",
        n_samples=30,
        trim_percent=1.0,
    )
    root_fit = fit_uploaded_csv(
        root_bytes,
        data_mode="quasi_dynamic",
        first_transform="Z_min_add1",
        second_transform="Log10_1p",
        n_samples=30,
        trim_percent=1.0,
    )
    t_fit = time.perf_counter() - t0

    leaf_r2 = _r2_per_col(leaf_fit["quasi_dynamic"], leaf_fit["curve_sample"])
    root_r2 = _r2_per_col(root_fit["quasi_dynamic"], root_fit["curve_sample"])

    t0 = time.perf_counter()
    bic_df = compute_bic_scores(
        [leaf_fit["curve_sample"], root_fit["curve_sample"]],
        k_min=2,
        k_max=9,
        n_random_starts=3,
        random_state=42,
        min_cluster_size=2,
    )
    t_bic = time.perf_counter() - t0
    bic_df.to_csv(out_dir / "microbiome_bic.csv", index=False)

    eligible = bic_df[(bic_df["min_cluster_size"] >= 2) & (bic_df["converged"] == True)]
    if eligible.empty:
        eligible = bic_df[bic_df["min_cluster_size"] >= 2]
    best_row = eligible.loc[eligible["BIC"].idxmin()]
    best_k = int(best_row["K"])

    t0 = time.perf_counter()
    funclu = FunClu(n_components=best_k, random_state=42).fit(
        [leaf_fit["curve_sample"], root_fit["curve_sample"]]
    )
    t_em = time.perf_counter() - t0
    labels = pd.Series(funclu.labels, index=funclu.common_cols, name="cluster")
    cluster_sizes = {f"M{k + 1}": int((labels == k).sum()) for k in range(best_k)}
    labels.to_csv(out_dir / "microbiome_labels.csv")

    center_names = [f"M{k + 1}" for k in range(best_k)]
    cond_data = {
        "Leaf": (0, leaf_fit["curve_sample"], leaf_fit["quasi_dynamic"]),
        "Root": (1, root_fit["curve_sample"], root_fit["quasi_dynamic"]),
    }

    t0 = time.perf_counter()
    inter_results = {}
    intra_results = {}
    for cond, (cond_idx, cs_df, qd_df) in cond_data.items():
        center_times, center_curves = funclu.get_cluster_curves(cond_idx)
        cc_df = pd.DataFrame(center_curves.T, index=center_times, columns=center_names)
        cc_df.index.name = cs_df.index.name or "time"
        center_qd = pd.DataFrame(index=qd_df.index)
        for k, mname in enumerate(center_names):
            cols_k = list(labels[labels == k].index)
            center_qd[mname] = qd_df[cols_k].mean(axis=1)

        pf_params = get_power_function_params(center_qd)
        model = IDOPRegressor(max_order=1, nonneg_self=True).fit(
            cc_df, center_qd, power_function_params=pf_params
        )
        adj = model.adjacency_matrix(cc_df, aggregation="mean")
        pred = model.predict(cc_df)
        adj.to_csv(out_dir / f"microbiome_inter_{cond.lower()}_adj.csv")
        cc_df.to_csv(out_dir / f"microbiome_center_curves_{cond.lower()}.csv")
        edges_all = _adj_to_edges(adj, drop_self=False)
        edges_cross = _adj_to_edges(adj, drop_self=True)
        r2_map = _r2_per_col(center_qd, pred)

        glmy_inter = run_regular_glmy(edges_all, mode="all_edges_colored", export_vector=False)
        glmy_stats = _barcode_summary(glmy_inter["artifacts"])
        for art_name, art_bytes in glmy_inter["artifacts"].items():
            if art_name.endswith((".png", ".csv")):
                out_p = out_dir / f"glmy_inter_{cond.lower()}" / art_name
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_bytes(art_bytes)

        inter_results[cond] = {
            "n_nodes": int(adj.shape[0]),
            "n_cross_edges": int(len(edges_cross)),
            "n_pos_edges": int((edges_cross["weight"] > 0).sum()) if not edges_cross.empty else 0,
            "n_neg_edges": int((edges_cross["weight"] < 0).sum()) if not edges_cross.empty else 0,
            "mean_r2": float(np.nanmean(list(r2_map.values()))),
            "out_degree": {m: int((adj.loc[m].drop(m).abs() > 1e-12).sum()) for m in center_names},
            "in_degree": {m: int((adj[m].drop(m).abs() > 1e-12).sum()) for m in center_names},
            "glmy": glmy_stats,
        }

        intra_results[cond] = {}
        for k, mname in enumerate(center_names):
            cols_k = list(labels[labels == k].index)
            if len(cols_k) < 2:
                continue
            sub_cs = cs_df[cols_k]
            sub_qd = qd_df[cols_k]
            sub_pf = get_power_function_params(sub_qd)
            sub_model = IDOPRegressor(max_order=1, nonneg_self=True).fit(
                sub_cs, sub_qd, power_function_params=sub_pf
            )
            sub_adj = sub_model.adjacency_matrix(sub_cs, aggregation="mean")
            sub_adj.to_csv(out_dir / f"microbiome_intra_{cond.lower()}_{mname}_adj.csv")
            sub_cross = _adj_to_edges(sub_adj, drop_self=True)
            sub_all = _adj_to_edges(sub_adj, drop_self=False)
            sub_glmy = run_regular_glmy(sub_all, mode="all_edges_colored", export_vector=False)
            intra_results[cond][mname] = {
                "n_nodes": int(len(cols_k)),
                "n_cross_edges": int(len(sub_cross)),
                "n_pos_edges": int((sub_cross["weight"] > 0).sum()) if not sub_cross.empty else 0,
                "n_neg_edges": int((sub_cross["weight"] < 0).sum()) if not sub_cross.empty else 0,
                "glmy": _barcode_summary(sub_glmy["artifacts"]),
            }
    t_net_glmy = time.perf_counter() - t0

    return {
        "n_samples_per_cond": 88,
        "n_otus": 84,
        "timing_sec": {
            "curve_fitting_both": round(t_fit, 3),
            "funclu_bic_scan": round(t_bic, 3),
            "funclu_em_fit": round(t_em, 3),
            "multilayer_netrecon_and_glmy": round(t_net_glmy, 3),
        },
        "curve_fitting_r2": {
            "leaf_median": float(np.nanmedian(list(leaf_r2.values()))),
            "leaf_iqr": [float(np.nanpercentile(list(leaf_r2.values()), 25)), float(np.nanpercentile(list(leaf_r2.values()), 75))],
            "root_median": float(np.nanmedian(list(root_r2.values()))),
            "root_iqr": [float(np.nanpercentile(list(root_r2.values()), 25)), float(np.nanpercentile(list(root_r2.values()), 75))],
        },
        "funclu": {
            "best_k": best_k,
            "best_bic": float(best_row["BIC"]),
            "best_si": float(best_row["SI"]) if "SI" in best_row and np.isfinite(best_row["SI"]) else None,
            "cluster_sizes": cluster_sizes,
            "largest_module": max(cluster_sizes, key=cluster_sizes.get),
        },
        "inter_module": inter_results,
        "intra_module": intra_results,
    }


def run_ecg_case_study(out_dir: Path) -> dict:
    print("=== Case Study 2: 12-Lead 100 Hz ECG Dynamic Time-Series ===")
    ecg_bytes = (files("idopnetwork_app") / "data" / "ecg_100hz.csv").read_bytes()

    t0 = time.perf_counter()
    ecg_fit = fit_uploaded_csv(
        ecg_bytes,
        data_mode="dynamic",
        swt_wavelet="rbio3.9",
        swt_level=2,
        swt_alpha=0.5,
    )
    t_swt = time.perf_counter() - t0

    t0 = time.perf_counter()
    dyn = DynamicIDOPRegressor(fs=100.0, r_legendre=3, lasso_alpha=0.1, lasso_threshold=0.9).fit(
        ecg_fit["curve_sample"]
    )
    t_dyn = time.perf_counter() - t0

    adj = dyn.adjacency_matrix(ecg_fit["curve_sample"])
    adj.to_csv(out_dir / "ecg_adj.csv")
    dyn.diagnostics_.to_csv(out_dir / "ecg_diagnostics.csv", index=False)
    dyn.network_.to_csv(out_dir / "ecg_network.csv", index=False)
    ecg_fit["curve_sample"].to_csv(out_dir / "ecg_swt_denoised.csv")
    dyn.predict().to_csv(out_dir / "ecg_predicted.csv")
    for k_eff, df_eff in dyn.effects_.items():
        if isinstance(df_eff, pd.DataFrame):
            df_eff.to_csv(out_dir / f"ecg_effect_{k_eff}.csv")

    edges_all = _adj_to_edges(adj, drop_self=False)
    edges_cross = _adj_to_edges(adj, drop_self=True)

    t0 = time.perf_counter()
    glmy = run_regular_glmy(edges_all, mode="all_edges_colored", export_vector=False)
    t_glmy = time.perf_counter() - t0
    for art_name, art_bytes in glmy["artifacts"].items():
        if art_name.endswith((".png", ".csv")):
            out_p = out_dir / "glmy_ecg" / art_name
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_bytes(art_bytes)

    r2_vals = dyn.diagnostics_["r_squared"].to_numpy(dtype=float)

    return {
        "n_samples": int(ecg_fit["curve_sample"].shape[0]),
        "n_leads": int(ecg_fit["curve_sample"].shape[1]),
        "n_fourier": int(dyn.n_fourier),
        "timing_sec": {
            "swt_denoising": round(t_swt, 3),
            "dynamic_ode_fit": round(t_dyn, 3),
            "glmy": round(t_glmy, 3),
        },
        "r2_mean": float(np.mean(r2_vals)),
        "r2_min": float(np.min(r2_vals)),
        "r2_max": float(np.max(r2_vals)),
        "n_cross_edges": int(len(edges_cross)),
        "n_pos_edges": int((edges_cross["weight"] > 0).sum()) if not edges_cross.empty else 0,
        "n_neg_edges": int((edges_cross["weight"] < 0).sum()) if not edges_cross.empty else 0,
        "glmy": _barcode_summary(glmy["artifacts"]),
    }


def run_scalability_benchmark(out_dir: Path) -> list[dict]:
    print("=== Scalability Benchmark (p = 10, 20, 40, 84 OTUs) ===")
    leaf_bytes, _ = load_bundled_microbiome()
    leaf_df = pd.read_csv(io.BytesIO(leaf_bytes), index_col=0)
    rows = []
    for p in (10, 20, 40, 84):
        sub_df = leaf_df.iloc[:, :p]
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

    pd.DataFrame(rows).to_csv(out_dir / "scalability_benchmark.csv", index=False)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Run idopNetwork Web case studies and scalability benchmark.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "output" / "results",
        help="Directory to write result tables and summary.json",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "microbiome": run_microbiome_case_study(args.out_dir),
        "ecg": run_ecg_case_study(args.out_dir),
        "benchmark": run_scalability_benchmark(args.out_dir),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved summary to {args.out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
