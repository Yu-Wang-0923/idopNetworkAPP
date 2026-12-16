"""Streamlit controls for regular GLMY persistence, recovery and representatives."""
from __future__ import annotations

from hashlib import sha256
import io
import zipfile

import pandas as pd
import streamlit as st

from idopnetwork.analysis.network_analysis import (
    load_from_to_from_zip,
    member_display_label,
)
from idopnetwork.analysis.regular_glmy.workflow import DEFAULT_MODE, MODES, run_regular_glmy
from idopnetwork_app.i18n import t


@st.cache_data(show_spinner=False, max_entries=32)
def _run(frame: pd.DataFrame, **options) -> dict:
    """Cache completed artifacts across harmless UI reruns."""
    return run_regular_glmy(frame, **options)


def _render_single_result(result: dict, *, key_prefix: str = "regular") -> None:
    """Render one GLMY run's download button, figures, and result tables."""
    st.success(t("glmy.done", mode=result["mode"]))
    if result["removed_self_loops"]:
        st.caption(t("glmy.removed_self_loops", count=result["removed_self_loops"]))
    st.download_button(
        "Download GLMY results ZIP",
        result["zip"],
        file_name=f"glmy_{result['mode']}.zip",
        mime="application/zip",
        key=f"{key_prefix}_zip_dl",
    )
    st.caption(t("glmy.barcode.note"))
    artifacts = result["artifacts"]
    for folder, label in (
        ("01_all_edges_colored", "all_edges_colored"),
        ("02_separate_signs/positive", "positive"),
        ("02_separate_signs/negative", "negative"),
    ):
        images = [
            name
            for name in artifacts
            if name.startswith(folder + "/") and name.endswith(".png")
        ]
        if not images:
            continue
        st.markdown(f"#### {label}")
        view_labels = [
            "Filtration process",
            "Barcode",
            "β₁ representatives",
            "β₂ representatives",
        ]
        views = st.tabs([*view_labels, "Tables"])
        for view, view_label, filename in zip(
            views[:4],
            view_labels,
            (
                "filtration_process.png",
                "barcode.png",
                "homology_representative_beta1.png",
                "homology_representative_beta2.png",
            ),
        ):
            with view:
                name = f"{folder}/{filename}"
                if name in artifacts:
                    st.image(artifacts[name], width="stretch", caption=f"{label} · {view_label}")
                    st.download_button(
                        f"Download {filename}",
                        artifacts[name],
                        filename,
                        mime="image/png",
                        key=f"{key_prefix}_download_{name}",
                    )
                else:
                    st.caption(t("glmy.barcode.in_filtration"))
        with views[4]:
            tables = [
                name
                for name in artifacts
                if name.startswith(folder + "/") and name.endswith(".csv")
            ]
            chosen = st.selectbox(
                "Result table", tables, key=f"{key_prefix}_table_{folder}"
            )
            st.dataframe(pd.read_csv(io.BytesIO(artifacts[chosen])), width="stretch")
            st.download_button(
                "Download CSV",
                artifacts[chosen],
                chosen.rsplit("/", 1)[-1],
                mime="text/csv",
                key=f"{key_prefix}_csv_{folder}",
            )


def _count_barcode_intervals(artifacts: dict[str, bytes], folder: str) -> tuple[int, int, int]:
    """Read Betti interval counts from barcode.csv inside ``folder``."""
    for candidate in (
        f"{folder}/barcode.csv",
        f"{folder}/homology_representative_barcode.csv",
    ):
        if candidate in artifacts:
            df = pd.read_csv(io.BytesIO(artifacts[candidate]))
            if "dimension" in df.columns:
                return tuple(
                    int((df["dimension"] == deg).sum()) for deg in (0, 1, 2)
                )
    return (0, 0, 0)


def _run_batch_glmy(
    zip_bytes: bytes,
    selected_members: list[str],
    *,
    mode: str,
    n_stages: int,
    max_columns: int,
    thresholds: list[float] | None,
    export_vector: bool,
) -> dict:
    """Execute regular GLMY across all selected sub-networks and bundle outputs."""
    total = max(len(selected_members), 1)
    progress = st.progress(0.0, text=t("glmy.batch.preparing"))
    status = st.empty()

    entries: list[dict] = []
    summary_rows: list[dict] = []
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as out_zip:
        for idx, member_path in enumerate(selected_members, start=1):
            label = member_display_label(member_path)
            status.text(t("glmy.batch.computing", idx=idx, total=total, label=label))
            df = load_from_to_from_zip(zip_bytes, member_path)
            n_edges = int(len(df))
            n_nodes_raw = len(set(df["from"]).union(set(df["to"]))) if not df.empty else 0
            if df.empty:
                summary_rows.append(
                    {
                        "subnetwork": label,
                        "n_nodes": 0,
                        "n_edges": 0,
                        "removed_self_loops": 0,
                        "beta0_intervals": 0,
                        "beta1_intervals": 0,
                        "beta2_intervals": 0,
                        "status": "skipped (empty)",
                    }
                )
                progress.progress(idx / total)
                continue

            try:
                res = _run(
                    df,
                    mode=mode,
                    n_stages=int(n_stages),
                    max_columns=int(max_columns),
                    thresholds=thresholds,
                    export_vector=export_vector,
                )
            except Exception as exc:
                summary_rows.append(
                    {
                        "subnetwork": label,
                        "n_nodes": n_nodes_raw,
                        "n_edges": n_edges,
                        "removed_self_loops": 0,
                        "beta0_intervals": 0,
                        "beta1_intervals": 0,
                        "beta2_intervals": 0,
                        "status": f"failed: {exc}",
                    }
                )
            else:
                b0, b1, b2 = _count_barcode_intervals(
                    res["artifacts"], "01_all_edges_colored"
                )
                summary_rows.append(
                    {
                        "subnetwork": label,
                        "n_nodes": int(res["n_nodes"]),
                        "n_edges": n_edges,
                        "removed_self_loops": int(res["removed_self_loops"]),
                        "beta0_intervals": b0,
                        "beta1_intervals": b1,
                        "beta2_intervals": b2,
                        "status": "ok",
                    }
                )
                for art_name, art_bytes in res["artifacts"].items():
                    out_zip.writestr(f"{label}/{art_name}", art_bytes)
                entries.append(
                    {"member": member_path, "label": label, "result": res}
                )
            progress.progress(idx / total)

        summary_df = pd.DataFrame(summary_rows)
        out_zip.writestr("summary.csv", summary_df.to_csv(index=False).encode("utf-8-sig"))

    status.empty()
    progress.empty()
    return {
        "mode": mode,
        "summary_df": summary_df,
        "entries": entries,
        "zip": bundle.getvalue(),
    }


def _render_batch_grid(
    entries: list[dict],
    *,
    folder: str,
    filename: str,
    view_label: str,
    n_cols: int = 2,
) -> None:
    """Display one figure type across every completed sub-network in a grid."""
    available = [
        entry
        for entry in entries
        if f"{folder}/{filename}" in entry["result"]["artifacts"]
    ]
    if not available:
        if filename == "barcode.png":
            st.caption(t("glmy.batch.separate_signs_note"))
        else:
            st.info(t("glmy.batch.no_fig", view=view_label))
        return

    cols = st.columns(min(n_cols, len(available)))
    for idx, entry in enumerate(available):
        label = entry["label"]
        img_bytes = entry["result"]["artifacts"][f"{folder}/{filename}"]
        with cols[idx % len(cols)]:
            st.markdown(f"**{label}**")
            st.image(img_bytes, width="stretch")
            safe_key = f"batch_dl_{folder}_{entry['member']}_{filename}"
            st.download_button(
                f"Download {filename}",
                img_bytes,
                file_name=f"{label.replace('/', '_')}_{filename}",
                mime="image/png",
                key=safe_key,
            )


def _render_batch_results(batch: dict) -> None:
    """Render summary table, combined ZIP download, and all-in-one figure grids."""
    summary_df: pd.DataFrame = batch["summary_df"]
    entries: list[dict] = batch["entries"]
    ok_count = int((summary_df["status"] == "ok").sum()) if not summary_df.empty else 0
    st.success(
        t("glmy.batch.done", ok=ok_count, total=len(summary_df), mode=batch["mode"])
    )
    st.download_button(
        "Download All GLMY Results ZIP",
        batch["zip"],
        file_name=f"glmy_all_{batch['mode']}.zip",
        mime="application/zip",
        key="regular_glmy_batch_zip_dl",
    )

    if not entries:
        st.dataframe(summary_df, width="stretch", hide_index=True)
        return

    folder = "01_all_edges_colored"
    if batch["mode"] == "separate_signs":
        folder_options = [
            "01_all_edges_colored",
            "02_separate_signs/positive",
            "02_separate_signs/negative",
        ]
        folder = st.selectbox(
            t("glmy.batch.sign_branch"),
            options=folder_options,
            index=0,
            key="regular_glmy_batch_folder_select",
        )

    tab_sum, tab_filt, tab_bar, tab_b1, tab_b2, tab_detail = st.tabs(
        [
            "Summary",
            f"Filtration process ({len(entries)})",
            f"Barcode ({len(entries)})",
            f"β₁ representatives ({len(entries)})",
            f"β₂ representatives ({len(entries)})",
            t("glmy.batch.detail_tab"),
        ]
    )
    with tab_sum:
        st.dataframe(summary_df, width="stretch", hide_index=True)
    with tab_filt:
        _render_batch_grid(
            entries,
            folder=folder,
            filename="filtration_process.png",
            view_label="Filtration process",
            n_cols=2,
        )
    with tab_bar:
        _render_batch_grid(
            entries,
            folder=folder,
            filename="barcode.png",
            view_label="Barcode",
            n_cols=2,
        )
    with tab_b1:
        _render_batch_grid(
            entries,
            folder=folder,
            filename="homology_representative_beta1.png",
            view_label="β₁ representatives",
            n_cols=2,
        )
    with tab_b2:
        _render_batch_grid(
            entries,
            folder=folder,
            filename="homology_representative_beta2.png",
            view_label="β₂ representatives",
            n_cols=2,
        )
    with tab_detail:
        labels = [e["label"] for e in entries]
        picked = st.selectbox(
            t("glmy.batch.select_subnetwork"),
            labels,
            key="regular_glmy_batch_detail_select",
        )
        chosen_entry = entries[labels.index(picked)]
        artifacts = chosen_entry["result"]["artifacts"]
        tables = [
            name
            for name in artifacts
            if name.startswith(folder + "/") and name.endswith(".csv")
        ]
        if tables:
            tbl = st.selectbox("Result table", tables, key="regular_glmy_batch_table_select")
            st.dataframe(pd.read_csv(io.BytesIO(artifacts[tbl])), width="stretch")
            st.download_button(
                "Download CSV",
                artifacts[tbl],
                file_name=f"{picked.replace('/', '_')}_{tbl.rsplit('/', 1)[-1]}",
                mime="text/csv",
                key="regular_glmy_batch_csv_dl",
            )


def render_glmy_analysis(
    from_to_df: pd.DataFrame | None,
    member: str | None,
    *,
    zip_bytes: bytes | None = None,
    members: list[str] | None = None,
) -> None:
    """Render regular GLMY analysis for either one network or a multi-layer ZIP batch."""
    is_multilayer = bool(zip_bytes is not None and members and len(members) > 1)
    if not is_multilayer:
        if from_to_df is None:
            st.info(t("glmy.need_upload"))
            return
        if from_to_df.empty:
            st.warning(t("glmy.empty_edges"))
            return

    st.caption(t("glmy.caption"))

    run_scope = "single"
    selected_members: list[str] = []
    if is_multilayer and members is not None:
        current_label = member_display_label(member or members[0])
        run_scope = st.radio(
            t("glmy.scope.label"),
            options=["all", "single"],
            format_func=lambda opt: (
                t("glmy.scope.all", count=len(members))
                if opt == "all"
                else t("glmy.scope.single", label=current_label)
            ),
            index=0,
            horizontal=True,
            key="regular_glmy_scope",
        )
        if run_scope == "all":
            selected_members = st.multiselect(
                t("glmy.scope.select_members"),
                options=members,
                default=members,
                format_func=member_display_label,
                key="regular_glmy_batch_members",
            )

    if run_scope == "single":
        if from_to_df is None:
            st.info(t("glmy.need_upload"))
            return
        if from_to_df.empty:
            st.warning(t("glmy.empty_edges"))
            return
        signature = sha256(
            (str(member) + from_to_df.to_csv(index=False)).encode()
        ).hexdigest()
    else:
        if not selected_members:
            st.warning(t("glmy.scope.select_one"))
            return
        assert zip_bytes is not None
        signature = (
            sha256(zip_bytes).hexdigest() + "|" + "|".join(selected_members)
        )

    with st.form("regular_glmy_form"):
        mode = st.selectbox(
            "GLMY mode",
            MODES,
            index=0,
            key="regular_glmy_mode",
            help=t("glmy.mode.help"),
        )
        left, right = st.columns(2)
        n_stages = left.number_input(
            "Filtration stages", min_value=2, max_value=12, value=4, step=1
        )
        max_columns = right.number_input(
            "Representative columns", min_value=1, max_value=8, value=5, step=1
        )
        threshold_text = st.text_input(
            "Filtration values (optional)",
            placeholder="0, 0.3, 0.6, 1.0",
            help=t("glmy.thresholds.help"),
        )
        export_vector = st.checkbox("Export SVG / PDF", value=False)
        submit_label = (
            f"Run All GLMY ({len(selected_members)} networks)"
            if run_scope == "all"
            else "Run GLMY"
        )
        submitted = st.form_submit_button(submit_label, type="primary")

    if submitted:
        try:
            thresholds = (
                [float(value.strip()) for value in threshold_text.split(",")]
                if threshold_text.strip()
                else None
            )
            if run_scope == "all":
                st.session_state.pop("regular_glmy_batch_result", None)
                assert zip_bytes is not None
                batch_result = _run_batch_glmy(
                    zip_bytes,
                    selected_members,
                    mode=mode,
                    n_stages=int(n_stages),
                    max_columns=int(max_columns),
                    thresholds=thresholds,
                    export_vector=export_vector,
                )
                st.session_state["regular_glmy_batch_result"] = (
                    signature,
                    batch_result,
                )
            else:
                st.session_state.pop("regular_glmy_result", None)
                assert from_to_df is not None
                with st.spinner(t("glmy.spinner")):
                    result = _run(
                        from_to_df,
                        mode=mode,
                        n_stages=int(n_stages),
                        max_columns=int(max_columns),
                        thresholds=thresholds,
                        export_vector=export_vector,
                    )
                st.session_state["regular_glmy_result"] = (signature, result)
        except Exception as exc:
            st.error(t("glmy.failed", error=exc))

    if run_scope == "all":
        saved_batch = st.session_state.get("regular_glmy_batch_result")
        if saved_batch is None:
            st.info(t("glmy.prompt.batch", count=len(selected_members)))
            return
        if saved_batch[0] != signature:
            st.info(t("glmy.prompt.batch_stale"))
            return
        _render_batch_results(saved_batch[1])
        return

    saved = st.session_state.get("regular_glmy_result")
    if saved is None:
        st.info(t("glmy.prompt.single"))
        return
    if saved[0] != signature:
        st.info(t("glmy.prompt.single_stale"))
        return
    _render_single_result(saved[1])
