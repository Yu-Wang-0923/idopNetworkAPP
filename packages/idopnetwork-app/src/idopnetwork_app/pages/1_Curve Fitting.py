"""Configure and run FunClu v4 fitting for uploaded static CSV data."""
from importlib.resources import files
from hashlib import sha256
import io
import zipfile

import base64
import numpy as np
import streamlit as st

from idopnetwork_app.charts import curve_fitting_html
from idopnetwork_app.curve_fitting_workflow import (
    DATA_MODE_DYNAMIC,
    DATA_MODE_QUASI,
    build_fitting_export,
    fit_uploaded_csv,
)
from idopnetwork_app.utils import load_css, setup_sidebar
from idopnetwork_app.i18n import language, t

_ICON = str(files("idopnetwork_app.static.images") / "TSA.png")
st.set_page_config(page_title="Curve Fitting", page_icon=_ICON, layout="wide",
                   initial_sidebar_state="auto")
load_css()
setup_sidebar()


@st.cache_data(show_spinner=False, max_entries=32)
def _fit(content: bytes, **options):
    return fit_uploaded_csv(content, **options)


def _compact_layout() -> bool:
    """Phones and tablets get one plot per row and a single-line metric row."""
    try:
        ua = st.context.headers.get("User-Agent", "")
    except Exception:
        return False
    return any(token in ua for token in ("Android", "iPhone", "iPad", "Mobile"))


def _make_memory_upload(name: str, data: bytes) -> io.BytesIO:
    buf = io.BytesIO(data)
    buf.name = name
    return buf


def _load_microbiome_example() -> list[io.BytesIO]:
    archive_bytes = (files("idopnetwork_app") / "data" / "boechera_microbiome_example.zip").read_bytes()
    out: list[io.BytesIO] = []
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
        for member in sorted(zf.namelist()):
            if member.endswith(".csv") and not member.startswith("__MACOSX"):
                out.append(_make_memory_upload(member.rsplit("/", 1)[-1], zf.read(member)))
    return out


st.title("Curve Fitting")
with st.container(key="fit-intake"):
    st.markdown(f"## {t('fitting.intake.title')}")
    st.caption(t("fitting.intake.caption"))
    uploaded = st.file_uploader("Upload CSV files", type=["csv"], accept_multiple_files=True,
                                key="curve_fitting_upload_v4", label_visibility="collapsed")
    with st.expander(t("fitting.example.expander")):
        microbiome_col, ecg_col = st.columns(2)
        with microbiome_col:
            m_load, m_dl = st.columns(2)
            if m_load.button(t("fitting.example.microbiome.load"), key="load_microbiome_example", width="stretch"):
                st.session_state["curve_fitting_example_v4"] = {
                    "label": "Boechera stricta Microbiome (Leaf & Root)",
                    "mode": DATA_MODE_QUASI,
                    "files": [
                        (f.name, f.getvalue()) for f in _load_microbiome_example()
                    ],
                }
                st.session_state["fit_data_mode"] = DATA_MODE_QUASI
                st.session_state.pop("curve_fitting_run_v4", None)
            m_dl.download_button(
                t("fitting.example.microbiome.btn"),
                data=(files("idopnetwork_app") / "data" / "boechera_microbiome_example.zip").read_bytes(),
                file_name=t("fitting.example.microbiome.file"),
                mime="application/zip",
                key="download_microbiome_example",
                on_click="ignore",
                width="stretch",
            )
            st.caption(t("fitting.example.microbiome"))
        with ecg_col:
            e_load, e_dl = st.columns(2)
            if e_load.button(t("fitting.example.ecg.load"), key="load_ecg_example", width="stretch"):
                ecg_bytes = (files("idopnetwork_app") / "data" / "ecg_100hz.csv").read_bytes()
                st.session_state["curve_fitting_example_v4"] = {
                    "label": "12-Lead 100 Hz ECG",
                    "mode": DATA_MODE_DYNAMIC,
                    "files": [("ecg_100hz_12lead.csv", ecg_bytes)],
                }
                st.session_state["fit_data_mode"] = DATA_MODE_DYNAMIC
                st.session_state.pop("curve_fitting_run_v4", None)
            e_dl.download_button(
                t("fitting.example.ecg.btn"),
                data=(files("idopnetwork_app") / "data" / "ecg_100hz.csv").read_bytes(),
                file_name=t("fitting.example.ecg.file"),
                mime="text/csv",
                key="download_ecg_example",
                on_click="ignore",
                width="stretch",
            )
            st.caption(t("fitting.example.ecg"))

if uploaded:
    st.session_state.pop("curve_fitting_example_v4", None)
    active_files = list(uploaded)
else:
    loaded_example = st.session_state.get("curve_fitting_example_v4")
    if loaded_example:
        info_col, clear_col = st.columns([4, 1], vertical_alignment="center")
        info_col.info(
            t("fitting.example.loaded", label=loaded_example["label"], count=len(loaded_example["files"]))
        )
        if clear_col.button(t("fitting.example.clear"), key="clear_loaded_example", width="stretch"):
            st.session_state.pop("curve_fitting_example_v4", None)
            st.session_state.pop("curve_fitting_run_v4", None)
            st.rerun()
        active_files = [_make_memory_upload(name, raw) for name, raw in loaded_example["files"]]
    else:
        st.session_state.pop("curve_fitting_run_v4", None)
        st.stop()

uploaded = active_files

names = [file.name for file in uploaded]
if len(names) != len(set(names)):
    st.session_state.pop("curve_fitting_run_v4", None)
    st.error(t("fitting.error.duplicate_filename"))
    st.stop()

st.markdown(f"## {t('fitting.settings.title')}")
MODE_OPTIONS = [DATA_MODE_QUASI, DATA_MODE_DYNAMIC]
MODE_LABELS = {DATA_MODE_QUASI: "Quasi-dynamic", DATA_MODE_DYNAMIC: "Dynamic"}
mode_help = {
    DATA_MODE_QUASI: t("fitting.mode.quasi"),
    DATA_MODE_DYNAMIC: t("fitting.mode.dynamic"),
}

with st.container(key="fit-settings"):
    data_mode = st.segmented_control(
        "Data type",
        options=MODE_OPTIONS,
        format_func=lambda mode: MODE_LABELS[mode],
        default=DATA_MODE_QUASI,
        required=True,
        key="fit_data_mode",
        label_visibility="collapsed",
    ) or DATA_MODE_QUASI
    st.caption(mode_help[data_mode])

    signature = (data_mode,) + tuple(
        (file.name, sha256(file.getvalue()).hexdigest()) for file in uploaded
    )
    previous = st.session_state.get("curve_fitting_run_v4")
    if previous is not None and previous["signature"] != signature:
        st.session_state.pop("curve_fitting_run_v4", None)

    with st.form("curve_fitting_parameters"):
        fields, action = st.columns([2.5, 1], gap="large", vertical_alignment="bottom")
        with fields:
            if data_mode == DATA_MODE_DYNAMIC:
                swt_cols = st.columns(3, gap="medium")
                swt_wavelet = swt_cols[0].selectbox(
                    "Wavelet", ["rbio3.9", "db4", "sym8", "coif3", "bior3.9"],
                    index=0, key="fit_swt_wavelet",
                    help=t("fitting.help.swt_wavelet"),
                )
                swt_level = swt_cols[1].number_input(
                    "SWT level", min_value=1, max_value=10, value=2, step=1,
                    key="fit_swt_level",
                    help=t("fitting.help.swt_level"),
                )
                swt_alpha = swt_cols[2].number_input(
                    "Threshold alpha", min_value=0.0, max_value=5.0, value=0.5,
                    step=0.05, format="%.2f", key="fit_swt_alpha",
                    help=t("fitting.help.swt_alpha"),
                )
                first_transform = "Z_min_add1"
                second_transform = "Log10_1p"
                n_samples = 30
                trim_percent = 1.0
            else:
                methods = ["None", "Z_min_add1", "Log10_1p", "Minmax_0_1"]
                transform_row = st.columns(2, gap="medium")
                first_transform = transform_row[0].selectbox(
                    "First transform", methods, index=1, key="fit_first_transform")
                second_transform = transform_row[1].selectbox(
                    "Second transform", methods, index=2, key="fit_second_transform")
                numeric_row = st.columns(2, gap="medium")
                n_samples = numeric_row[0].number_input(
                    "Sample points", min_value=2, max_value=10000, value=30, step=1,
                    key="fit_n_samples")
                trim_percent = numeric_row[1].number_input(
                    "Remove first rows (%)", min_value=0.0, max_value=99.0, value=1.0,
                    step=0.5, key="fit_trim_percent")
                swt_wavelet, swt_level, swt_alpha = "rbio3.9", 2, 0.5
        with action:
            submitted = st.form_submit_button("Run Fitting", type="primary", width="stretch")
        st.caption(t("fitting.dynamic.note") if data_mode == DATA_MODE_DYNAMIC
                   else t("fitting.transforms.hint"))

if submitted:
    options = dict(
        data_mode=data_mode,
        first_transform=first_transform, second_transform=second_transform,
        n_samples=int(n_samples), trim_percent=float(trim_percent),
        swt_wavelet=str(swt_wavelet), swt_level=int(swt_level),
        swt_alpha=float(swt_alpha),
    )
    results, errors = {}, {}
    for file in uploaded:
        try:
            with st.spinner(f"Fitting {file.name}..."):
                results[file.name] = _fit(file.getvalue(), **options)
        except Exception as exc:
            errors[file.name] = str(exc)
    st.session_state.curve_fitting_run_v4 = dict(
        signature=signature, options=options, results=results, errors=errors,
    )

run = st.session_state.get("curve_fitting_run_v4")
if run is None:
    st.divider()
    with st.container(key="fit-results-empty"):
        st.markdown(f"## {t('fitting.results.title')}")
        st.caption(t("fitting.results.empty"))
    st.stop()

st.divider()
st.markdown(f"## {t('fitting.results.title')}")
for name, error in run["errors"].items():
    st.error(t("fitting.error.failed", name=name, error=error))
results = run["results"]
if not results:
    st.stop()
used = run["options"]
is_dynamic = used.get("data_mode") == DATA_MODE_DYNAMIC
if is_dynamic:
    st.caption(t("fitting.status.dynamic", files=len(results),
                 wavelet=used.get("swt_wavelet"), level=used.get("swt_level"),
                 alpha=used.get("swt_alpha")))
else:
    st.caption(t("fitting.status.quasi", files=len(results),
                 first=used["first_transform"], second=used["second_transform"],
                 samples=used["n_samples"], trim=f"{used['trim_percent']:g}"))
if len(results) != len(uploaded):
    st.warning(f"{len(results)} / {len(uploaded)} files fitted. Downloads contain successful files only.")

pick_col, export_col = st.columns([2.2, 1], gap="medium", vertical_alignment="bottom")
selected = pick_col.selectbox(t("fitting.results.for"), list(results))
try:
    export_col.download_button(t("fitting.download.zip"), data=build_fitting_export(results),
                               file_name="curve_fitting_export.zip", mime="application/zip",
                               width="stretch")
except ValueError as exc:
    st.error(str(exc))

result = results[selected]
quasi, params, samples = (result[k] for k in ("quasi_dynamic", "curve_params", "curve_sample"))
valid = np.isfinite(samples.to_numpy(float)).all(axis=0)
compact = _compact_layout()
if compact:
    st.caption(t("fitting.metrics.compact", fitted=f"{int(valid.sum())} / {len(valid)}",
                 rows=len(quasi), samples=len(samples)))
else:
    cols = st.columns(3)
    cols[0].metric(
        "Features denoised" if is_dynamic else "Features fitted",
        f"{int(valid.sum())} / {len(valid)}", border=True,
    )
    cols[1].metric(
        "Time points" if is_dynamic else "Quasi-dynamic rows", len(quasi), border=True
    )
    cols[2].metric(
        "Annotated samples" if is_dynamic else "Sample points", len(samples), border=True
    )
if not valid.all():
    st.warning("Some features have insufficient positive observations. Their parameters and samples contain NaN and will be excluded from clustering.")

plot_tab, params_tab, samples_tab, quasi_tab = st.tabs(
    ["Curve Fitting Plot", "Curve Parameters", "Curve Samples", "Quasi-dynamic Data"]
)
with plot_tab:
    if is_dynamic:
        per_page = 2 if compact else 6
        ecg_sampling_rate = st.number_input(t("fitting.ecg.sampling_rate"), min_value=1.0, value=100.0,
                                            help=t("fitting.ecg.sampling_rate_help"))
    else:
        # The publication panel lives inside the chart component, so the figure
        # is configured there; the page only decides which features are drawn.
        nrow, ncol = 3, 4
        per_page = 12
    all_features = list(quasi.columns)
    window = 48
    if len(all_features) > window:
        search_col, page_col = st.columns([2.2, 1], vertical_alignment="bottom")
        query = search_col.text_input(
            t("fitting.feature.search"), key="fit_feature_search"
        ).strip().lower()
        matched = [c for c in all_features if query in c.lower()] if query else all_features
        pages = max(1, -(-len(matched) // window))
        page_no = page_col.selectbox(
            t("fitting.feature.page", window=window), range(1, pages + 1),
            key=f"fit_feature_page_{pages}_{len(matched)}",
        )
        features = matched[(page_no - 1) * window:page_no * window]
        st.caption(
            t("fitting.feature.matched", matched=len(matched), total=len(all_features), shown=len(features))
        )
    else:
        features = all_features
    if is_dynamic:
        from idopnetwork_app.ecg_visualization import render_ecg_fitting
        render_ecg_fitting(quasi, samples, features=features[:per_page], key=f"swt_{selected}",
                           sampling_rate=float(ecg_sampling_rate))
    else:
        panels = curve_fitting_html.build_panels(quasi, samples, features)
        chart_html = curve_fitting_html.render(panels, lang=language())
        chart_url = "data:text/html;base64," + base64.b64encode(
            chart_html.encode("utf-8")).decode("ascii")
        st.iframe(chart_url, height=700)
    st.caption(t("fitting.feature.panel_hint", count=len(features)))

for tab, table, suffix in (
    (params_tab, params, "params"),
    (samples_tab, samples, "samples"),
    (quasi_tab, quasi, "quasidynamic"),
):
    with tab:
        max_rows, max_cols = 200, 60
        if table.shape[0] > max_rows or table.shape[1] > max_cols:
            st.dataframe(table.iloc[:max_rows, :max_cols], width="stretch")
            st.caption(
                t(
                    "fitting.preview.truncated",
                    rows=min(max_rows, table.shape[0]),
                    cols=min(max_cols, table.shape[1]),
                    total_rows=table.shape[0],
                    total_cols=table.shape[1],
                )
            )
        else:
            st.dataframe(table, width="stretch")
        st.download_button(f"Download {suffix}.csv", table.to_csv(index=True),
                           file_name=f"{selected.rsplit('.', 1)[0]}_{suffix}.csv",
                           mime="text/csv", key=f"download_{suffix}")

if len(results) > 1:
    with st.expander("Compare fitted curves", expanded=False):
        if st.checkbox("Show comparison"):
            common = list(next(iter(results.values()))["quasi_dynamic"].columns)
            for tables in results.values():
                common = [c for c in common if c in tables["quasi_dynamic"].columns]
            if not common:
                st.info("The uploaded files have no shared features to compare.")
            else:
                compare_pages = max(1, (len(common) + per_page - 1) // per_page)
                compare_page = st.selectbox("Comparison page", range(1, compare_pages + 1))
                subset = common[(compare_page - 1) * per_page:compare_page * per_page]
                if is_dynamic:
                    from idopnetwork_app.ecg_visualization import render_ecg_fitting
                    for name, tables in results.items():
                        st.markdown(f"**{name}**")
                        render_ecg_fitting(tables["quasi_dynamic"], tables["curve_sample"],
                                           features=subset, key=f"compare_swt_{name}",
                                           sampling_rate=float(ecg_sampling_rate))
                else:
                    panels = curve_fitting_html.build_compare_panels(
                        [item["quasi_dynamic"].loc[:, subset] for item in results.values()],
                        [item["curve_sample"].loc[:, subset] for item in results.values()],
                        list(results),
                        subset,
                    )
                    compare_html = curve_fitting_html.render(panels, lang=language())
                    compare_url = "data:text/html;base64," + base64.b64encode(
                        compare_html.encode("utf-8")).decode("ascii")
                    st.iframe(compare_url, height=700)
