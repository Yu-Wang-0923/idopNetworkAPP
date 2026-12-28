"""Exercise the single-layer construction page with real Curve Fitting exports."""
import io
from pathlib import Path
from unittest.mock import patch
import zipfile

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from idopnetwork.analysis.network_analysis import list_from_to_members, load_from_to_from_zip
from idopnetwork_app.curve_fitting_workflow import build_fitting_export, fit_uploaded_csv


PAGE = Path(__file__).resolve().parents[1] / "packages/idopnetwork-app/src/idopnetwork_app/pages/3_NetRecon.py"


def upload_for(algorithm, names):
    rng = np.random.default_rng(42)
    tables = {}
    for name in names:
        if algorithm == "dynamic_idop":
            time = np.arange(128) / 100
            data = np.sin(2 * np.pi * time[:, None] * [2, 2, 3] + rng.random(3))
            frame = pd.DataFrame(data, index=pd.Index(time, name="time"), columns=list("abc"))
            tables[name] = fit_uploaded_csv(frame.to_csv().encode(), data_mode="dynamic")
        else:
            frame = pd.DataFrame(rng.uniform(1, 20, (30, 3)), columns=list("abc"))
            tables[name] = fit_uploaded_csv(frame.to_csv().encode())
        if name == "bad":
            tables[name]["curve_sample"] = tables[name]["curve_sample"][["a"]]
    upload = io.BytesIO(build_fitting_export(tables))
    upload.name = "curve_fitting_export.zip"
    return upload


def click(app, label):
    next(button for button in app.button if button.label == label).click().run()
    assert not app.exception


@pytest.mark.parametrize("algorithm", ["asgl", "static_idop", "dynamic_idop"])
def test_run_all_switch_view_and_export(algorithm):
    names = ["control.csv", "处理.csv"]
    upload = upload_for(algorithm, names)
    app = AppTest.from_file(str(PAGE), default_timeout=90)
    with patch("streamlit.file_uploader", side_effect=lambda **kw: upload if kw["key"] == "netrecon_single_upload" else None), \
         patch("idopnetwork_app.utils.setup_sidebar"):
        app.run()
        app.radio(key="netrecon_idop_algorithm").set_value(algorithm).run()
        click(app, "Run all conditions (2)")
        assert not app.error
        results = app.session_state["netrecon_results"]
        assert list(results) == names
        assert len(app.get("download_button")) == 1
        assert results[names[0]]["model"] is not results[names[1]]["model"]
        assert not results[names[0]]["curve_sample_df"].equals(results[names[1]]["curve_sample_df"])
        archive = app.session_state["netrecon_single_zip"]
        assert list_from_to_members(archive) == [f"{name}/from_to.csv" for name in names]
        with zipfile.ZipFile(io.BytesIO(archive)) as zf:
            for name, result in results.items():
                edges = load_from_to_from_zip(archive, f"{name}/from_to.csv")
                matrix = pd.read_csv(zf.open(f"{name}/adjacency_matrix.csv"), index_col=0)
                pd.testing.assert_frame_equal(matrix, result["adj_df"], check_names=False)
                params = pd.read_csv(zf.open(f"{name}/params.csv"), index_col=0)
                assert params.at["condition", "value"] == name
                assert f"{name}/effect/a.csv" in zf.namelist()
                if algorithm == "dynamic_idop":
                    assert f"{name}/dynamic/network.csv" in zf.namelist()
                else:
                    assert params.at["self_loop_includes_initial", "value"] == "True"
                    effects = pd.read_csv(zf.open(f"{name}/effect/a.csv"), index_col=0)
                    initial = result["model"].coef_.at["intercept", "a"]
                    expected = initial + effects["a"].mean()
                    assert matrix.at["a", "a"] == pytest.approx(expected)
                    loop = edges.loc[(edges["from"] == "a") & (edges["to"] == "a"), "weight"]
                    assert loop.item() == pytest.approx(expected)
        assert "netrecon_comparison" not in app.session_state
        app.button(key="netrecon_compare_draw").click().run()
        assert not app.exception and not app.error
        comparison = app.session_state["netrecon_comparison"]
        assert 'id="matrix-data"' in comparison[1]
        assert 'id="edge-width"' in comparison[1]
        assert '"edgeWidth": "Edge width"' in comparison[1]
        app.selectbox(key="netrecon_result_condition").select(names[1]).run()
        assert app.session_state["netrecon_comparison"] == comparison
        assert not app.exception
        assert app.session_state["netrecon_result"] is results[names[1]]
        assert app.session_state["netrecon_single_zip"] == archive

        # A replacement with the standard export filename must invalidate the batch.
        upload = upload_for(algorithm, ["new.csv"])
        app.run()
        assert not app.exception
        assert not app.session_state["netrecon_results"]
        assert "netrecon_comparison" not in app.session_state
        assert not app.get("download_button")


def test_failed_condition_does_not_block_next_and_single_run_replaces_batch():
    upload = upload_for("static_idop", ["bad", "good"])
    app = AppTest.from_file(str(PAGE), default_timeout=90)
    with patch("streamlit.file_uploader", side_effect=lambda **kw: upload if kw["key"] == "netrecon_single_upload" else None), \
         patch("idopnetwork_app.utils.setup_sidebar"):
        app.run()
        app.radio(key="netrecon_idop_algorithm").set_value("static_idop").run()
        click(app, "Run all conditions (2)")
        assert "bad" in app.error[0].value
        assert all(button.key != "netrecon_compare_draw" for button in app.button)
        assert list_from_to_members(app.session_state["netrecon_single_zip"]) == ["good/from_to.csv"]
        app.selectbox(key="tab1_condition_select").select("good").run()
        click(app, "Run only good")
        assert not app.error
        assert list_from_to_members(app.session_state["netrecon_single_zip"]) == ["from_to.csv"]
        app.selectbox(key="tab1_condition_select").select("bad").run()
        click(app, "Run only bad")
        assert app.error
        assert app.session_state["netrecon_result"] is None
        assert not app.get("download_button")
