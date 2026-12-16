"""Exercise the actual Streamlit page, with uploads supplied at the I/O boundary."""
import io
from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

PAGE = Path(__file__).resolve().parents[1] / 'packages/idopnetwork-app/src/idopnetwork_app/pages/1_Curve Fitting.py'


def upload(name, frame):
    file = io.BytesIO(frame.to_csv().encode())
    file.name = name
    return file


def _run_fitting_button(app):
    return next(b for b in app.button if b.label == 'Run Fitting')


class CurveFittingPageTests(unittest.TestCase):
    def test_all_features_reach_the_publication_renderer(self):
        from idopnetwork_app.charts.curve_fitting_html import render as render_chart

        frame = pd.DataFrame({f'feature_{i}': [x * (i + 1) for x in range(1, 21)]
                              for i in range(12)})
        app = AppTest.from_file(str(PAGE), default_timeout=60)
        with patch('streamlit.file_uploader', return_value=[upload('many.csv', frame)]), \
             patch('idopnetwork_app.utils.setup_sidebar'), \
             patch('idopnetwork_app.charts.curve_fitting_html.render', wraps=render_chart) as draw:
            app.run()
            _run_fitting_button(app).click().run()
            self.assertFalse(app.exception)
            names = [panel['name'] for panel in draw.call_args.args[0]]
            self.assertEqual(names, list(frame.columns))
            self.assertEqual(len(app.dataframe), 3)

    def test_upload_results_replacement_comparison_and_clear(self):
        frame = pd.DataFrame({'a': range(1, 21), 'b': [x * x for x in range(1, 21)]})
        files = [upload('A.csv', frame), upload('B.csv', frame * 2)]
        app = AppTest.from_file(str(PAGE), default_timeout=60)
        with patch('streamlit.file_uploader', side_effect=lambda *a, **kw: files), \
             patch('idopnetwork_app.utils.setup_sidebar'):
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.dataframe), 0)
            self.assertEqual(len(app.get('download_button')), 2)
            _run_fitting_button(app).click().run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.dataframe), 3)
            self.assertEqual(app.dataframe[1].value.shape[0], 30)
            self.assertNotIn('Dynamic Data', [tab.label for tab in app.tabs])
            self.assertEqual(len(app.get('download_button')), 6)
            old = app.dataframe[0].value.copy()
            app.checkbox[0].check().run()
            self.assertFalse(app.exception)
            # Same filename, different bytes: cached fits must not leak old results.
            files[:] = [upload('A.csv', frame.assign(a=frame.a ** 3))]
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.dataframe), 0)
            _run_fitting_button(app).click().run()
            self.assertFalse(app.exception)
            self.assertFalse(old.equals(app.dataframe[0].value))
            app.number_input(key='fit_n_samples').set_value(12)
            app.number_input(key='fit_trim_percent').set_value(0.0)
            _run_fitting_button(app).click().run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.dataframe[1].value), 12)
            self.assertEqual(app.metric[2].value, '12')
            files[:] = []
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.get('download_button')), 2)
            self.assertEqual(len(app.dataframe), 0)

    def test_partial_failure_is_visible_and_does_not_block_valid_files(self):
        app = AppTest.from_file(str(PAGE), default_timeout=60)
        files = [upload('bad.csv', pd.DataFrame({'a': [1, 1]})),
                 upload('good.csv', pd.DataFrame({'a': [1, 2, 3]}))]
        with patch('streamlit.file_uploader', return_value=files), \
             patch('idopnetwork_app.utils.setup_sidebar'):
            app.run()
            _run_fitting_button(app).click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.error), 1)
        self.assertTrue(any('1 / 2' in w.value for w in app.warning))
        self.assertEqual(len(app.get('download_button')), 6)

    def test_one_click_microbiome_example_loads_and_fits(self):
        app = AppTest.from_file(str(PAGE), default_timeout=60)
        with patch('streamlit.file_uploader', return_value=[]), \
             patch('idopnetwork_app.utils.setup_sidebar'):
            app.run()
            self.assertFalse(app.exception)
            app.button(key='load_microbiome_example').click().run()
            self.assertFalse(app.exception)
            _run_fitting_button(app).click().run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.dataframe), 3)
