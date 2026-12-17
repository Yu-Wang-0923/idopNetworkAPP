"""Verify default English UI, full en/zh key parity, and localized chart HTML."""
import re

from idopnetwork_app import i18n
from idopnetwork_app.charts import curve_fitting_html, funclu_html

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def test_default_language_is_english_and_keys_match():
    assert i18n.DEFAULT == "en"
    assert set(i18n.STRINGS["en"]) == set(i18n.STRINGS["zh"])


def test_curve_fitting_html_english_has_no_cjk():
    panels = [{"name": "G1", "xs": [1.0, 2.0], "ys": [1.0, 2.0], "curveX": [1.0, 2.0], "curveY": [1.0, 2.0]}]
    html_en = curve_fitting_html.render(panels, lang="en")
    assert not _CJK_RE.search(html_en)
    assert "Export SVG (physical size)" in html_en
    assert "@media (max-width:900px){.page{" in html_en
    html_zh = curve_fitting_html.render(panels, lang="zh")
    assert "导出 SVG（物理尺寸）" in html_zh


def test_funclu_html_english_has_no_cjk():
    panels = [{
        "name": "M1",
        "size": 2,
        "series": [{
            "cond": "C1",
            "dcolor": "#1f77b4",
            "band": "#dbe5f2",
            "xs": [1.0, 2.0],
            "mean": [1.0, 2.0],
            "lo": [0.8, 1.8],
            "hi": [1.2, 2.2],
            "members": [[1.0, 2.0]],
        }],
    }]
    html_en = funclu_html.render(panels, conditions=["C1"], lang="en")
    assert not _CJK_RE.search(html_en)
    assert "Export SVG (physical size)" in html_en
    assert "@media (max-width:900px){.page{" in html_en
    html_zh = funclu_html.render(panels, conditions=["C1"], lang="zh")
    assert "导出 SVG（物理尺寸）" in html_zh
