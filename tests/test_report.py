import re
from pathlib import Path

import pytest

from sentext.pipeline import profile
from sentext.quality import FLAG_NAMES
from sentext.report import EXPLANATIONS, render_html
from sentext.schema import Config

SAMPLE = Path(__file__).parent.parent / "src" / "sentext" / "assets" / "sample.csv"


@pytest.fixture(scope="module")
def outcome(tmp_path_factory):
    return profile(SAMPLE, Config(date_column="date"), out_dir=tmp_path_factory.mktemp("out"))


def test_report_is_written_and_has_every_section(outcome) -> None:
    html = outcome.html_path.read_text(encoding="utf-8")
    assert html.startswith("<!doctype html>")
    for heading in (
        "Sentiment",
        "Themes",
        "Sentiment by month",
        "Emotions",
        "Keywords",
        "Data quality",
    ):
        assert f"<h2>{heading}</h2>" in html
    assert "sample.csv" in html and "2026-05" in html
    for theme in outcome.report["themes"]:
        assert theme["terms"][0] in html


def test_report_is_self_contained(outcome) -> None:
    """No scripts and nothing fetched from anywhere: it must open offline and be safe to share."""
    html = outcome.html_path.read_text(encoding="utf-8")
    assert "<script" not in html.lower()
    assert not re.search(r"""(?:src|href)\s*=\s*["']?(?:https?:)?//""", html, flags=re.I)
    assert "@import" not in html and "url(" not in html
    assert not re.search(r"\son\w+\s*=", html)


def test_text_from_the_file_is_escaped(tmp_path: Path) -> None:
    attack = '<script>alert("x")</script><img src=x onerror=alert(1)>'
    path = tmp_path / "bad<name>.csv"
    rows = [f'"{attack} battery {i} is great"' for i in range(6)]
    path.write_text('"col<b>umn"\n' + "\n".join(rows) + "\n", encoding="utf-8")
    html = profile(path, out_dir=tmp_path).html_path.read_text(encoding="utf-8")
    assert "<script>alert" not in html and "<img src=x" not in html
    assert "&lt;script&gt;" in html
    assert "bad&lt;name&gt;.csv" in html and "col&lt;b&gt;umn" in html


def test_every_quality_flag_has_an_explanation() -> None:
    assert set(EXPLANATIONS) == set(FLAG_NAMES.values())


def test_report_without_dates_or_themes_still_renders(tmp_path: Path) -> None:
    path = tmp_path / "two.csv"
    path.write_text("comment\nLovely screen\nBattery died\n", encoding="utf-8")
    html = render_html(profile(path).report)
    assert "<h2>Themes</h2>" not in html and "Sentiment by month" not in html
    assert "<h2>Sentiment</h2>" in html
