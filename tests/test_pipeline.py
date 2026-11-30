import csv
import json
from pathlib import Path

import numpy as np
import pytest

from sentext.pipeline import parse_date, positivity, profile
from sentext.schema import Config, Progress

SAMPLE = Path(__file__).parent.parent / "src" / "sentext" / "assets" / "sample.csv"
NEW_COLUMNS = [
    "sx_sentiment",
    "sx_sentiment_confidence",
    "sx_needs_review",
    "sx_positivity",
    "sx_intensity",
    "sx_emotions",
    "sx_theme",
    "sx_keywords",
    "sx_flags",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    return profile(SAMPLE, Config(date_column="date"), out_dir=out)


def test_every_row_comes_back_with_its_own_columns_untouched(result) -> None:
    before, after = read_csv(SAMPLE), read_csv(result.csv_path)
    assert len(after) == len(before) == 200
    assert list(after[0]) == ["id", "date", "rating", "review", *NEW_COLUMNS]
    for old, new in zip(before, after, strict=True):
        assert new["id"] == old["id"] and new["date"] == old["date"]
        # The one formula in the sample is defused; everything else is identical.
        assert new["review"] in (old["review"], "'" + old["review"])
    assert sum(new["review"].startswith("'=") for new in after) == 1


def test_rows_the_models_cannot_read_get_empty_cells_but_keep_their_flags(result) -> None:
    rows = read_csv(result.csv_path)
    empty = [row for row in rows if "empty" in row["sx_flags"]]
    foreign = [row for row in rows if "not_latin_script" in row["sx_flags"]]
    assert len(empty) == 2 and len(foreign) == 1
    for row in [*empty, *foreign]:
        assert row["sx_sentiment"] == "" and row["sx_positivity"] == "" and row["sx_theme"] == ""


def test_sentiment_agrees_with_the_star_ratings(result) -> None:
    """The sample has a rating next to each review, which the tool never reads.

    Measured: 80 of the 86 reviews rated 4 or 5 come out positive, and 62 of
    the 72 rated 1 or 2 come out negative. Some reviews mix praise for one
    thing with a complaint about another, so 100% is not the target.
    """
    rows = read_csv(result.csv_path)
    good = [row for row in rows if row["rating"] in ("4", "5")]
    bad = [row for row in rows if row["rating"] in ("1", "2")]
    assert sum(row["sx_sentiment"] == "positive" for row in good) / len(good) > 0.8
    assert sum(row["sx_sentiment"] == "negative" for row in bad) / len(bad) > 0.8
    mean_good = sum(int(row["sx_positivity"]) for row in good) / len(good)
    mean_bad = sum(int(row["sx_positivity"]) for row in bad) / len(bad)
    assert mean_good > 75 and mean_bad < 25
    assert any("battery" in row["sx_keywords"] for row in rows)


def test_report_counts_add_up(result) -> None:
    report = result.report
    source = report["source"]
    assert source["rows"] == 200 and source["rows_analysed"] == 197
    assert source["text_column"] == "review"
    assert sum(entry["rows"] for entry in report["sentiment"].values()) == 197
    assert sum(entry["share"] for entry in report["sentiment"].values()) == pytest.approx(
        1, abs=1e-3
    )
    quality = report["quality"]
    assert quality["empty"] == 2 and quality["not_latin_script"] == 1
    assert (
        quality["has_email"] == 1 and quality["has_phone"] == 1 and quality["broken_encoding"] == 1
    )
    assert quality["duplicate"] > 0
    assert 0 <= report["positivity_mean"] <= 100


def test_themes_cover_the_usable_rows_and_have_names_and_examples(result) -> None:
    themes = result.report["themes"]
    assert 3 <= len(themes) <= 10
    assert [t["rows"] for t in themes] == sorted((t["rows"] for t in themes), reverse=True)
    rows = read_csv(result.csv_path)
    assert sum(t["rows"] for t in themes) == sum(row["sx_theme"] != "" for row in rows)
    for theme in themes:
        assert theme["terms"] and 1 <= len(theme["examples"]) <= 3
        assert len(set(theme["examples"])) == len(theme["examples"])
    named = " ".join(term for theme in themes for term in theme["terms"])
    assert "battery" in named and "support" in named and "screen" in named


def test_trends_by_month(result) -> None:
    trends = result.report["trends"]
    months = [entry["month"] for entry in trends["months"]]
    assert months == sorted(months) and months[0] == "2026-05" and len(months) == 6
    assert sum(entry["rows"] for entry in trends["months"]) + trends["rows_without_a_date"] == 197


def test_report_file_is_valid_json_and_matches(result) -> None:
    saved = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert saved["themes"] == result.report["themes"]
    assert saved["report_version"] == 1 and saved["model"] == "baseline"


def test_same_file_gives_the_same_report(result, tmp_path: Path) -> None:
    again = profile(SAMPLE, Config(date_column="date"), out_dir=tmp_path).report
    for key in ("sentiment", "emotion", "themes", "keywords", "quality", "trends"):
        assert again[key] == result.report[key], key


def test_without_an_output_folder_nothing_is_written(tmp_path: Path) -> None:
    outcome = profile(SAMPLE)
    assert outcome.csv_path is None and outcome.report_path is None
    assert outcome.report["trends"] is None


def test_progress_is_reported_and_ends_at_one() -> None:
    seen: list[Progress] = []
    profile(SAMPLE, Config(batch_size=50), progress=seen.append)
    fractions = [step.fraction for step in seen]
    assert fractions == sorted(fractions) and fractions[-1] == 1.0
    assert seen[-1].rows_done == 200 and {step.stage for step in seen} >= {"analysing", "done"}


def test_max_rows_and_small_batches(tmp_path: Path) -> None:
    outcome = profile(SAMPLE, Config(max_rows=30, batch_size=7), out_dir=tmp_path)
    assert outcome.report["source"]["rows"] == 30
    assert len(read_csv(outcome.csv_path)) == 30


def test_jsonl_input(tmp_path: Path) -> None:
    lines = [
        json.dumps({"n": i, "text": row["review"]}) for i, row in enumerate(read_csv(SAMPLE)[:40])
    ]
    path = tmp_path / "reviews.jsonl"
    path.write_text("\n".join(lines) + "\nnot json\n", encoding="utf-8")
    outcome = profile(path, out_dir=tmp_path)
    assert outcome.report["source"]["format"] == "jsonl"
    assert outcome.report["source"]["rows"] == 40 and outcome.report["source"]["lines_skipped"] == 1
    assert len(read_csv(outcome.csv_path)) == 40


def test_a_tiny_file_still_works(tmp_path: Path) -> None:
    path = tmp_path / "two.csv"
    path.write_text("comment\nLovely screen\nBattery died\n", encoding="utf-8")
    outcome = profile(path, out_dir=tmp_path)
    assert outcome.report["source"]["rows"] == 2 and outcome.report["themes"] == []


def test_helpful_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no column named 'when'"):
        profile(SAMPLE, Config(date_column="when"))
    with pytest.raises(ValueError, match="no column named 'body'"):
        profile(SAMPLE, Config(text_column="body"))


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2026-05-21", (2026, 5, 21)),
        ("2026-05-21T14:30:00", (2026, 5, 21)),
        ("2026-05-21 14:30", (2026, 5, 21)),
        ("21/05/2026", (2026, 5, 21)),
        ("2026/05/21", (2026, 5, 21)),
        ("21.05.2026", (2026, 5, 21)),
        ("", None),
        ("soon", None),
    ],
)
def test_parse_date(value: str, expected: tuple[int, int, int] | None) -> None:
    parsed = parse_date(value)
    assert (parsed and (parsed.year, parsed.month, parsed.day)) == expected


def test_positivity_scale() -> None:
    scores = positivity(np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [0.5, 0, 0.5]]))
    assert scores.tolist() == [0, 50, 100, 50]


def test_the_encoder_is_blended_in_when_one_is_installed(monkeypatch, tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    from sentext.encoder import EncoderAnalyzer

    fixture = Path(__file__).parent / "fixtures" / "tiny_encoder"
    monkeypatch.setattr(
        "sentext.pipeline.load_encoder", lambda backend: (EncoderAnalyzer(fixture), None)
    )
    with_encoder = profile(SAMPLE, Config(max_rows=40), out_dir=tmp_path)
    assert with_encoder.report["model"] == "encoder (tiny-fixture)"
    assert len(read_csv(with_encoder.csv_path)) == 40
    # The fixture is random weights mixed half and half with the baseline,
    # so the answers move but stay sane.
    shares = [entry["share"] for entry in with_encoder.report["sentiment"].values()]
    assert sum(shares) == pytest.approx(1, abs=1e-3)


def test_asking_for_a_missing_encoder_falls_back_with_a_notice() -> None:
    report = profile(SAMPLE, Config(max_rows=20, backend="encoder")).report
    if report["model"] == "baseline":
        assert "using the baseline models" in report["notice"]
    assert profile(SAMPLE, Config(max_rows=20, backend="baseline")).report["notice"] is None


def test_rows_the_model_is_unsure_of_are_marked_for_review(tmp_path: Path) -> None:
    result = profile(SAMPLE, Config(), out_dir=tmp_path)
    rows = read_csv(result.csv_path)
    marked = [row for row in rows if row["sx_needs_review"] == "yes"]
    assert 0 < len(marked) < len(rows)
    # The column is rounded to two places, so 0.497 reads as 0.50 and is still marked.
    assert all(float(row["sx_sentiment_confidence"]) <= 0.5 for row in marked)
    assert all(
        float(row["sx_sentiment_confidence"]) >= 0.5
        for row in rows
        if row["sx_needs_review"] == "" and row["sx_sentiment_confidence"]
    )
    assert result.report["needs_review"] == {
        "rows": len(marked),
        "share": round(len(marked) / result.report["source"]["rows_analysed"], 4),
        "confidence_below": 0.5,
    }
    assert "sx_needs_review" in result.html_path.read_text(encoding="utf-8")


def test_the_review_line_can_be_moved(tmp_path: Path) -> None:
    nobody = profile(SAMPLE, Config(review_below=0.0), out_dir=tmp_path / "a")
    assert nobody.report["needs_review"]["rows"] == 0
    assert "sx_needs_review" not in nobody.html_path.read_text(encoding="utf-8")
    everybody = profile(SAMPLE, Config(review_below=1.01), out_dir=tmp_path / "b")
    assert everybody.report["needs_review"]["rows"] == everybody.report["source"]["rows_analysed"]


def test_intensity_column_and_mean(tmp_path: Path) -> None:
    result = profile(SAMPLE, Config(), out_dir=tmp_path)
    rows = read_csv(result.csv_path)
    values = [int(row["sx_intensity"]) for row in rows if row["sx_intensity"]]
    assert len(values) == result.report["source"]["rows_analysed"]
    assert all(0 <= value <= 100 for value in values) and len(set(values)) > 10
    assert result.report["intensity_mean"] == pytest.approx(sum(values) / len(values), abs=0.05)
