import csv
from pathlib import Path

import pytest

from sentext.readers import SourceError, iter_batches, open_source
from sentext.writers import sanitize_cell, write_csv

REVIEWS = """id,rating,comment
1,5,"The battery lasts all day, and the screen is lovely."
2,1,"Stopped working after a week.
Returned it."
3,3,Fine
"""


def write(tmp_path: Path, name: str, content: str, encoding: str = "utf-8") -> Path:
    path = tmp_path / name
    path.write_bytes(content.encode(encoding))
    return path


def all_rows(source) -> list[dict[str, str]]:
    return [row for batch in iter_batches(source, batch_size=2) for row in batch.rows]


def test_csv_text_column_is_found_and_quoted_newlines_survive(tmp_path: Path) -> None:
    source = open_source(write(tmp_path, "reviews.csv", REVIEWS))
    assert source.format == "csv"
    assert source.columns == ["id", "rating", "comment"]
    assert source.text_column == "comment"
    rows = all_rows(source)
    assert len(rows) == 3
    assert rows[1]["comment"] == "Stopped working after a week.\nReturned it."


def test_batches_carry_the_texts_and_a_position(tmp_path: Path) -> None:
    source = open_source(write(tmp_path, "reviews.csv", REVIEWS))
    batches = list(iter_batches(source, batch_size=2))
    assert [len(batch.rows) for batch in batches] == [2, 1]
    assert batches[1].texts == ["Fine"]
    assert 0 < batches[0].bytes_read <= batches[1].bytes_read == source.size_bytes


def test_max_rows_stops_early(tmp_path: Path) -> None:
    source = open_source(write(tmp_path, "reviews.csv", REVIEWS))
    assert sum(len(b.rows) for b in iter_batches(source, max_rows=2)) == 2


def test_excel_byte_order_mark_and_semicolons(tmp_path: Path) -> None:
    content = "﻿name;feedback\nAli;Great service, thanks\nSara;Too slow\n"
    source = open_source(write(tmp_path, "export.csv", content))
    assert source.delimiter == ";"
    assert source.columns == ["name", "feedback"]
    assert all_rows(source)[0] == {"name": "Ali", "feedback": "Great service, thanks"}


def test_bad_bytes_do_not_stop_the_read(tmp_path: Path) -> None:
    path = tmp_path / "latin.csv"
    path.write_bytes(b"id,comment\n1,caf\xe9 was lovely\n2,fine\n")
    rows = all_rows(open_source(path))
    assert len(rows) == 2
    assert rows[0]["comment"].startswith("caf")


def test_short_and_long_rows(tmp_path: Path) -> None:
    source = open_source(write(tmp_path, "ragged.csv", "a,b\n1\n2,3,4\n"), text_column="b")
    assert all_rows(source) == [{"a": "1", "b": ""}, {"a": "2", "b": "3"}]


def test_a_very_long_field_is_read(tmp_path: Path) -> None:
    long_text = "word " * 40_000
    source = open_source(write(tmp_path, "long.csv", f'id,comment\n1,"{long_text}"\n'))
    assert len(all_rows(source)[0]["comment"]) == len(long_text)


def test_jsonl_skips_broken_lines_and_counts_them(tmp_path: Path) -> None:
    content = (
        '{"id": 1, "text": "Lovely screen"}\n'
        "this is not json\n"
        "\n"
        '{"id": 2, "text": "Battery died", "tags": ["battery"]}\n'
        "[1, 2]\n"
    )
    source = open_source(write(tmp_path, "data.jsonl", content))
    assert source.format == "jsonl"
    assert source.text_column == "text"
    assert source.columns == ["id", "text", "tags"]
    rows = all_rows(source)
    assert [row["id"] for row in rows] == ["1", "2"]
    assert rows[1]["tags"] == '["battery"]'
    assert source.skipped == 2


def test_helpful_errors(tmp_path: Path) -> None:
    with pytest.raises(SourceError, match="does not exist"):
        open_source(tmp_path / "missing.csv")
    with pytest.raises(SourceError, match="no rows"):
        open_source(write(tmp_path, "empty.csv", "id,comment\n"))
    with pytest.raises(SourceError, match="the file has: id, rating, comment"):
        open_source(write(tmp_path, "reviews.csv", REVIEWS), text_column="review")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("=HYPERLINK(\"http://evil.example\",\"click\")", "'=HYPERLINK(\"http://evil.example\",\"click\")"),
        ("+cmd|' /C calc'!A0", "'+cmd|' /C calc'!A0"),
        ("@SUM(1+1)", "'@SUM(1+1)"),
        ("-2+3+cmd", "'-2+3+cmd"),
        ("\t=1+1", "'\t=1+1"),
        ("-5", "-5"),
        ("+3.2", "+3.2"),
        ("-1e3", "-1e3"),
        ("great product = happy", "great product = happy"),
        ("", ""),
    ],
)  # fmt: skip
def test_sanitize_cell(value: str, expected: str) -> None:
    assert sanitize_cell(value) == expected


def test_written_file_keeps_the_original_columns_and_adds_new_ones(tmp_path: Path) -> None:
    source = open_source(write(tmp_path, "reviews.csv", REVIEWS))
    out = tmp_path / "out.csv"
    written = write_csv(source, {"sx_sentiment": ["positive", "negative", "neutral"]}, out)
    assert written == 3
    with out.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == ["id", "rating", "comment", "sx_sentiment"]
    assert rows[1]["comment"] == "Stopped working after a week.\nReturned it."
    assert [row["sx_sentiment"] for row in rows] == ["positive", "negative", "neutral"]


def test_written_file_neutralises_formulas_from_the_input(tmp_path: Path) -> None:
    content = 'id,comment\n1,"=HYPERLINK(""http://evil.example"")"\n2,-5\n'
    source = open_source(write(tmp_path, "attack.csv", content), text_column="comment")
    out = tmp_path / "out.csv"
    write_csv(source, {"sx_flag": ["a", "b"]}, out)
    with out.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["comment"].startswith("'=HYPERLINK")
    assert rows[1]["comment"] == "-5"
    raw = tmp_path / "raw.csv"
    write_csv(source, {"sx_flag": ["a", "b"]}, raw, sanitize=False)
    assert "'=HYPERLINK" not in raw.read_text(encoding="utf-8")


def test_writer_refuses_mismatched_or_clashing_columns(tmp_path: Path) -> None:
    source = open_source(write(tmp_path, "reviews.csv", REVIEWS))
    with pytest.raises(ValueError, match="more rows now"):
        write_csv(source, {"sx_a": [1, 2]}, tmp_path / "o.csv")
    with pytest.raises(ValueError, match="expected 5 rows, the file now has 3"):
        write_csv(source, {"sx_a": [1, 2, 3, 4, 5]}, tmp_path / "o.csv")
    with pytest.raises(ValueError, match="already has these columns: rating"):
        write_csv(source, {"rating": [1, 2, 3]}, tmp_path / "o.csv")
    with pytest.raises(ValueError, match="different lengths"):
        write_csv(source, {"sx_a": [1, 2, 3], "sx_b": [1]}, tmp_path / "o.csv")


def test_jsonl_can_be_written_out_as_csv(tmp_path: Path) -> None:
    content = '{"id": 1, "text": "Lovely"}\n{"id": 2, "text": "Awful", "extra": "x"}\n'
    source = open_source(write(tmp_path, "data.jsonl", content))
    out = tmp_path / "out.csv"
    write_csv(source, {"sx_n": [1, 2]}, out)
    with out.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0] == {"id": "1", "text": "Lovely", "extra": "", "sx_n": "1"}
    assert rows[1]["extra"] == "x"
