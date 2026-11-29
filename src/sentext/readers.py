"""Reading CSV and JSONL files a batch at a time.

A file is never loaded whole. It is read twice: once to analyse it and once
to write it back out with the new columns, and both passes go through
``iter_batches`` so they see exactly the same rows in the same order.
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

# The csv module refuses any field over 131,072 characters unless told
# otherwise, and one long pasted review is enough to hit that.
csv.field_size_limit(10_000_000)

SAMPLE_ROWS = 200


class SourceError(ValueError):
    """The file cannot be used as it is. The message is meant for the person running the tool."""


@dataclass
class Source:
    path: Path
    format: str  # "csv" or "jsonl"
    columns: list[str]
    text_column: str
    delimiter: str = ","
    size_bytes: int = 0
    # Lines that could not be parsed. Filled in as the file is read.
    skipped: int = field(default=0, compare=False)


@dataclass
class Batch:
    rows: list[dict[str, str]]
    texts: list[str]
    # How far into the file the reader has got, for a progress bar.
    bytes_read: int


def _format_of(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        return "jsonl"
    if suffix in (".csv", ".tsv", ".txt"):
        return "csv"
    with path.open("rb") as handle:
        first = handle.read(1).strip()
    return "jsonl" if first == b"{" else "csv"


def _open_text(path: Path) -> tuple[io.BufferedReader, io.TextIOWrapper]:
    raw = path.open("rb")
    # utf-8-sig drops the invisible marker Excel puts at the start of a CSV.
    # Bytes that are not valid UTF-8 become the replacement character
    # instead of stopping the run at row 400,000.
    return raw, io.TextIOWrapper(raw, encoding="utf-8-sig", errors="replace", newline="")


def _as_text(value: object) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _iter_rows(source: Source) -> Iterator[tuple[dict[str, str], int]]:
    raw, text = _open_text(source.path)
    source.skipped = 0
    with raw, text:
        if source.format == "csv":
            reader = csv.DictReader(text, delimiter=source.delimiter)
            for row in reader:
                # A row with more cells than the header puts the extras under
                # the key None. They have no column to go to, so they are dropped.
                row.pop(None, None)
                yield {key: value or "" for key, value in row.items()}, raw.tell()
            return
        for line in text:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                source.skipped += 1
                continue
            if not isinstance(record, dict):
                source.skipped += 1
                continue
            yield {str(key): _as_text(value) for key, value in record.items()}, raw.tell()


def _delimiter_of(path: Path) -> str:
    if path.suffix.lower() == ".tsv":
        return "\t"
    _, text = _open_text(path)
    with text:
        head = text.read(20_000)
    try:
        return csv.Sniffer().sniff(head, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def _longest_text_column(columns: list[str], sample: list[dict[str, str]]) -> str:
    """The column that looks most like free text: the longest values on average."""

    def average_length(column: str) -> float:
        return sum(len(row.get(column, "")) for row in sample) / max(1, len(sample))

    return max(columns, key=average_length)


def open_source(path: str | Path, text_column: str | None = None) -> Source:
    """Look at the start of the file and work out how to read it."""
    path = Path(path)
    if not path.is_file():
        raise SourceError(f"{path} does not exist")
    file_format = _format_of(path)
    source = Source(
        path=path,
        format=file_format,
        columns=[],
        text_column="",
        delimiter=_delimiter_of(path) if file_format == "csv" else ",",
        size_bytes=path.stat().st_size,
    )
    sample: list[dict[str, str]] = []
    for row, _ in _iter_rows(source):
        sample.append(row)
        if len(sample) == SAMPLE_ROWS:
            break
    if not sample:
        raise SourceError(f"{path} has no rows")
    # dict.fromkeys keeps the first seen order and drops repeats. JSONL
    # records need not all have the same keys, hence the whole sample.
    source.columns = list(dict.fromkeys(key for row in sample for key in row))
    if text_column is None:
        source.text_column = _longest_text_column(source.columns, sample)
    elif text_column in source.columns:
        source.text_column = text_column
    else:
        raise SourceError(
            f"no column named {text_column!r}; the file has: {', '.join(source.columns)}"
        )
    return source


def iter_batches(
    source: Source, batch_size: int = 256, max_rows: int | None = None
) -> Iterator[Batch]:
    rows: list[dict[str, str]] = []
    position = 0
    for seen, (row, position) in enumerate(_iter_rows(source)):
        if max_rows is not None and seen == max_rows:
            break
        rows.append(row)
        if len(rows) == batch_size:
            yield Batch(rows, [row.get(source.text_column, "") for row in rows], position)
            rows = []
    if rows:
        yield Batch(rows, [row.get(source.text_column, "") for row in rows], position)
