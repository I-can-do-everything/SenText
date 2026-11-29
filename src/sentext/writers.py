"""Writing the input back out with the new columns added."""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path

from sentext.readers import Source, iter_batches

# A cell starting with one of these is run as a formula by Excel, LibreOffice
# and Google Sheets. "=HYPERLINK(...)" in a review someone typed becomes a
# live link in the spreadsheet of whoever opens the export.
_FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r")


def _is_number(value: str) -> bool:
    try:
        float(value)
    except ValueError:
        return False
    return True


def sanitize_cell(value: str) -> str:
    """Make a cell safe to open in a spreadsheet.

    A leading apostrophe tells the spreadsheet to treat the cell as text.
    Plain numbers such as -5 or +3.2 are left alone: they are not formulas,
    and changing them would break anyone doing arithmetic on the column.
    """
    if value.startswith(_FORMULA_STARTS) and not _is_number(value):
        return "'" + value
    return value


def write_csv(
    source: Source,
    new_columns: Mapping[str, Sequence[object]],
    out: str | Path,
    sanitize: bool = True,
    max_rows: int | None = None,
) -> int:
    """Read ``source`` again and write every row with ``new_columns`` appended.

    Each new column needs exactly one value per row read. Returns the number
    of rows written.
    """
    clash = sorted(set(new_columns) & set(source.columns))
    if clash:
        raise ValueError(f"the file already has these columns: {', '.join(clash)}")
    lengths = {len(values) for values in new_columns.values()}
    if len(lengths) > 1:
        raise ValueError("the new columns have different lengths")
    expected = lengths.pop() if lengths else None

    clean = sanitize_cell if sanitize else str
    names = [*source.columns, *new_columns]
    written = 0
    with Path(out).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([clean(name) for name in names])
        for batch in iter_batches(source, max_rows=max_rows):
            for row in batch.rows:
                if expected is not None and written >= expected:
                    raise ValueError("the file has more rows now than when it was analysed")
                original = [clean(row.get(column, "")) for column in source.columns]
                added = [clean(str(values[written])) for values in new_columns.values()]
                writer.writerow([*original, *added])
                written += 1
    if expected is not None and written != expected:
        raise ValueError(f"expected {expected} rows, the file now has {written}")
    return written
