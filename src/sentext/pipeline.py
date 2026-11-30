"""The whole job: read a file, analyse every row, find the themes, write the results.

The file is read twice. The first pass analyses each batch and keeps only
small things per row (a label, a confidence, a short vector). Themes need
every row's vector before any row can be given one, so they are fitted
between the passes. The second pass writes each row back out with its new
columns. Nothing ever holds the whole file in memory as text.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np

from sentext import __version__
from sentext.baseline import BaselineAnalyzer
from sentext.encoder import load_encoder
from sentext.keywords import KeywordTotals, content_terms, row_keywords
from sentext.quality import EMPTY, NOT_LATIN_SCRIPT, QualityChecker, flag_names, summarise
from sentext.readers import iter_batches, open_source
from sentext.report import render_html
from sentext.schema import COLUMN_PREFIX, EMOTIONS, SENTIMENTS, Config, Progress
from sentext.tfidf import Sparse
from sentext.themes import (
    NO_THEME,
    assign_sparse,
    choose_k,
    keep_columns,
    kmeans_sparse,
    stack,
    take_rows,
    theme_terms,
)
from sentext.tone import intensity
from sentext.writers import write_csv

REPORT_VERSION = 1
# Themes are fitted on at most this many rows and then applied to all of them.
THEME_SAMPLE = 20_000
EXAMPLE_CHARS = 300
NEUTRAL = EMOTIONS.index("neutral")
_DATE_FORMATS = ("%Y-%m-%d", "%Y/%m/%d", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y")


@dataclass
class Result:
    report: dict[str, object]
    csv_path: Path | None
    report_path: Path | None
    html_path: Path | None = None


def parse_date(value: str) -> date | None:
    """A date from the common ways of writing one, or None. Times are dropped."""
    value = value.strip()
    if not value:
        return None
    try:
        return datetime.fromisoformat(value).date()
    except ValueError:
        pass
    for pattern in _DATE_FORMATS:
        try:
            return datetime.strptime(value[:10], pattern).date()
        except ValueError:
            continue
    return None


def positivity(sentiment: np.ndarray) -> np.ndarray:
    """Sentiment as one number from 0 to 100: the probabilities weighted 0, 50 and 100."""
    return np.rint(sentiment @ np.array([0.0, 50.0, 100.0])).astype(np.int16)  # type: ignore[no-any-return]


def _shares(counts: np.ndarray, names: tuple[str, ...]) -> dict[str, dict[str, float]]:
    total = max(1, int(counts.sum()))
    return {
        name: {"rows": int(count), "share": round(int(count) / total, 4)}
        for name, count in zip(names, counts, strict=True)
    }


def profile(
    path: str | Path,
    config: Config | None = None,
    out_dir: str | Path | None = None,
    progress: Callable[[Progress], None] | None = None,
) -> Result:
    """Analyse a CSV or JSONL file. Writes the enriched CSV and a JSON report into ``out_dir``.

    With ``out_dir`` None nothing is written and only the report is returned.
    """
    config = config or Config()
    started = time.perf_counter()
    source = open_source(path, config.text_column)
    if config.date_column is not None and config.date_column not in source.columns:
        raise ValueError(f"no column named {config.date_column!r}")
    # The baseline is always loaded: its TF-IDF features also drive the
    # keywords and the themes, whichever model does the scoring.
    baseline = BaselineAnalyzer.load()
    encoder, notice = load_encoder(config.backend)
    thresholds = baseline.emotion_thresholds if encoder is None else encoder.emotion_thresholds
    vocabulary = baseline.featurizer.vocabulary
    allowed = content_terms(vocabulary)
    quality = QualityChecker()
    keyword_totals = KeywordTotals(vocabulary, allowed)
    rng = np.random.default_rng(config.seed)

    def report_progress(stage: str, fraction: float, rows: int) -> None:
        if progress is not None:
            progress(Progress(stage, min(1.0, fraction), rows))

    # --- first pass: everything that can be decided one row at a time ----------
    flags_parts: list[np.ndarray] = []
    sentiment_parts: list[np.ndarray] = []
    emotion_parts: list[np.ndarray] = []
    intensity_parts: list[np.ndarray] = []
    content_parts: list[Sparse] = []
    keywords: list[str] = []
    dates: list[date | None] = []
    # A fixed size random sample of rows, kept with their text, to fit and
    # name the themes on. The standard trick for sampling a stream of unknown
    # length: row n replaces a random kept row with probability size / n.
    sample_rows: list[int] = []
    sample_texts: list[str] = []
    rows_seen = 0
    for batch in iter_batches(source, config.batch_size, config.max_rows):
        texts = [text[: config.max_chars] for text in batch.texts]
        flags = quality.check(texts)
        features = baseline.featurizer.transform(texts)
        predictions = baseline.predict_rows(features)
        if encoder is not None:
            predictions = encoder.blend(texts, predictions)
        keyword_totals.add(features)
        keywords.extend("; ".join(terms) for terms in row_keywords(features, vocabulary, allowed))
        flags_parts.append(flags)
        sentiment_parts.append(predictions.sentiment)
        present = predictions.emotion >= thresholds
        # "neutral" next to a real emotion says nothing, so it only stays
        # when it is the one thing the model found.
        present[:, NEUTRAL] &= ~present[:, :NEUTRAL].any(axis=1)
        emotion_parts.append(present)
        intensity_parts.append(intensity(texts, predictions.emotion))
        # For themes each row keeps only its content words. Stopwords would
        # group rows by how they are written, not by what they are about.
        content_parts.append(keep_columns(features, allowed))
        if config.date_column is not None:
            dates.extend(parse_date(row.get(config.date_column, "")) for row in batch.rows)
        for offset, text in enumerate(texts):
            row = rows_seen + offset
            if len(sample_rows) < THEME_SAMPLE:
                sample_rows.append(row)
                sample_texts.append(text[:EXAMPLE_CHARS])
            elif (slot := int(rng.integers(row + 1))) < THEME_SAMPLE:
                sample_rows[slot] = row
                sample_texts[slot] = text[:EXAMPLE_CHARS]
        rows_seen += len(texts)
        report_progress("analysing", 0.8 * batch.bytes_read / max(1, source.size_bytes), rows_seen)
    if rows_seen == 0:
        raise ValueError(f"{source.path} has no rows")

    flags = np.concatenate(flags_parts)
    sentiment = np.concatenate(sentiment_parts)
    emotions = np.concatenate(emotion_parts)
    intensities = np.concatenate(intensity_parts)
    content = stack(content_parts)
    labels = sentiment.argmax(axis=1)
    confidence = sentiment.max(axis=1)
    # Rows the models cannot say anything sensible about are left out of every
    # count below, and get empty cells in the output.
    usable = (flags & (EMPTY | NOT_LATIN_SCRIPT)) == 0
    needs_review = usable & (confidence < config.review_below)

    # --- between the passes: themes ---------------------------------------------
    report_progress("finding themes", 0.82, rows_seen)
    sample_index = np.array(sample_rows)
    has_content = np.diff(content.starts) > 0
    sample_usable = usable[sample_index] & has_content[sample_index]
    themes: list[dict[str, object]] = []
    theme_of_row = np.full(rows_seen, NO_THEME, dtype=np.int16)
    fit_rows = sample_index[sample_usable]
    if len(fit_rows) >= 4:
        k = min(choose_k(len(fit_rows)), len(fit_rows))
        fit_content = take_rows(content, fit_rows)
        centres = kmeans_sparse(fit_content, k, seed=config.seed)
        theme_of_row, closeness = assign_sparse(content, centres)
        theme_of_row[~usable] = NO_THEME
        fit_texts = [text for text, keep in zip(sample_texts, sample_usable, strict=True) if keep]
        fit_labels = theme_of_row[fit_rows]
        names = theme_terms(fit_content, fit_labels, k, vocabulary, allowed)
        assigned = int((theme_of_row >= 0).sum())
        for index in range(k):
            members = theme_of_row == index
            size = int(members.sum())
            # The rows nearest the centre are the most typical; repeats of
            # the same text are shown once.
            typical = np.flatnonzero(fit_labels == index)
            typical = typical[np.argsort(-closeness[fit_rows[typical]], kind="stable")]
            examples = list(dict.fromkeys(fit_texts[i] for i in typical))[:3]
            themes.append(
                {
                    "id": index,
                    "rows": size,
                    "share": round(size / max(1, assigned), 4),
                    "terms": names[index],
                    "sentiment": _shares(
                        np.bincount(labels[members], minlength=len(SENTIMENTS)), SENTIMENTS
                    ),
                    "examples": examples,
                }
            )
        themes.sort(key=lambda theme: -int(theme["rows"]))  # type: ignore[call-overload]

    # --- the report ----------------------------------------------------------------
    report: dict[str, object] = {
        "report_version": REPORT_VERSION,
        "tool_version": __version__,
        "model": "baseline" if encoder is None else f"encoder ({encoder.manifest['name']})",
        "notice": notice,
        "source": {
            "file": source.path.name,
            "format": source.format,
            "columns": source.columns,
            "text_column": source.text_column,
            "date_column": config.date_column,
            "rows": rows_seen,
            "rows_analysed": int(usable.sum()),
            "lines_skipped": source.skipped,
        },
        "quality": summarise(flags),
        "sentiment": _shares(np.bincount(labels[usable], minlength=len(SENTIMENTS)), SENTIMENTS),
        "needs_review": {
            "rows": int(needs_review.sum()),
            "share": round(int(needs_review.sum()) / max(1, int(usable.sum())), 4),
            "confidence_below": config.review_below,
        },
        "positivity_mean": round(float(positivity(sentiment[usable]).mean()), 1)
        if usable.any()
        else None,
        "intensity_mean": round(float(intensities[usable].mean()), 1) if usable.any() else None,
        "emotion": _shares(emotions[usable].sum(axis=0), EMOTIONS),
        "themes": themes,
        "keywords": [{"term": term, "rows": rows} for term, rows in keyword_totals.top(20)],
        "trends": _trends(dates, labels, usable) if config.date_column is not None else None,
    }

    # --- second pass: write every row back out with its new columns -------------
    csv_path = report_path = html_path = None
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        report_progress("writing", 0.9, rows_seen)
        emotion_names = [
            "; ".join(EMOTIONS[i] for i in np.flatnonzero(row)) if keep else ""
            for row, keep in zip(emotions, usable, strict=True)
        ]
        scores = positivity(sentiment)
        new_columns: dict[str, list[object]] = {
            f"{COLUMN_PREFIX}sentiment": [
                SENTIMENTS[i] if keep else "" for i, keep in zip(labels, usable, strict=True)
            ],
            f"{COLUMN_PREFIX}sentiment_confidence": [
                f"{value:.2f}" if keep else ""
                for value, keep in zip(confidence, usable, strict=True)
            ],
            f"{COLUMN_PREFIX}needs_review": ["yes" if marked else "" for marked in needs_review],
            f"{COLUMN_PREFIX}positivity": [
                int(value) if keep else "" for value, keep in zip(scores, usable, strict=True)
            ],
            f"{COLUMN_PREFIX}intensity": [
                int(value) if keep else "" for value, keep in zip(intensities, usable, strict=True)
            ],
            f"{COLUMN_PREFIX}emotions": list(emotion_names),
            f"{COLUMN_PREFIX}theme": ["" if theme < 0 else int(theme) for theme in theme_of_row],
            f"{COLUMN_PREFIX}keywords": list(keywords),
            f"{COLUMN_PREFIX}flags": ["; ".join(flag_names(int(value))) for value in flags],
        }
        csv_path = out_dir / f"{source.path.stem}.sentext.csv"
        write_csv(source, new_columns, csv_path, config.sanitize, config.max_rows)
        report_path = out_dir / f"{source.path.stem}.sentext.json"
        html_path = out_dir / f"{source.path.stem}.sentext.html"

    report["seconds"] = round(time.perf_counter() - started, 2)
    report["rows_per_second"] = round(rows_seen / max(1e-9, time.perf_counter() - started))
    if report_path is not None:
        report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    if html_path is not None:
        html_path.write_text(render_html(report), encoding="utf-8")
    report_progress("done", 1.0, rows_seen)
    return Result(report, csv_path, report_path, html_path)


def _trends(dates: list[date | None], labels: np.ndarray, usable: np.ndarray) -> dict[str, object]:
    """Rows per month and the sentiment mix in each."""
    months: dict[str, np.ndarray] = {}
    undated = 0
    for when, label, keep in zip(dates, labels, usable, strict=True):
        if not keep:
            continue
        if when is None:
            undated += 1
            continue
        key = f"{when.year:04d}-{when.month:02d}"
        months.setdefault(key, np.zeros(len(SENTIMENTS), dtype=np.int64))[label] += 1
    return {
        "rows_without_a_date": undated,
        "months": [
            {"month": key, "rows": int(counts.sum()), "sentiment": _shares(counts, SENTIMENTS)}
            for key, counts in sorted(months.items())
        ],
    }
