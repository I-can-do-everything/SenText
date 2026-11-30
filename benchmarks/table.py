"""Turn benchmarks/results.json into the tables in the README.

    python -m benchmarks.table            print the table
    python -m benchmarks.table --write    put it into README.md
    python -m benchmarks.table --check    fail if README.md is out of date

Every number in the README tables comes from results.json through this
file, so the two cannot drift apart: a test runs the check.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).parent.parent
RESULTS_PATH = ROOT / "benchmarks" / "results.json"
README_PATH = ROOT / "README.md"

# Column heading, then where the number sits inside one set of scores.
COLUMNS: list[tuple[str, tuple[str, str]]] = [
    ("Emotion, macro F1", ("go_emotions_emotion_test", "macro_f1")),
    ("Sentiment, macro F1", ("go_emotions_sentiment_test", "macro_f1")),
    ("Amazon polarity, accuracy", ("amazon_polarity_test_sample", "accuracy_two_way")),
    ("SST-2, accuracy", ("sst2_validation_cross_domain", "accuracy_two_way")),
]
SIMILARITY = "STS-B, Spearman"
PRETRAINING = {
    "none": "no pretraining",
    "mlm": "masked language model",
    "rtd": "replaced token detection",
}


def markers(name: str) -> tuple[str, str]:
    return f"<!-- {name}:start -->", f"<!-- {name}:end -->"


def cell(values: Sequence[float | None]) -> str:
    """One run as a number; several seeds as their mean and their range."""
    found = [value for value in values if value is not None]
    if not found:
        return ""
    mean = sum(found) / len(found)
    if len(found) == 1:
        return f"{mean:.3f}"
    return f"{mean:.3f} ({min(found):.3f} to {max(found):.3f})"


def _score(scores: Mapping[str, Any], where: tuple[str, str]) -> float | None:
    value = scores.get(where[0], {}).get(where[1])
    return float(value) if value is not None else None


def _row(
    label: str, score_sets: Sequence[Mapping[str, Any]], similarity: Sequence[float | None]
) -> str:
    cells = [cell([_score(scores, where) for scores in score_sets]) for _, where in COLUMNS]
    return "| " + " | ".join([label, *cells, cell(similarity)]) + " |"


def render(results: Mapping[str, Mapping[str, Any]]) -> str:
    headings = ["Model", *(heading for heading, _ in COLUMNS), SIMILARITY]
    lines = [
        "| " + " | ".join(headings) + " |",
        "|" + "|".join(["---"] * len(headings)) + "|",
    ]
    if "baseline" in results:
        scores = results["baseline"]["scores"]
        lines.append(_row("Baseline: TF-IDF and logistic regression", [scores], []))

    # Runs that differ only in their seed share a row.
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for key, record in results.items():
        if key.startswith("encoder_"):
            name = re.sub(r"_seed\d+$", "", key.removeprefix("encoder_"))
            groups.setdefault(name, []).append(record)
    for runs in groups.values():
        kind = runs[0].get("source", {}).get("pretraining", "")
        label = "Encoder, " + PRETRAINING.get(kind, kind or "unknown pretraining")
        if len(runs) > 1:
            label += f", {len(runs)} seeds"
        similarity = [run.get("stsb_test_spearman") for run in runs]
        lines.append(_row(label + ", alone", [run["encoder_alone"] for run in runs], similarity))
        # The hybrid changes the probabilities, not the vector, so it has
        # no similarity score of its own.
        blended = [run["hybrid"] for run in runs]
        lines.append(_row(label + ", blended with the baseline", blended, []))
    return "\n".join(lines)


BEHAVIOUR = {
    "opposite_words": "One word swapped for its opposite: does the sentiment flip?",
    "negation": 'With "not" added: does the sentiment move off where it was?',
    "unimportant": "A name, number or product changed: does the sentiment stay put?",
    "plain_facts": "A statement with no opinion in it: is it called neutral?",
    "emotion_words": "A plainly named emotion: is it found?",
}


def render_behaviour(results: Mapping[str, Mapping[str, Any]]) -> str:
    """The hand written behaviour checks: one row per question, one column per model."""
    models = [key for key, record in results.items() if "behaviour" in record]
    headings = [
        "Question",
        *(
            "Baseline" if key == "baseline" else f"Encoder blend ({key.removeprefix('encoder_')})"
            for key in models
        ),
    ]
    lines = [
        "| " + " | ".join(headings) + " |",
        "|" + "|".join(["---"] * len(headings)) + "|",
    ]
    for group, question in BEHAVIOUR.items():
        cells = []
        for key in models:
            counts = results[key]["behaviour"].get(group)
            cells.append(f"{counts['passed']} of {counts['cases']}" if counts else "")
        lines.append("| " + " | ".join([question, *cells]) + " |")
    return "\n".join(lines)


CALIBRATION_SETS = {
    "go_emotions_sentiment_test": "GoEmotions test",
    "amazon_polarity_test_sample": "Amazon polarity test",
}


def render_calibration(results: Mapping[str, Mapping[str, Any]]) -> str:
    """Confidence against accuracy for the baseline, before and after the temperature."""
    headings = [
        "Test set",
        "Calibration error, as trained",
        "Calibrated",
        "Rows marked for review",
        "Accuracy on those",
        "Accuracy on the rest",
    ]
    lines = [
        "| " + " | ".join(headings) + " |",
        "|" + "|".join(["---"] * len(headings)) + "|",
    ]
    calibration = results.get("baseline", {}).get("calibration", {})
    for key, label in CALIBRATION_SETS.items():
        if key in calibration:
            entry, review = calibration[key], calibration[key]["review"]
            cells = [
                label,
                f"{entry['calibration_error_before']:.3f}",
                f"{entry['calibration_error_after']:.3f}",
                f"{review['flagged_share']:.1%}",
                f"{review['accuracy_when_flagged']:.1%}",
                f"{review['accuracy_when_not_flagged']:.1%}",
            ]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_tone(results: Mapping[str, Mapping[str, Any]]) -> str:
    """The two tone scores against EmoBank, with the bar each was set beforehand."""
    tone = results.get("baseline", {}).get("tone", {})
    emobank, pairs = tone.get("emobank", {}), tone.get("intensity_pairs")
    lines = [
        "| Score | Checked against | Correlation | Bar | Hand written pairs | Status |",
        "|---|---|---|---|---|---|",
    ]
    for label, against, key, bar, pair_counts in [
        ("Positivity", "EmoBank valence", "positivity_against_valence", 0.50, None),
        ("Intensity", "EmoBank arousal", "intensity_against_arousal", 0.35, pairs),
    ]:
        if key in emobank:
            met = emobank[key] >= bar
            ordered = f"{pair_counts['passed']} of {pair_counts['cases']}" if pair_counts else ""
            status = "meets its bar" if met else "experimental"
            cells = [label, against, f"{emobank[key]:.2f}", f"{bar:.2f}", ordered, status]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


TABLES = {
    "benchmarks": render,
    "behaviour": render_behaviour,
    "calibration": render_calibration,
    "tone": render_tone,
}


def in_readme(readme: str, name: str = "benchmarks") -> str | None:
    """A table as it stands in the README, or None if its markers are missing."""
    start, end = markers(name)
    if start not in readme or end not in readme:
        return None
    return readme.split(start, 1)[1].split(end, 1)[0].strip()


def with_table(readme: str, table: str, name: str = "benchmarks") -> str:
    start, end = markers(name)
    before, rest = readme.split(start, 1)
    return f"{before}{start}\n{table}\n{end}{rest.split(end, 1)[1]}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="update README.md")
    parser.add_argument("--check", action="store_true", help="fail if README.md is out of date")
    args = parser.parse_args(argv)
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    readme = README_PATH.read_text(encoding="utf-8")
    stale = []
    for name, build in TABLES.items():
        table = build(results)
        if not (args.write or args.check):
            print(table + "\n")
        elif in_readme(readme, name) is None:
            print(f"README.md has no {' and '.join(markers(name))} markers", file=sys.stderr)
            return 1
        elif in_readme(readme, name) != table:
            stale.append(name)
            readme = with_table(readme, table, name)
    if args.write:
        README_PATH.write_text(readme, encoding="utf-8")
        print("README.md updated" if stale else "README.md was already up to date")
    elif args.check and stale:
        print(
            "README.md does not match benchmarks/results.json. "
            "Run: python -m benchmarks.table --write",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
