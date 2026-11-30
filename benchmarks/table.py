"""Turn benchmarks/results.json into the table in the README.

    python -m benchmarks.table            print the table
    python -m benchmarks.table --write    put it into README.md
    python -m benchmarks.table --check    fail if README.md is out of date

Every number in the README table comes from results.json through this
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
START, END = "<!-- benchmarks:start -->", "<!-- benchmarks:end -->"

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


def in_readme(readme: str) -> str | None:
    """The table as it stands in the README, or None if the markers are missing."""
    if START not in readme or END not in readme:
        return None
    return readme.split(START, 1)[1].split(END, 1)[0].strip()


def with_table(readme: str, table: str) -> str:
    before, rest = readme.split(START, 1)
    return f"{before}{START}\n{table}\n{END}{rest.split(END, 1)[1]}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="update README.md")
    parser.add_argument("--check", action="store_true", help="fail if README.md is out of date")
    args = parser.parse_args(argv)
    table = render(json.loads(RESULTS_PATH.read_text(encoding="utf-8")))
    readme = README_PATH.read_text(encoding="utf-8")
    if (args.write or args.check) and in_readme(readme) is None:
        print(f"README.md has no {START} and {END} markers", file=sys.stderr)
        return 1
    if args.write:
        README_PATH.write_text(with_table(readme, table), encoding="utf-8")
        print("README.md updated")
    elif args.check:
        if in_readme(readme) != table:
            print(
                "The table in README.md does not match benchmarks/results.json. "
                "Run: python -m benchmarks.table --write",
                file=sys.stderr,
            )
            return 1
    else:
        print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
