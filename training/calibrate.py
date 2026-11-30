"""Make the confidence numbers mean what they say.

A model that reports 80% confidence should be right about four times in
five when it says that. Trained models usually are not: this measures how
far off they are, and fits one number, a temperature, that corrects it.

The temperature is fitted on the calibration split: the one training text
in twenty that no model was trained on and no setting was chosen on.

Usage:
    uv run python -m training.calibrate            measure, fit and store
    uv run python -m training.calibrate --dry-run  measure and fit only
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sentext.baseline import MODELS_DIR, BaselineAnalyzer, temper
from training.baselines import baseline_predict
from training.data import (
    SST2,
    amazon_sample,
    go_emotions_sentiment,
    in_calibration_split,
    load,
)
from training.evaluate import Predict

RESULTS_PATH = Path("benchmarks/results.json")
REVIEW_BELOW = 0.5


def calibration_error(probabilities: np.ndarray, labels: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error: the average gap between confidence and accuracy.

    Rows are grouped by how confident the model was (0 to 10%, 10 to 20% and
    so on). In each group the average confidence is compared with the share
    the model got right, and the gaps are averaged, weighted by group size.
    Zero means every confidence can be taken at face value.
    """
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == labels
    group = np.minimum((confidence * bins).astype(int), bins - 1)
    error = 0.0
    for index in range(bins):
        members = group == index
        if members.any():
            gap = abs(float(confidence[members].mean()) - float(correct[members].mean()))
            error += gap * float(members.mean())
    return error


def log_loss(probabilities: np.ndarray, labels: np.ndarray) -> float:
    picked = probabilities[np.arange(len(labels)), labels]
    return float(-np.log(np.clip(picked, 1e-12, None)).mean())


def fit_temperature(probabilities: np.ndarray, labels: np.ndarray) -> float:
    """The temperature that makes the true labels most likely.

    Above 1 it flattens the probabilities (the model was too sure of
    itself), below 1 it sharpens them. It never changes which label wins.
    """
    grid = np.exp(np.linspace(np.log(0.25), np.log(8.0), 141))
    losses = [log_loss(temper(probabilities, float(t)), labels) for t in grid]
    return round(float(grid[int(np.argmin(losses))]), 3)


def calibration_texts(amazon_reviews: int = 150_000) -> tuple[list[str], np.ndarray]:
    """The held out twentieth of the sentiment training texts, with labels 0, 1, 2."""
    reddit_texts, reddit_labels = go_emotions_sentiment("train")
    review_texts, review_labels = amazon_sample("train", amazon_reviews)
    texts = [*reddit_texts, *review_texts]
    labels = np.array([*reddit_labels, *(2 * np.array(review_labels))])
    keep = np.array([in_calibration_split(text) for text in texts])
    return [text for text, kept in zip(texts, keep, strict=True) if kept], labels[keep]


def review_summary(probabilities: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """How many rows fall under the review line, and how often each side is right."""
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == labels
    flagged = confidence < REVIEW_BELOW
    return {
        "flagged_share": round(float(flagged.mean()), 4),
        "accuracy_when_flagged": round(float(correct[flagged].mean()), 4) if flagged.any() else 0.0,
        "accuracy_when_not_flagged": round(float(correct[~flagged].mean()), 4),
    }


def fit_and_measure(predict: Predict) -> dict[str, object]:
    """Fit a sentiment temperature for a model on the calibration split and measure it.

    predict must return the probabilities as the model produces them, with
    no temperature applied yet.
    """
    texts, labels = calibration_texts()
    temperature = fit_temperature(predict(texts)[0], labels)
    print(f"{len(texts):,} calibration texts, temperature {temperature}")

    reddit_texts, reddit_labels = go_emotions_sentiment("test")
    review_texts, review_labels = amazon_sample("test", 20_000)
    sets = {
        "calibration_split": (texts, labels),
        "go_emotions_sentiment_test": (reddit_texts, np.array(reddit_labels)),
        "amazon_polarity_test_sample": (review_texts, 2 * np.array(review_labels)),
    }
    record: dict[str, object] = {
        "sentiment_temperature": temperature,
        "calibration_texts": len(texts),
        "review_below": REVIEW_BELOW,
    }
    for name, (set_texts, set_labels) in sets.items():
        before = predict(set_texts)[0]
        after = temper(before, temperature)
        record[name] = {
            "examples": len(set_texts),
            "calibration_error_before": round(calibration_error(before, set_labels), 4),
            "calibration_error_after": round(calibration_error(after, set_labels), 4),
            "log_loss_before": round(log_loss(before, set_labels), 4),
            "log_loss_after": round(log_loss(after, set_labels), 4),
            "review": review_summary(after, set_labels),
        }
    # Film review sentences have no neutral label, so only the flagged share
    # can be reported for them, not a calibration error.
    rows = load(SST2, "validation")
    after = temper(predict(list(rows["sentence"]))[0], temperature)
    record["sst2_validation_cross_domain"] = {
        "examples": len(rows),
        "flagged_share": round(float((after.max(axis=1) < REVIEW_BELOW).mean()), 4),
    }
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    analyzer = BaselineAnalyzer.load()
    # Everything below starts from the model as trained, whatever
    # temperature the file already holds.
    analyzer.sentiment_temperature = 1.0
    record = fit_and_measure(baseline_predict(analyzer))
    temperature = record["sentiment_temperature"]
    print(json.dumps(record, indent=2))
    if args.dry_run:
        return

    path = MODELS_DIR / "baseline.npz"
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    arrays["sentiment_temperature"] = np.float32(temperature)
    np.savez_compressed(path, **arrays)
    everything = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    everything["baseline"]["calibration"] = record
    RESULTS_PATH.write_text(json.dumps(everything, indent=2) + "\n", encoding="utf-8")
    print(f"stored the temperature in {path} and the measurements in {RESULTS_PATH}")


if __name__ == "__main__":
    main()
