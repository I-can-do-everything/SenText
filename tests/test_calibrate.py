import json

import numpy as np
import pytest

pytest.importorskip("sklearn")

from sentext.baseline import BaselineAnalyzer, temper
from training.calibrate import (
    RESULTS_PATH,
    calibration_error,
    fit_temperature,
    log_loss,
    review_summary,
)


def overconfident(rows: int = 6000, sharpen: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Labels drawn from honest probabilities, which are then made too sure of themselves."""
    rng = np.random.default_rng(0)
    scores = rng.normal(size=(rows, 3)) * 1.5
    honest = np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)
    labels = np.array([rng.choice(3, p=row) for row in honest])
    return temper(honest, 1 / sharpen), labels


def test_calibration_error_is_the_gap_between_confidence_and_accuracy() -> None:
    # Always 90% sure, right half the time: off by 0.4.
    probabilities = np.tile([0.9, 0.05, 0.05], (10, 1))
    labels = np.array([0] * 5 + [1] * 5)
    assert calibration_error(probabilities, labels) == pytest.approx(0.4)
    # 75% sure and right three times in four: nothing to correct.
    probabilities = np.tile([0.75, 0.25, 0.0], (8, 1))
    labels = np.array([0] * 6 + [1] * 2)
    assert calibration_error(probabilities, labels) == pytest.approx(0.0)


def test_temper_keeps_the_winner_and_one_is_no_change() -> None:
    probabilities, _ = overconfident(200)
    assert np.allclose(temper(probabilities, 1.0), probabilities, atol=1e-6)
    cooled = temper(probabilities, 2.0)
    assert (cooled.argmax(axis=1) == probabilities.argmax(axis=1)).all()
    assert (cooled.max(axis=1) <= probabilities.max(axis=1) + 1e-9).all()
    assert np.allclose(cooled.sum(axis=1), 1.0)


def test_fit_temperature_undoes_overconfidence() -> None:
    probabilities, labels = overconfident(sharpen=3.0)
    temperature = fit_temperature(probabilities, labels)
    assert temperature == pytest.approx(3.0, rel=0.15)
    fixed = temper(probabilities, temperature)
    assert calibration_error(fixed, labels) < 0.03 < calibration_error(probabilities, labels)
    assert log_loss(fixed, labels) < log_loss(probabilities, labels)


def test_review_summary_splits_at_one_half() -> None:
    probabilities = np.array(
        [[0.4, 0.3, 0.3], [0.45, 0.45, 0.1], [0.9, 0.05, 0.05], [0.6, 0.2, 0.2]]
    )
    summary = review_summary(probabilities, np.array([0, 2, 0, 1]))
    assert summary == {
        "flagged_share": 0.5,
        "accuracy_when_flagged": 0.5,
        "accuracy_when_not_flagged": 0.5,
    }


def test_the_shipped_model_carries_the_temperature_that_was_measured() -> None:
    # If this fails after retraining the baseline: python -m training.calibrate
    stored = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))["baseline"]["calibration"]
    assert BaselineAnalyzer.load().sentiment_temperature == pytest.approx(
        stored["sentiment_temperature"]
    )
