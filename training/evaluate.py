"""One set of test numbers for every model, so their rows can sit in the same table.

A model is anything that can turn a list of texts into sentiment
probabilities (n, 3) and emotion probabilities (n, 7). The baseline, the
encoder and the mix of the two are all scored by this one function, on the
same texts, with the same arithmetic.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from sentext.schema import EMOTIONS, SENTIMENTS
from training.data import SST2, amazon_sample, go_emotions_emotions, go_emotions_sentiment, load

Predict = Callable[[list[str]], tuple[np.ndarray, np.ndarray]]


def best_thresholds(probabilities: np.ndarray, flags: np.ndarray) -> np.ndarray:
    """For each emotion, the cut off that gives the best F1 on the validation set.

    0.5 is the wrong cut off for rare classes. A model that sees fear in 2%
    of comments rarely gives it more than 50%, so at 0.5 it almost never
    says fear at all.
    """
    grid = np.arange(0.05, 0.96, 0.025)
    chosen = np.full(flags.shape[1], 0.5, dtype=np.float32)
    for column in range(flags.shape[1]):
        scores = [f1_score(flags[:, column], probabilities[:, column] >= t) for t in grid]
        chosen[column] = grid[int(np.argmax(scores))]
    return chosen


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Rank correlation: do two lists of numbers put the same items in the same order?"""

    def ranks(values: np.ndarray) -> np.ndarray:
        order = np.argsort(values, kind="stable")
        result = np.empty(len(values), dtype=np.float64)
        result[order] = np.arange(len(values))
        # Equal values share the average of the ranks they span.
        for value in np.unique(values[np.diff(np.sort(values), prepend=np.nan) == 0]):
            tied = values == value
            result[tied] = result[tied].mean()
        return result

    return float(np.corrcoef(ranks(np.asarray(a)), ranks(np.asarray(b)))[0, 1])


def validation_scores(predict: Predict) -> tuple[float, float, np.ndarray]:
    """Sentiment macro F1, emotion macro F1 and the emotion thresholds, all from validation."""
    texts, labels = go_emotions_sentiment("validation")
    sentiment = f1_score(labels, predict(texts)[0].argmax(axis=1), average="macro")
    texts, flags = go_emotions_emotions("validation")
    probabilities = predict(texts)[1]
    thresholds = best_thresholds(probabilities, flags)
    emotion = f1_score(flags, probabilities >= thresholds, average="macro")
    return float(sentiment), float(emotion), thresholds


def test_scores(predict: Predict, emotion_thresholds: np.ndarray) -> dict[str, object]:
    """Score a model on the test splits. The thresholds must have been chosen on validation."""
    results: dict[str, object] = {}
    texts, labels = go_emotions_sentiment("test")
    predicted = predict(texts)[0].argmax(axis=1)
    results["go_emotions_sentiment_test"] = {
        "examples": len(texts),
        "accuracy": round(accuracy_score(labels, predicted), 4),
        "macro_f1": round(f1_score(labels, predicted, average="macro"), 4),
        "f1_per_class": dict(
            zip(
                SENTIMENTS,
                np.round(f1_score(labels, predicted, average=None), 4).tolist(),
                strict=True,
            )
        ),
    }

    texts, flags = go_emotions_emotions("test")
    present = predict(texts)[1] >= emotion_thresholds
    results["go_emotions_emotion_test"] = {
        "examples": len(texts),
        "macro_f1": round(f1_score(flags, present, average="macro"), 4),
        "f1_per_class": dict(
            zip(EMOTIONS, np.round(f1_score(flags, present, average=None), 4).tolist(), strict=True)
        ),
    }

    # Reviews are only ever positive or negative, so two numbers: how often
    # the three way answer is right, and how often it is right when neutral
    # is not allowed as an answer.
    texts, labels = amazon_sample("test", 20_000)
    probabilities = predict(texts)[0]
    truth = 2 * np.array(labels)
    two_way = np.where(probabilities[:, 2] > probabilities[:, 0], 2, 0)
    results["amazon_polarity_test_sample"] = {
        "examples": len(texts),
        "accuracy_three_way": round(accuracy_score(truth, probabilities.argmax(axis=1)), 4),
        "accuracy_two_way": round(accuracy_score(truth, two_way), 4),
        "said_neutral": round(float((probabilities.argmax(axis=1) == 1).mean()), 4),
    }

    # Movie review sentences: a domain nothing here was trained on.
    rows = load(SST2, "validation")
    probabilities = predict(list(rows["sentence"]))[0]
    two_way = np.where(probabilities[:, 2] > probabilities[:, 0], 1, 0)
    results["sst2_validation_cross_domain"] = {
        "examples": len(rows),
        "accuracy_two_way": round(accuracy_score(rows["label"], two_way), 4),
        "said_neutral": round(float((probabilities.argmax(axis=1) == 1).mean()), 4),
    }
    return results
