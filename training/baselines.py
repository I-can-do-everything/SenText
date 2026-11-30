"""Train the baseline models: TF-IDF features and logistic regression.

Run this before any neural training. Its scores are the bar the encoder has
to clear, and its output is what the tool runs on until then.

Usage:
    uv run python -m training.baselines
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from sentext.baseline import MODELS_DIR, BaselineAnalyzer
from sentext.schema import EMOTIONS, SENTIMENTS
from sentext.tfidf import Sparse, fit_featurizer
from training.data import (
    SST2,
    amazon_sample,
    go_emotions_emotions,
    go_emotions_sentiment,
    in_calibration_split,
    load,
)

RESULTS_PATH = Path("benchmarks/results.json")
REGULARISATION = (1.0, 4.0, 16.0, 64.0)


def to_scipy(rows: Sparse) -> csr_matrix:
    return csr_matrix((rows.values, rows.columns, rows.starts), shape=(len(rows), rows.width))


def without_calibration(texts: list[str], labels: np.ndarray) -> tuple[list[str], np.ndarray]:
    keep = np.array([not in_calibration_split(text) for text in texts])
    return [text for text, kept in zip(texts, keep, strict=True) if kept], labels[keep]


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


def train(amazon_reviews: int, max_features: int, embedding_size: int) -> dict[str, object]:
    started = time.perf_counter()
    # --- data ---------------------------------------------------------------
    emotion_texts, emotion_flags = go_emotions_emotions("train")
    emotion_texts, emotion_flags = without_calibration(emotion_texts, emotion_flags)
    reddit_texts, reddit_labels = go_emotions_sentiment("train")
    review_texts, review_labels = amazon_sample("train", amazon_reviews)
    # Amazon labels are 0 negative and 1 positive; ours are negative, neutral, positive.
    sentiment_texts = [*reddit_texts, *review_texts]
    sentiment_labels = np.array([*reddit_labels, *(2 * np.array(review_labels))])
    sentiment_texts, sentiment_labels = without_calibration(sentiment_texts, sentiment_labels)
    print(f"{len(sentiment_texts):,} sentiment texts, {len(emotion_texts):,} emotion texts")

    # --- features -----------------------------------------------------------
    featurizer = fit_featurizer([*emotion_texts, *review_texts], max_features)
    sentiment_x = to_scipy(featurizer.transform(sentiment_texts))
    emotion_x = to_scipy(featurizer.transform(emotion_texts))
    validation_texts, validation_flags = go_emotions_emotions("validation")
    validation_emotion_x = to_scipy(featurizer.transform(validation_texts))
    validation_sentiment_texts, validation_sentiment = go_emotions_sentiment("validation")
    validation_sentiment_x = to_scipy(featurizer.transform(validation_sentiment_texts))
    print(f"{len(featurizer.vocabulary):,} features, {time.perf_counter() - started:.0f}s")

    # --- sentiment: one model, three classes ---------------------------------
    # "balanced" stops the 150,000 reviews from drowning out the neutral
    # class, which only the Reddit comments have.
    best: tuple[float, float, LogisticRegression] | None = None
    for strength in REGULARISATION:
        model = LogisticRegression(C=strength, class_weight="balanced", max_iter=400)
        model.fit(sentiment_x, sentiment_labels)
        score = f1_score(
            validation_sentiment, model.predict(validation_sentiment_x), average="macro"
        )
        print(f"sentiment C={strength}: validation macro F1 {score:.4f}")
        if best is None or score > best[0]:
            best = (score, strength, model)
    assert best is not None
    _, sentiment_strength, sentiment_model = best

    # --- emotion: seven yes or no models --------------------------------------
    best_emotion: tuple[float, float, np.ndarray, np.ndarray, np.ndarray] | None = None
    for strength in REGULARISATION:
        weights = np.zeros((len(featurizer.vocabulary), len(EMOTIONS)), dtype=np.float32)
        bias = np.zeros(len(EMOTIONS), dtype=np.float32)
        probabilities = np.zeros(validation_flags.shape, dtype=np.float32)
        for column in range(len(EMOTIONS)):
            model = LogisticRegression(C=strength, max_iter=400)
            model.fit(emotion_x, emotion_flags[:, column])
            weights[:, column], bias[column] = model.coef_[0], model.intercept_[0]
            probabilities[:, column] = model.predict_proba(validation_emotion_x)[:, 1]
        thresholds = best_thresholds(probabilities, validation_flags)
        score = f1_score(validation_flags, probabilities >= thresholds, average="macro")
        print(f"emotion C={strength}: validation macro F1 {score:.4f}")
        if best_emotion is None or score > best_emotion[0]:
            best_emotion = (score, strength, weights, bias, thresholds)
    assert best_emotion is not None
    _, emotion_strength, emotion_weights, emotion_bias, thresholds = best_emotion

    # --- a small vector per text ----------------------------------------------
    # 30,000 mostly empty numbers are a poor thing to cluster. This squeezes
    # them into a few dozen dense ones that keep as much of the variation
    # between texts as possible.
    sample = np.random.default_rng(0).choice(sentiment_x.shape[0], size=60_000, replace=False)
    svd = TruncatedSVD(n_components=embedding_size, random_state=0).fit(sentiment_x[sample])

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    featurizer.save(MODELS_DIR / "baseline_vocab.txt")
    np.savez_compressed(
        MODELS_DIR / "baseline.npz",
        idf=featurizer.idf,
        sentiment_weights=sentiment_model.coef_.T.astype(np.float16),
        sentiment_bias=sentiment_model.intercept_.astype(np.float32),
        emotion_weights=emotion_weights.astype(np.float16),
        emotion_bias=emotion_bias,
        emotion_thresholds=thresholds,
        embedding_weights=svd.components_.T.astype(np.float16),
    )
    return {
        "features": len(featurizer.vocabulary),
        "sentiment_training_texts": len(sentiment_texts),
        "emotion_training_texts": len(emotion_texts),
        "sentiment_C": sentiment_strength,
        "emotion_C": emotion_strength,
        "emotion_thresholds": {
            e: round(float(t), 3) for e, t in zip(EMOTIONS, thresholds, strict=True)
        },
        "training_seconds": round(time.perf_counter() - started),
    }


def evaluate() -> dict[str, object]:
    """Score the saved model, loaded the way the tool loads it, on the test splits."""
    analyzer = BaselineAnalyzer.load()

    def predict(texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        sentiment, emotion = [], []
        for start in range(0, len(texts), 2000):
            batch = analyzer.predict(texts[start : start + 2000])
            sentiment.append(batch.sentiment)
            emotion.append(batch.emotion)
        return np.concatenate(sentiment), np.concatenate(emotion)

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
    present = predict(texts)[1] >= analyzer.emotion_thresholds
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--amazon-reviews", type=int, default=150_000)
    parser.add_argument("--max-features", type=int, default=30_000)
    parser.add_argument("--embedding-size", type=int, default=64)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()

    record: dict[str, object] = {}
    if RESULTS_PATH.exists():
        record = json.loads(RESULTS_PATH.read_text(encoding="utf-8")).get("baseline", {})
    if not args.evaluate_only:
        record = {"training": train(args.amazon_reviews, args.max_features, args.embedding_size)}
    record["scores"] = evaluate()
    print(json.dumps(record["scores"], indent=2))

    everything = {}
    if RESULTS_PATH.exists():
        everything = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    everything["baseline"] = record
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(everything, indent=2) + "\n", encoding="utf-8")
    size = (MODELS_DIR / "baseline.npz").stat().st_size / 1e6
    print(f"baseline.npz is {size:.1f} MB; wrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
