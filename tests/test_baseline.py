"""Checks on the baseline model that ships in the package."""

import numpy as np
import pytest

from sentext.baseline import MODELS_DIR, BaselineAnalyzer
from sentext.schema import EMOTIONS, SENTIMENTS

pytestmark = pytest.mark.skipif(
    not (MODELS_DIR / "baseline.npz").exists(), reason="baseline model not trained yet"
)

TEXTS = [
    "I love this, it works perfectly and the battery is wonderful.",
    "Terrible. It broke after one day and support was useless.",
    "It arrived on Tuesday.",
    "",
]


@pytest.fixture(scope="module")
def analyzer() -> BaselineAnalyzer:
    return BaselineAnalyzer.load()


def test_shapes_and_ranges(analyzer: BaselineAnalyzer) -> None:
    predictions = analyzer.predict(TEXTS)
    assert predictions.sentiment.shape == (4, len(SENTIMENTS))
    assert predictions.emotion.shape == (4, len(EMOTIONS))
    assert predictions.embedding.shape[0] == 4
    assert np.allclose(predictions.sentiment.sum(axis=1), 1.0, atol=1e-5)
    assert ((predictions.emotion >= 0) & (predictions.emotion <= 1)).all()
    for array in (predictions.sentiment, predictions.emotion, predictions.embedding):
        assert np.isfinite(array).all()


def test_obvious_sentiment(analyzer: BaselineAnalyzer) -> None:
    labels = [SENTIMENTS[i] for i in analyzer.predict(TEXTS[:2]).sentiment.argmax(axis=1)]
    assert labels == ["positive", "negative"]


def test_obvious_emotion(analyzer: BaselineAnalyzer) -> None:
    emotion = analyzer.predict(
        ["I am so happy, thank you so much!", "I hate this, it is so annoying."]
    )
    present = emotion.emotion >= analyzer.emotion_thresholds
    assert present[0, EMOTIONS.index("joy")]
    assert present[1, EMOTIONS.index("anger")]


def test_vectors_have_unit_length_and_empty_text_gives_zeros(analyzer: BaselineAnalyzer) -> None:
    embedding = analyzer.predict(TEXTS).embedding
    assert np.allclose(np.linalg.norm(embedding[:3], axis=1), 1.0, atol=1e-4)
    assert not embedding[3].any()


def test_similar_texts_are_closer_than_unrelated_ones(analyzer: BaselineAnalyzer) -> None:
    a, b, c = analyzer.predict(
        [
            "The battery drains too fast and will not hold a charge.",
            "Battery life is poor, it loses its charge within hours.",
            "The story was slow and the ending made no sense.",
        ]
    ).embedding
    assert a @ b > a @ c


def test_a_text_scores_the_same_alone_or_in_a_batch(analyzer: BaselineAnalyzer) -> None:
    together = analyzer.predict(TEXTS)
    alone = analyzer.predict(TEXTS[1:2])
    assert np.allclose(together.sentiment[1], alone.sentiment[0], atol=1e-6)
    assert np.allclose(together.embedding[1], alone.embedding[0], atol=1e-6)


def test_nothing_is_unpickled() -> None:
    with np.load(MODELS_DIR / "baseline.npz", allow_pickle=False) as archive:
        assert all(archive[name].dtype != object for name in archive.files)
