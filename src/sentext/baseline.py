"""The baseline models: TF-IDF features and linear scoring.

These are the simple models the whole tool runs on first. Anything more
elaborate has to beat them on held out data to replace them.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from sentext.schema import EMOTIONS, SENTIMENTS, Predictions
from sentext.tfidf import Featurizer, Sparse, project

MODELS_DIR = Path(__file__).parent / "assets" / "models"


def _softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probabilities: np.ndarray = exp / exp.sum(axis=1, keepdims=True)
    return probabilities


def _sigmoid(scores: np.ndarray) -> np.ndarray:
    probabilities: np.ndarray = 1.0 / (1.0 + np.exp(-scores))
    return probabilities


def temper(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    """Flatten (above 1) or sharpen (below 1) probabilities without changing the winner.

    The same as dividing the scores behind them by the temperature before
    the softmax.
    """
    return _softmax(np.log(np.clip(probabilities, 1e-12, None)) / temperature)


class BaselineAnalyzer:
    """Sentiment, emotion and a text vector from one TF-IDF pass.

    The weights are plain arrays in ``baseline.npz`` and the vocabulary is a
    text file. Nothing is unpickled, so loading the model cannot run code.
    """

    name = "baseline"

    def __init__(self, vocabulary: Sequence[str], arrays: dict[str, np.ndarray]) -> None:
        self.featurizer = Featurizer(vocabulary, arrays["idf"])
        # Stored as 16 bit floats to halve the file; computed in 32 bit.
        self.sentiment_weights = arrays["sentiment_weights"].astype(np.float32)
        self.sentiment_bias = arrays["sentiment_bias"].astype(np.float32)
        self.emotion_weights = arrays["emotion_weights"].astype(np.float32)
        self.emotion_bias = arrays["emotion_bias"].astype(np.float32)
        # A probability above its threshold counts as "this emotion is present".
        self.emotion_thresholds = arrays["emotion_thresholds"].astype(np.float32)
        self.embedding_weights = arrays["embedding_weights"].astype(np.float32)
        # Fitted after training so that a reported confidence of 70% is
        # right about 70% of the time. 1.0 leaves the model as trained.
        self.sentiment_temperature = float(arrays.get("sentiment_temperature", 1.0))
        if self.sentiment_weights.shape[1] != len(SENTIMENTS):
            raise ValueError("sentiment weights do not match the label list")
        if self.emotion_weights.shape[1] != len(EMOTIONS):
            raise ValueError("emotion weights do not match the label list")

    @classmethod
    def load(cls, folder: Path = MODELS_DIR) -> BaselineAnalyzer:
        vocabulary = Featurizer.load_vocabulary(folder / "baseline_vocab.txt")
        with np.load(folder / "baseline.npz", allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        return cls(vocabulary, arrays)

    def predict(self, texts: Sequence[str]) -> Predictions:
        return self.predict_rows(self.featurizer.transform(texts))

    def predict_rows(self, rows: Sparse) -> Predictions:
        """The same as predict, for a caller that has already built the TF-IDF rows."""
        embedding = project(rows, self.embedding_weights)
        lengths = np.linalg.norm(embedding, axis=1, keepdims=True)
        return Predictions(
            sentiment=_softmax(
                (project(rows, self.sentiment_weights) + self.sentiment_bias)
                / self.sentiment_temperature
            ),
            emotion=_sigmoid(project(rows, self.emotion_weights) + self.emotion_bias),
            # A text with no known words has an all zero vector; leave it at zero.
            embedding=embedding / np.maximum(lengths, 1e-9),
        )
