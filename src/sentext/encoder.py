"""Running the trained encoder inside the tool.

The encoder is one ONNX file, run with onnxruntime, so the tool never needs
PyTorch. It is optional: without the file, or without onnxruntime installed,
the tool carries on with the baseline models and says so.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from sentext.baseline import MODELS_DIR, BaselineAnalyzer, temper
from sentext.bpe import PAD_ID, Tokenizer
from sentext.schema import Predictions

MANIFEST = "encoder.json"


class EncoderUnavailable(Exception):
    """The encoder cannot be used here. The message says why, in plain words."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _softmax(scores: np.ndarray) -> np.ndarray:
    exp = np.exp(scores - scores.max(axis=1, keepdims=True))
    probabilities: np.ndarray = exp / exp.sum(axis=1, keepdims=True)
    return probabilities


def _sigmoid(scores: np.ndarray) -> np.ndarray:
    probabilities: np.ndarray = 1.0 / (1.0 + np.exp(-scores))
    return probabilities


class EncoderAnalyzer:
    name = "encoder"

    def __init__(self, folder: Path = MODELS_DIR, batch_size: int = 64) -> None:
        manifest_path = folder / MANIFEST
        if not manifest_path.exists():
            raise EncoderUnavailable("no trained encoder is installed")
        try:
            import onnxruntime
        except ImportError:
            raise EncoderUnavailable(
                'onnxruntime is not installed (pip install "sentext[encoder]")'
            ) from None
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        model_path = folder / self.manifest["file"]
        tokenizer_path = folder / "tokenizer.json"
        # The manifest records what the files looked like when the model was
        # exported. A model run with the wrong tokenizer gives confident
        # nonsense, so a mismatch stops here.
        if _sha256(model_path) != self.manifest["sha256"]:
            raise EncoderUnavailable("the encoder file does not match its manifest")
        if _sha256(tokenizer_path) != self.manifest["tokenizer_sha256"]:
            raise EncoderUnavailable("the tokenizer is not the one this encoder was trained with")
        self.tokenizer = Tokenizer.load(tokenizer_path)
        self.max_length = int(self.manifest["max_length"])
        self.batch_size = batch_size
        self.session = onnxruntime.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"]
        )
        hybrid = self.manifest["hybrid"]
        # How much of each final probability comes from the encoder; the
        # rest comes from the baseline. Fitted on validation at training time.
        self.sentiment_share = float(hybrid["sentiment_encoder_share"])
        self.emotion_share = float(hybrid["emotion_encoder_share"])
        self.emotion_thresholds = np.asarray(hybrid["emotion_thresholds"], dtype=np.float32)
        # Fitted on the blend after training, like the baseline's own.
        self.sentiment_temperature = float(hybrid.get("sentiment_temperature", 1.0))
        self.alone_thresholds = np.asarray(self.manifest["emotion_thresholds"], dtype=np.float32)

    def raw(self, texts: Sequence[str]) -> Predictions:
        """What the encoder says by itself, with no baseline mixed in."""
        encoded = [self.tokenizer.encode(text, max_length=self.max_length) for text in texts]
        # Texts of similar length go through together. Padding a ten token
        # text out to the length of a hundred token one wastes most of the work.
        order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
        sentiment = np.zeros((len(texts), 3), dtype=np.float32)
        emotion = np.zeros((len(texts), 7), dtype=np.float32)
        vectors: np.ndarray | None = None
        for start in range(0, len(order), self.batch_size):
            rows = order[start : start + self.batch_size]
            width = max(len(encoded[i]) for i in rows)
            ids = np.full((len(rows), width), PAD_ID, dtype=np.int64)
            for position, i in enumerate(rows):
                ids[position, : len(encoded[i])] = encoded[i]
            outputs = self.session.run(None, {"ids": ids, "mask": (ids != PAD_ID).astype(np.int64)})
            sentiment_logits, emotion_logits, vector = outputs
            if vectors is None:
                vectors = np.zeros((len(texts), vector.shape[1]), dtype=np.float32)
            sentiment[rows] = _softmax(sentiment_logits)
            emotion[rows] = _sigmoid(emotion_logits)
            vectors[rows] = vector
        if vectors is None:
            vectors = np.zeros((0, 0), dtype=np.float32)
        return Predictions(sentiment, emotion, vectors)

    def blend(self, texts: Sequence[str], baseline: Predictions) -> Predictions:
        """The shipped answer: the encoder's probabilities mixed with the baseline's."""
        ours = self.raw(texts)
        sentiment = (
            self.sentiment_share * ours.sentiment + (1 - self.sentiment_share) * baseline.sentiment
        )
        if self.sentiment_temperature != 1.0:
            sentiment = temper(sentiment, self.sentiment_temperature).astype(np.float32)
        return Predictions(
            sentiment=sentiment,
            emotion=self.emotion_share * ours.emotion + (1 - self.emotion_share) * baseline.emotion,
            embedding=ours.embedding,
        )


def load_encoder(
    backend: str, folder: Path = MODELS_DIR
) -> tuple[EncoderAnalyzer | None, str | None]:
    """The encoder if it should and can be used, and a notice to show if it cannot.

    backend is "auto" (use it when it is there, stay quiet when it is not),
    "encoder" (use it, and say why not if that fails) or "baseline".
    """
    if backend == "baseline":
        return None, None
    if backend not in ("auto", "encoder"):
        raise ValueError(f"unknown backend: {backend!r}")
    try:
        return EncoderAnalyzer(folder), None
    except EncoderUnavailable as reason:
        if backend == "auto" and not (folder / MANIFEST).exists():
            return None, None
        return None, f"using the baseline models: {reason}"


class ShippedModels:
    """The models as the tool uses them, for a handful of texts at a time.

    The baseline alone, or the baseline blended with the encoder when one is
    in use. The pipeline does the same steps itself, batch by batch, because
    it also needs the TF-IDF rows for keywords and themes.
    """

    def __init__(self, backend: str = "auto", encoder_folder: Path = MODELS_DIR) -> None:
        self.baseline = BaselineAnalyzer.load()
        self.encoder, self.notice = load_encoder(backend, encoder_folder)
        if self.encoder is None:
            self.name = "baseline"
            self.emotion_thresholds = self.baseline.emotion_thresholds
        else:
            self.name = f"encoder ({self.encoder.manifest['name']})"
            self.emotion_thresholds = self.encoder.emotion_thresholds

    def predict(self, texts: Sequence[str]) -> Predictions:
        predictions = self.baseline.predict(texts)
        if self.encoder is not None:
            predictions = self.encoder.blend(texts, predictions)
        return predictions
