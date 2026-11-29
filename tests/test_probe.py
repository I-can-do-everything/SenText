import numpy as np
import pytest

torch = pytest.importorskip("torch")

from training.bpe_train import count_words, train  # noqa: E402
from training.data import sentiment_of  # noqa: E402
from training.encoder import Encoder, EncoderConfig  # noqa: E402
from training.probe import embed, linear_probe_accuracy, majority_share  # noqa: E402

TEXTS = ["great battery", "awful", "the screen is lovely and the battery lasts all day long", ""]


def test_sentiment_of_needs_one_clear_sentiment() -> None:
    assert sentiment_of(["joy", "gratitude"]) == "positive"
    assert sentiment_of(["anger"]) == "negative"
    assert sentiment_of(["neutral"]) == "neutral"
    assert sentiment_of(["joy", "anger"]) is None
    assert sentiment_of(["curiosity"]) is None
    assert sentiment_of(["joy", "neutral"]) is None


def test_embed_keeps_the_order_and_ignores_batching() -> None:
    tokenizer = train(count_words(TEXTS * 3), 80)
    config = EncoderConfig(
        vocab_size=len(tokenizer), max_length=16, embedding_size=8, hidden_size=16,
        layers=1, heads=2, feed_forward_size=32, dropout=0.0,
    )  # fmt: skip
    encoder = Encoder(config).eval()
    cpu = torch.device("cpu")
    together = embed(encoder, tokenizer, TEXTS, cpu, batch_size=4)
    one_by_one = embed(encoder, tokenizer, TEXTS, cpu, batch_size=1)
    assert together.shape == (4, 16)
    assert np.allclose(together, one_by_one, atol=1e-5)
    assert np.isfinite(together).all()


def test_linear_probe_separates_separable_data() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 8)).astype(np.float32)
    y = (x[:, 0] + x[:, 1] > 0).astype(int).tolist()
    assert linear_probe_accuracy(x[:300], y[:300], x[300:], y[300:]) > 0.95


def test_linear_probe_is_at_chance_on_noise() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 8)).astype(np.float32)
    y = rng.integers(0, 2, size=600).tolist()
    assert linear_probe_accuracy(x[:400], y[:400], x[400:], y[400:]) < 0.62


def test_majority_share() -> None:
    assert majority_share([0, 0, 0, 1]) == 0.75
