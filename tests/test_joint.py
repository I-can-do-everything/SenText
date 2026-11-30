import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")

from sentext.bpe import PAD_ID  # noqa: E402
from sentext.schema import EMOTIONS  # noqa: E402
from training.bpe_train import count_words, train  # noqa: E402
from training.encoder import Encoder, EncoderConfig  # noqa: E402
from training.evaluate import spearman  # noqa: E402
from training.joint import (  # noqa: E402
    JointConfig,
    JointData,
    JointModel,
    JointTrainer,
    best_mix,
    contrastive_loss,
    macro_f1,
    pad_batch,
    predict,
    tune_thresholds,
)

CPU = torch.device("cpu")
GOOD = ["great", "lovely", "wonderful", "perfect", "excellent"]
BAD = ["awful", "terrible", "broken", "useless", "horrible"]
PLAIN = ["parcel", "arrived", "tuesday", "box", "standard"]


def made_up(count: int, seed: int) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Texts whose sentiment is obvious from their words, with a matching emotion."""
    rng = np.random.default_rng(seed)
    texts, labels = [], []
    flags = np.zeros((count, len(EMOTIONS)), dtype=np.int8)
    for row in range(count):
        label = int(rng.integers(3))
        words = rng.choice([BAD, PLAIN, GOOD][label], size=3).tolist()
        texts.append(f"the product {row} is {' '.join(words)}")
        labels.append(label)
        flags[row, EMOTIONS.index(["anger", "neutral", "joy"][label])] = 1
    return texts, np.array(labels), flags


@pytest.fixture(scope="module")
def trained() -> JointTrainer:
    texts, labels, flags = made_up(300, seed=0)
    held_texts, held_labels, held_flags = made_up(90, seed=1)
    tokenizer = train(count_words([*texts, *held_texts]), 200)
    config = EncoderConfig(
        vocab_size=len(tokenizer), max_length=16, embedding_size=16, hidden_size=32,
        layers=2, heads=2, feed_forward_size=64, dropout=0.1,
    )  # fmt: skip
    torch.manual_seed(0)
    data = JointData(
        texts, labels, texts, flags, (held_texts, held_labels), (held_texts, held_flags)
    )
    settings = JointConfig(
        steps=150, batch_size=32, learning_rate=3e-3, warmup_steps=10, eval_every=50
    )
    trainer = JointTrainer(Encoder(config), tokenizer, data, settings, CPU)
    trainer.run()
    return trainer


def test_all_three_tasks_are_learned_together(trained: JointTrainer) -> None:
    first, last = trained.history[0], trained.history[-1]
    assert len(trained.history) == 3
    assert last["validation_sentiment_macro_f1"] > 0.9
    # The made up data only ever shows three of the seven emotions. Those
    # three are found perfectly; the four that never occur score zero.
    assert last["validation_emotion_macro_f1"] == pytest.approx(3 / 7, abs=0.01)
    assert last["contrastive_loss"] < first["contrastive_loss"]
    assert trained.best_score > 0.7


def test_the_best_checkpoint_is_the_one_kept(trained: JointTrainer) -> None:
    assert trained.best_state is not None
    for name, value in trained.model.state_dict().items():
        assert torch.equal(value.cpu(), trained.best_state[name]), name


def test_vectors_put_texts_of_the_same_kind_closer(trained: JointTrainer) -> None:
    texts = ["the product 1 is great lovely perfect", "the product 2 is wonderful excellent great",
             "the product 3 is awful broken useless"]  # fmt: skip
    vectors = predict(trained.model, trained.tokenizer, texts, CPU)[2]
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)
    assert vectors[0] @ vectors[1] > vectors[0] @ vectors[2]


def test_predict_keeps_order_whatever_the_batch_size(trained: JointTrainer) -> None:
    texts = [
        "awful",
        "the product is great lovely wonderful perfect excellent",
        "",
        "parcel arrived",
    ]
    together = predict(trained.model, trained.tokenizer, texts, CPU, batch_size=4)
    one_by_one = predict(trained.model, trained.tokenizer, texts, CPU, batch_size=1)
    for a, b in zip(together, one_by_one, strict=True):
        assert np.allclose(a, b, atol=1e-5)
    assert np.allclose(together[0].sum(axis=1), 1.0, atol=1e-5)
    assert np.isfinite(together[2]).all()


def test_contrastive_loss_is_low_for_matching_pairs_and_high_for_mismatched() -> None:
    torch.manual_seed(0)
    vectors = torch.randn(16, 8)
    matched = contrastive_loss(vectors, vectors + 0.01 * torch.randn(16, 8), temperature=0.05)
    shuffled = contrastive_loss(vectors, vectors[torch.randperm(16)], temperature=0.05)
    assert matched < 0.05 < 1.0 < shuffled
    # With nothing to tell the rows apart the loss is ln(batch size): pure guessing.
    same = contrastive_loss(torch.ones(16, 8), torch.ones(16, 8), temperature=0.05)
    assert same.item() == pytest.approx(np.log(16), abs=1e-4)


def test_two_readings_differ_in_train_mode_only() -> None:
    """Dropout is the only source of difference between the two readings.

    In eval mode they are identical and the loss would have nothing to learn from.
    """
    config = EncoderConfig(vocab_size=30, max_length=8, embedding_size=8, hidden_size=16,
                           layers=1, heads=2, feed_forward_size=32, dropout=0.2)  # fmt: skip
    model = JointModel(Encoder(config))
    ids = torch.randint(5, 30, (4, 6))
    mask = torch.ones_like(ids)
    model.train()
    assert not torch.allclose(model.embed(ids, mask), model.embed(ids, mask))
    model.eval()
    assert torch.allclose(model.embed(ids, mask), model.embed(ids, mask))


def test_pad_batch() -> None:
    ids, mask = pad_batch([[2, 7, 3], [2, 7, 8, 9, 3]])
    assert ids.tolist() == [[2, 7, 3, PAD_ID, PAD_ID], [2, 7, 8, 9, 3]]
    assert mask.tolist() == [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]


def test_macro_f1_treats_a_rare_class_like_a_common_one() -> None:
    truth = np.array([0] * 9 + [1])
    always_common = np.zeros(10, dtype=int)
    assert macro_f1(truth, truth, 2) == 1.0
    # 90% accurate, but it never finds class 1.
    assert macro_f1(truth, always_common, 2) == pytest.approx((18 / 19 + 0) / 2)


def test_thresholds_are_tuned_per_class() -> None:
    flags = np.array([[1, 0], [1, 0], [0, 1], [0, 0]])
    probabilities = np.array([[0.9, 0.12], [0.81, 0.12], [0.22, 0.31], [0.1, 0.06]])
    thresholds, score = tune_thresholds(probabilities, flags)
    assert score == 1.0
    assert 0.22 < thresholds[0] <= 0.81 and 0.12 < thresholds[1] <= 0.31


def test_best_mix_leans_on_whichever_model_is_right() -> None:
    truth = np.array([0, 1, 0, 1])
    right = np.eye(2)[truth]
    wrong = np.eye(2)[1 - truth]

    def accuracy(mixed: np.ndarray) -> float:
        return float((mixed.argmax(axis=1) == truth).mean())

    assert best_mix(right, wrong, accuracy)[0] > 0.5
    assert best_mix(wrong, right, accuracy)[0] < 0.5
    assert best_mix(right, right, accuracy)[1] == 1.0


def test_spearman() -> None:
    assert spearman(np.array([1.0, 2, 3, 4]), np.array([10.0, 20, 30, 40])) == pytest.approx(1.0)
    assert spearman(np.array([1.0, 2, 3, 4]), np.array([4.0, 3, 2, 1])) == pytest.approx(-1.0)
    assert spearman(np.array([1.0, 2, 3, 4]), np.array([1.0, 8, 27, 1000])) == pytest.approx(1.0)
    assert abs(spearman(np.array([1.0, 2, 2, 3]), np.array([1.0, 3, 2, 4])) - 0.9487) < 1e-3
