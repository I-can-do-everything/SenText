"""Replaced token detection has several ways to go wrong without any error.

Each test here pins one of them.
"""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sentext.bpe import MASK_ID, SEP_ID  # noqa: E402
from training.data import offsets_path  # noqa: E402
from training.encoder import EncoderConfig, count_parameters  # noqa: E402
from training.pretrain import (  # noqa: E402
    FIRST_NORMAL_ID,
    Corpus,
    ReplacedTokenDetector,
    TrainConfig,
    Trainer,
    detection_scores,
    generator_config,
    sample_tokens,
)

# 56 ordinary tokens in 4 groups of 14. Every document uses one group only.
VOCAB = 61
GROUPS = 4
GROUP_SIZE = (VOCAB - 5) // GROUPS
TINY = EncoderConfig(
    vocab_size=VOCAB,
    max_length=16,
    embedding_size=16,
    hidden_size=32,
    layers=2,
    heads=4,
    feed_forward_size=64,
    dropout=0.1,
)
CPU = torch.device("cpu")


@pytest.fixture
def corpus_path(tmp_path: Path) -> Path:
    """400 documents, each drawn from one of four groups of tokens.

    A token from another group does not belong, which a small detector
    learns in about a thousand steps when the replacements are random.

    The fixture in test_pretrain.py (each token is the last one plus one)
    would have done as well: with random replacements the same detector
    reaches F1 0.64 there in 1,000 steps and 0.91 in 4,000. It was blamed
    for the detector not learning before that had been measured. What
    stops the detector on both corpora is the real generator.
    """
    rng = np.random.default_rng(0)
    tokens: list[int] = []
    offsets = [0]
    for _ in range(400):
        group = int(rng.integers(GROUPS))
        length = int(rng.integers(20, 40))
        members = FIRST_NORMAL_ID + group * GROUP_SIZE + rng.integers(0, GROUP_SIZE, size=length)
        tokens.extend([*members.tolist(), SEP_ID])
        offsets.append(len(tokens))
    path = tmp_path / "corpus.bin"
    np.asarray(tokens, dtype=np.uint16).tofile(path)
    np.save(offsets_path(path), np.asarray(offsets))
    return path


def example(model: ReplacedTokenDetector):
    torch.manual_seed(0)
    original = torch.randint(FIRST_NORMAL_ID, VOCAB, (4, 12))
    mask = torch.ones_like(original)
    chosen = torch.zeros_like(original, dtype=torch.bool)
    chosen[:, 2::4] = True
    corrupted = original.clone()
    corrupted[chosen] = MASK_ID
    return corrupted, mask, chosen, original


def test_generator_is_a_quarter_of_the_width_and_shares_the_embeddings() -> None:
    model = ReplacedTokenDetector(TINY)
    small = generator_config(TINY)
    assert (small.hidden_size, small.feed_forward_size, small.heads) == (8, 16, 1)
    assert small.layers == TINY.layers
    assert model.generator.embeddings is model.encoder.embeddings
    assert model.generator_head.embeddings is model.encoder.embeddings


def test_the_shipped_encoder_is_the_same_size_under_either_objective() -> None:
    model = ReplacedTokenDetector(EncoderConfig())
    assert count_parameters(model.encoder) == 5_257_216
    # Shared weights are counted once by parameters().
    assert count_parameters(model) > count_parameters(model.encoder)


def test_sampling_follows_the_probabilities_and_is_not_argmax() -> None:
    torch.manual_seed(0)
    flat = sample_tokens(torch.zeros(4000, 8))
    counts = torch.bincount(flat, minlength=8)
    # Argmax of equal logits would pick token 0 every time.
    assert counts.min() > 350 and counts.max() < 650

    peaked = torch.zeros(4000, 8)
    peaked[:, 3] = 4.0
    share = (sample_tokens(peaked) == 3).float().mean().item()
    expected = torch.softmax(peaked[0], dim=0)[3].item()
    assert abs(share - expected) < 0.03
    assert share < 0.95


def test_sampling_accepts_half_precision_logits() -> None:
    """Under mixed precision the logits arrive as 16 bit floats.

    This only shows such input is handled and still follows the
    probabilities. It does not prove the 32 bit cast is needed: on a CPU the
    same assertions hold without it.
    """
    torch.manual_seed(0)
    counts = torch.bincount(sample_tokens(torch.zeros(4000, 8).half()), minlength=8)
    assert counts.min() > 350 and counts.max() < 650


def test_a_guess_equal_to_the_original_is_labelled_original(monkeypatch) -> None:
    """Force the generator's guesses to be right; nothing may be labelled replaced."""
    model = ReplacedTokenDetector(TINY).eval()
    corrupted, mask, chosen, original = example(model)
    monkeypatch.setattr("training.pretrain.sample_tokens", lambda logits: original[chosen])
    _, _, metrics = model.losses(corrupted, mask, chosen, original)
    assert metrics["replaced_share"] == 0.0

    # And when every guess is wrong, exactly the chosen positions are replaced.
    wrong = (original[chosen] - FIRST_NORMAL_ID + 1) % (VOCAB - FIRST_NORMAL_ID) + FIRST_NORMAL_ID
    monkeypatch.setattr("training.pretrain.sample_tokens", lambda logits: wrong)
    _, _, metrics = model.losses(corrupted, mask, chosen, original)
    assert metrics["replaced_share"] == pytest.approx(chosen.float().mean().item())


def test_discriminator_loss_does_not_reach_the_generator() -> None:
    model = ReplacedTokenDetector(TINY)
    _, discriminator_loss, _ = model.losses(*example(model))
    discriminator_loss.backward()
    own = [
        name
        for name, parameter in model.named_parameters()
        if (name.startswith("generator.") or name.startswith("generator_head."))
        and "embeddings" not in name
    ]
    assert own
    for name in own:
        gradient = dict(model.named_parameters())[name].grad
        assert gradient is None or not gradient.any(), name
    # The discriminator itself and the shared embedding table do get one.
    assert model.encoder.project.weight.grad.any()
    assert model.encoder.embeddings.token.weight.grad.any()


def test_generator_loss_does_train_the_generator() -> None:
    model = ReplacedTokenDetector(TINY)
    generator_loss, _, _ = model.losses(*example(model))
    generator_loss.backward()
    assert model.generator.project.weight.grad.any()
    assert model.encoder.project.weight.grad is None


def test_vocabulary_logits_are_computed_only_at_the_hidden_positions() -> None:
    model = ReplacedTokenDetector(TINY)
    corrupted, mask, chosen, original = example(model)
    seen: list[int] = []
    model.generator_head.register_forward_hook(lambda _m, inputs, _o: seen.append(len(inputs[0])))
    model(corrupted, mask, chosen, original)
    assert seen == [int(chosen.sum())]


def test_detection_scores_expose_a_discriminator_that_has_given_up() -> None:
    mask = torch.ones(1, 10)
    replaced = torch.zeros(1, 10, dtype=torch.bool)
    replaced[0, 3] = True
    always_original = torch.full((1, 10), -5.0)
    assert detection_scores(always_original, replaced, mask) == {
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
    }
    perfect = torch.where(replaced, 5.0, -5.0)
    assert detection_scores(perfect, replaced, mask)["f1"] == 1.0
    flags_everything = torch.full((1, 10), 5.0)
    scores = detection_scores(flags_everything, replaced, mask)
    assert scores["recall"] == 1.0 and scores["precision"] == pytest.approx(0.1)


def test_detection_scores_ignore_padding() -> None:
    mask = torch.tensor([[1, 1, 0, 0]])
    replaced = torch.tensor([[True, False, False, False]])
    logits = torch.tensor([[5.0, -5.0, 5.0, 5.0]])
    assert detection_scores(logits, replaced, mask)["f1"] == 1.0


def test_the_generator_only_ever_sees_mask_tokens_at_hidden_positions(corpus_path: Path) -> None:
    config = TrainConfig(steps=10, batch_size=8, objective="rtd")
    trainer = Trainer(Corpus(corpus_path, 16, seed=0), TINY, config, None, CPU)
    for step in range(6):
        corrupted, _, chosen, _ = trainer._prepare(step, Corpus.TRAIN)
        assert (corrupted[chosen] == MASK_ID).all()


def learning_config(steps: int) -> TrainConfig:
    return TrainConfig(
        steps=steps,
        batch_size=32,
        warmup_steps=50,
        learning_rate=3e-3,
        objective="rtd",
        log_every=10**9,
    )


def test_generator_learns_which_tokens_go_together(corpus_path: Path) -> None:
    corpus = Corpus(corpus_path, 16, seed=0, validation_share=0.1)
    trainer = Trainer(corpus, TINY, learning_config(500), None, CPU)
    before = trainer.evaluate()["validation_generator_loss"]
    trainer.run()
    after = trainer.evaluate()["validation_generator_loss"]
    # Guessing over all 56 tokens costs ln 56 = 4.03. Knowing the group
    # narrows it to 14, which is ln 14 = 2.64.
    assert before > 3.9
    assert after < before - 0.4


def test_discriminator_learns_to_spot_tokens_that_do_not_belong(
    corpus_path: Path, monkeypatch
) -> None:
    """With the generator swapped for random guesses, so the task stays the same throughout.

    A real generator soon learns the groups and only makes mistakes inside the
    right group, which nothing can detect. On these toy corpora the
    discriminator's F1 then stays near zero, so a test built on the real
    generator would show nothing. Random replacements land in the wrong
    group three times in four.

    What this does not show: that the discriminator learns from the real
    generator's guesses. Only a run on real text can show that.
    """
    monkeypatch.setattr(
        "training.pretrain.sample_tokens",
        lambda logits: torch.randint(FIRST_NORMAL_ID, VOCAB, (len(logits),)),
    )
    corpus = Corpus(corpus_path, 16, seed=0, validation_share=0.1)
    trainer = Trainer(corpus, TINY, learning_config(1000), None, CPU)
    before = trainer.evaluate()
    trainer.run()
    after = trainer.evaluate()
    # Over three seeds at 1,000 steps: F1 0.62 to 0.82, precision 0.94 to
    # 0.98, loss 0.74 down to 0.15 to 0.24. The bars leave room for that spread.
    assert after["validation_discriminator_loss"] < before["validation_discriminator_loss"] / 2
    assert after["validation_precision"] > 0.8
    assert after["validation_f1"] > 0.4


def test_evaluating_does_not_change_the_run(corpus_path: Path) -> None:
    """How often a run stops to evaluate must not alter its weights."""
    quiet = TrainConfig(steps=24, batch_size=8, warmup_steps=5, objective="rtd")
    chatty = dataclasses.replace(quiet, log_every=4, eval_every=4, eval_batches=3)
    # Each trainer is built and run before the next is built: building one
    # seeds the random number stream, so two built side by side would start
    # their runs from different points in it.
    first = Trainer(Corpus(corpus_path, 16, seed=0), TINY, quiet, None, CPU)
    first.run()
    second = Trainer(Corpus(corpus_path, 16, seed=0), TINY, chatty, None, CPU)
    second.run()
    for (name, a), (_, b) in zip(
        first.model.state_dict().items(), second.model.state_dict().items(), strict=True
    ):
        assert torch.equal(a, b), name
    assert second.evaluate() == second.evaluate()


def test_resumed_run_matches_an_uninterrupted_one(corpus_path: Path, tmp_path: Path) -> None:
    config = TrainConfig(steps=30, batch_size=8, warmup_steps=5, objective="rtd")
    straight = Trainer(Corpus(corpus_path, 16, seed=0), TINY, config, tmp_path / "a", CPU)
    straight.run()
    Trainer(Corpus(corpus_path, 16, seed=0), TINY, config, tmp_path / "b", CPU).run(stop_at=13)
    resumed = Trainer(Corpus(corpus_path, 16, seed=0), TINY, config, tmp_path / "b", CPU)
    assert resumed.step == 13
    resumed.run()
    for (name, a), (_, b) in zip(
        straight.model.state_dict().items(), resumed.model.state_dict().items(), strict=True
    ):
        assert torch.equal(a, b), name


def test_a_checkpoint_cannot_be_resumed_under_the_other_objective(
    corpus_path: Path, tmp_path: Path
) -> None:
    corpus = Corpus(corpus_path, 16, seed=0)
    config = TrainConfig(steps=30, batch_size=8, objective="rtd")
    Trainer(corpus, TINY, config, tmp_path, CPU).run(stop_at=2)
    with pytest.raises(ValueError, match="objective"):
        Trainer(corpus, TINY, dataclasses.replace(config, objective="mlm"), tmp_path, CPU)
