import dataclasses
import itertools
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sentext.bpe import CLS_ID, MASK_ID, PAD_ID, SEP_ID  # noqa: E402
from training.data import meta_path, offsets_path  # noqa: E402
from training.encoder import EncoderConfig  # noqa: E402
from training.pretrain import (  # noqa: E402
    FIRST_NORMAL_ID,
    Corpus,
    TrainConfig,
    Trainer,
    check_corpus_matches_tokenizer,
    learning_rate_scale,
    mask_tokens,
)

VOCAB = 60
TINY = EncoderConfig(
    vocab_size=VOCAB,
    max_length=16,
    embedding_size=16,
    hidden_size=32,
    layers=2,
    heads=2,
    feed_forward_size=64,
    dropout=0.1,
)
CPU = torch.device("cpu")


@pytest.fixture
def corpus_path(tmp_path: Path) -> Path:
    """300 short documents with a pattern a model can learn: each token is the last one plus one."""
    rng = np.random.default_rng(0)
    tokens: list[int] = []
    offsets = [0]
    for _ in range(300):
        start = int(rng.integers(FIRST_NORMAL_ID, VOCAB))
        length = int(rng.integers(3, 30))
        document = [
            FIRST_NORMAL_ID + (start + i) % (VOCAB - FIRST_NORMAL_ID) for i in range(length)
        ]
        tokens.extend([*document, SEP_ID])
        offsets.append(len(tokens))
    path = tmp_path / "corpus.bin"
    np.asarray(tokens, dtype=np.uint16).tofile(path)
    np.save(offsets_path(path), np.asarray(offsets))
    return path


def test_window_batch_is_full_and_wrapped(corpus_path: Path) -> None:
    ids, mask = Corpus(corpus_path, 16, seed=0).batch(step=0, batch_size=8)
    assert ids.shape == (8, 16)
    assert (ids[:, 0] == CLS_ID).all() and (ids[:, -1] == SEP_ID).all()
    assert mask.all()


def test_document_batch_starts_at_a_document_and_pads(corpus_path: Path) -> None:
    corpus = Corpus(corpus_path, 16, seed=0)
    ids, mask = corpus.batch(step=1, batch_size=8)
    assert (ids[:, 0] == CLS_ID).all()
    assert ((ids == PAD_ID) == (mask == 0)).all()
    for row, length in zip(ids, mask.sum(dim=1), strict=True):
        assert row[length - 1] == SEP_ID
        # No [SEP] before the end: the text is one document, not a slice across two.
        assert SEP_ID not in row[: length - 1]


def test_batches_depend_only_on_the_step(corpus_path: Path) -> None:
    first, second = Corpus(corpus_path, 16, seed=0), Corpus(corpus_path, 16, seed=0)
    for step in (0, 1, 7):
        assert torch.equal(first.batch(step, 8)[0], second.batch(step, 8)[0])
    assert not torch.equal(first.batch(2, 8)[0], first.batch(4, 8)[0])
    assert not torch.equal(first.batch(2, 8)[0], Corpus(corpus_path, 16, seed=1).batch(2, 8)[0])


def test_training_and_validation_batches_never_share_documents(tmp_path: Path) -> None:
    """Training documents are all token 10 and validation documents all token 20.

    If either kind of batch ever read across the boundary, the other value
    would show up in it.
    """
    tokens: list[int] = []
    offsets = [0]
    for index in range(200):
        value = 10 if index < 160 else 20
        tokens.extend([value] * (5 + index % 23) + [SEP_ID])
        offsets.append(len(tokens))
    path = tmp_path / "corpus.bin"
    np.asarray(tokens, dtype=np.uint16).tofile(path)
    np.save(offsets_path(path), np.asarray(offsets))

    corpus = Corpus(path, 16, seed=0, validation_share=0.2)
    assert corpus.first_validation_doc == 160
    for step in range(60):
        training, _ = corpus.batch(step, 16, Corpus.TRAIN)
        validation, _ = corpus.batch(step, 16, Corpus.VALIDATION)
        assert (training == 10).any() and not (training == 20).any(), step
        assert (validation == 20).any() and not (validation == 10).any(), step


def test_masking_leaves_special_tokens_and_padding_alone() -> None:
    generator = torch.Generator().manual_seed(0)
    ids = torch.randint(FIRST_NORMAL_ID, VOCAB, (64, 16))
    ids[:, 0], ids[:, 9], ids[:, 10:] = CLS_ID, SEP_ID, PAD_ID
    mask = (ids != PAD_ID).long()
    corrupted, chosen = mask_tokens(ids, mask, generator, 0.15, VOCAB)
    assert not chosen[:, 0].any() and not chosen[:, 9:].any()
    assert torch.equal(corrupted[~chosen], ids[~chosen])
    share = chosen.sum().item() / (64 * 8)
    assert 0.08 < share < 0.25
    hidden = (corrupted[chosen] == MASK_ID).float().mean().item()
    assert 0.6 < hidden < 0.95


def test_masking_always_picks_at_least_one_token() -> None:
    ids = torch.tensor([[CLS_ID, 7, 8, SEP_ID]])
    for seed in range(20):
        _, chosen = mask_tokens(
            ids, torch.ones_like(ids), torch.Generator().manual_seed(seed), 0.01, VOCAB
        )
        assert chosen.sum() >= 1


def test_learning_rate_warms_up_then_decays_to_zero() -> None:
    scale = [learning_rate_scale(step, 10, 100) for step in range(100)]
    assert scale[0] == pytest.approx(0.1)
    assert max(scale) == pytest.approx(1.0) and scale.index(max(scale)) in (9, 10)
    assert all(a >= b for a, b in itertools.pairwise(scale[10:]))
    assert learning_rate_scale(100, 10, 100) == 0.0


def test_model_can_memorise_one_batch(corpus_path: Path) -> None:
    """If this fails, something between the loss and the weights is broken."""
    config = TrainConfig(steps=10_000, batch_size=8, warmup_steps=1, learning_rate=3e-3)
    no_dropout = EncoderConfig(**{**TINY.to_dict(), "dropout": 0.0})
    trainer = Trainer(Corpus(corpus_path, 16, seed=0), no_dropout, config, None, CPU)
    for _ in range(300):
        trainer.step = 0  # the same batch and the same hidden positions every time
        metrics = trainer.train_step()
    assert metrics["loss"] < 0.05
    assert metrics["masked_accuracy"] == 1.0


def test_training_learns_the_pattern(corpus_path: Path) -> None:
    config = TrainConfig(
        steps=1500, batch_size=32, warmup_steps=75, learning_rate=3e-3, log_every=10**9
    )
    trainer = Trainer(Corpus(corpus_path, 16, seed=0), TINY, config, None, CPU)
    before = trainer.evaluate()["validation_masked_accuracy"]
    trainer.run()
    after = trainer.evaluate()["validation_masked_accuracy"]
    # Guessing is about 2%, and always answering with the commonest token
    # about 8%. Getting well past that needs the neighbouring tokens.
    assert before < 0.1
    assert after > 0.25


def test_resumed_run_matches_an_uninterrupted_one(corpus_path: Path, tmp_path: Path) -> None:
    config = TrainConfig(steps=30, batch_size=8, warmup_steps=5, checkpoint_every=1000)

    straight = Trainer(Corpus(corpus_path, 16, seed=0), TINY, config, tmp_path / "a", CPU)
    straight.run()

    first_half = Trainer(Corpus(corpus_path, 16, seed=0), TINY, config, tmp_path / "b", CPU)
    first_half.run(stop_at=13)
    assert first_half.step == 13
    second_half = Trainer(Corpus(corpus_path, 16, seed=0), TINY, config, tmp_path / "b", CPU)
    assert second_half.step == 13
    second_half.run()

    assert second_half.step == straight.step == 30
    for (name, a), (_, b) in zip(
        straight.model.state_dict().items(), second_half.model.state_dict().items(), strict=True
    ):
        assert torch.equal(a, b), name


def test_checkpoint_refuses_settings_that_change_training(
    corpus_path: Path, tmp_path: Path
) -> None:
    corpus = Corpus(corpus_path, 16, seed=0)
    base = TrainConfig(steps=30, batch_size=8, tokenizer_sha256="aaa")
    Trainer(corpus, TINY, base, tmp_path, CPU).run(stop_at=3)
    for change in (
        {"batch_size": 16},
        {"seed": 1},
        {"warmup_steps": 7},
        {"tokenizer_sha256": "bbb"},
    ):
        with pytest.raises(ValueError, match=next(iter(change))):
            Trainer(corpus, TINY, dataclasses.replace(base, **change), tmp_path, CPU)
    # Changing only how often it logs or saves is fine.
    resumed = Trainer(corpus, TINY, dataclasses.replace(base, log_every=7), tmp_path, CPU)
    assert resumed.step == 3


def test_training_refuses_a_corpus_from_another_tokenizer(tmp_path: Path) -> None:
    corpus_bin = tmp_path / "corpus.bin"
    with pytest.raises(SystemExit, match="missing"):
        check_corpus_matches_tokenizer(corpus_bin, "aaa")
    meta_path(corpus_bin).write_text('{"tokenizer_sha256": "aaa"}', encoding="utf-8")
    check_corpus_matches_tokenizer(corpus_bin, "aaa")
    with pytest.raises(SystemExit, match="different tokenizer"):
        check_corpus_matches_tokenizer(corpus_bin, "bbb")


def test_checkpoint_refuses_a_different_schedule(corpus_path: Path, tmp_path: Path) -> None:
    corpus = Corpus(corpus_path, 16, seed=0)
    Trainer(corpus, TINY, TrainConfig(steps=30, batch_size=8), tmp_path, CPU).run(stop_at=3)
    with pytest.raises(ValueError, match="planned for 30 steps"):
        Trainer(corpus, TINY, TrainConfig(steps=60, batch_size=8), tmp_path, CPU)


def test_device_can_be_forced_by_name_or_environment(monkeypatch) -> None:
    from training.pretrain import pick_device

    assert pick_device("cpu").type == "cpu"
    monkeypatch.setenv("SENTEXT_DEVICE", "cpu")
    assert pick_device().type == "cpu"
    monkeypatch.delenv("SENTEXT_DEVICE")
    assert pick_device().type in ("cpu", "cuda", "mps")


@pytest.mark.parametrize(
    ("release", "expected"),
    [("14.4.1", "cpu"), ("13.6", "cpu"), ("15.0", "mps"), ("26.1", "mps"), ("", "cpu")],
)
def test_apple_gpu_is_skipped_on_macos_versions_where_it_crashes(
    monkeypatch, capsys, release: str, expected: str
) -> None:
    import training.pretrain as pretrain

    monkeypatch.delenv("SENTEXT_DEVICE", raising=False)
    monkeypatch.setattr(pretrain.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(pretrain.torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(pretrain.platform, "mac_ver", lambda: (release, ("", "", ""), ""))
    assert pretrain.pick_device().type == expected
    assert ("not using the Apple GPU" in capsys.readouterr().out) == (expected == "cpu")
    # Asking for it by name still gets it, for anyone who wants to try.
    assert pretrain.pick_device("mps").type == "mps"
