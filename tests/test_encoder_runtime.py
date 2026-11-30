"""The exported encoder running inside the tool. Needs onnxruntime, not PyTorch."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnxruntime")

from sentext.baseline import BaselineAnalyzer
from sentext.encoder import MANIFEST, EncoderAnalyzer, EncoderUnavailable, load_encoder

FIXTURE = Path(__file__).parent / "fixtures" / "tiny_encoder"
TEXTS = [
    "the battery is great",
    "",
    "terrible support, nobody replied to my email and the parcel arrived late in a crushed box",
    "lovely screen",
]


@pytest.fixture(scope="module")
def analyzer() -> EncoderAnalyzer:
    return EncoderAnalyzer(FIXTURE)


def test_outputs_have_the_right_shapes_and_ranges(analyzer: EncoderAnalyzer) -> None:
    raw = analyzer.raw(TEXTS)
    assert raw.sentiment.shape == (4, 3) and raw.emotion.shape == (4, 7)
    assert raw.embedding.shape == (4, 16)
    assert np.allclose(raw.sentiment.sum(axis=1), 1.0, atol=1e-5)
    assert ((raw.emotion > 0) & (raw.emotion < 1)).all()
    assert np.isfinite(raw.embedding).all()
    assert np.allclose(np.linalg.norm(raw.embedding[[0, 2, 3]], axis=1), 1.0, atol=1e-4)


def test_a_text_scores_the_same_alone_or_in_any_batch(analyzer: EncoderAnalyzer) -> None:
    together = analyzer.raw(TEXTS)
    small_batches = EncoderAnalyzer(FIXTURE, batch_size=1).raw(TEXTS)
    reversed_order = analyzer.raw(TEXTS[::-1])
    for field in ("sentiment", "emotion", "embedding"):
        a, b, c = (getattr(p, field) for p in (together, small_batches, reversed_order))
        assert np.allclose(a, b, atol=1e-5), field
        assert np.allclose(a, c[::-1], atol=1e-5), field


def test_long_texts_are_cut_to_the_model_length(analyzer: EncoderAnalyzer) -> None:
    assert np.isfinite(analyzer.raw(["battery " * 500]).sentiment).all()


def test_no_texts(analyzer: EncoderAnalyzer) -> None:
    assert analyzer.raw([]).sentiment.shape == (0, 3)


def test_blend_mixes_by_the_shares_in_the_manifest(analyzer: EncoderAnalyzer) -> None:
    baseline = BaselineAnalyzer.load().predict(TEXTS)
    ours, mixed = analyzer.raw(TEXTS), analyzer.blend(TEXTS, baseline)
    assert analyzer.sentiment_share == 0.5 and analyzer.emotion_share == 0.25
    assert np.allclose(mixed.sentiment, 0.5 * ours.sentiment + 0.5 * baseline.sentiment, atol=1e-6)
    assert np.allclose(mixed.emotion, 0.25 * ours.emotion + 0.75 * baseline.emotion, atol=1e-6)
    assert np.allclose(mixed.sentiment.sum(axis=1), 1.0, atol=1e-5)
    assert np.array_equal(mixed.embedding, ours.embedding)


def copy_of_fixture(tmp_path: Path) -> Path:
    folder = tmp_path / "models"
    shutil.copytree(FIXTURE, folder)
    return folder


def test_a_changed_model_file_is_refused(tmp_path: Path) -> None:
    folder = copy_of_fixture(tmp_path)
    with (folder / "encoder.onnx").open("ab") as handle:
        handle.write(b"x")
    with pytest.raises(EncoderUnavailable, match="does not match its manifest"):
        EncoderAnalyzer(folder)


def test_the_wrong_tokenizer_is_refused(tmp_path: Path) -> None:
    folder = copy_of_fixture(tmp_path)
    tokenizer = json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))
    tokenizer["vocab"][-1] += "x"
    (folder / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")
    with pytest.raises(EncoderUnavailable, match="tokenizer"):
        EncoderAnalyzer(folder)


def test_load_encoder_modes(tmp_path: Path) -> None:
    assert load_encoder("baseline", FIXTURE) == (None, None)
    encoder, notice = load_encoder("auto", FIXTURE)
    assert encoder is not None and notice is None

    empty = tmp_path / "none"
    empty.mkdir()
    # Nothing installed: "auto" stays quiet, "encoder" says why it fell back.
    assert load_encoder("auto", empty) == (None, None)
    encoder, notice = load_encoder("encoder", empty)
    assert encoder is None and "no trained encoder is installed" in notice

    broken = copy_of_fixture(tmp_path)
    (broken / "encoder.onnx").write_bytes(b"not a model")
    encoder, notice = load_encoder("auto", broken)
    assert encoder is None and "does not match its manifest" in notice
    with pytest.raises(ValueError, match="unknown backend"):
        load_encoder("gpu", FIXTURE)


def test_manifest_lists_what_the_runtime_needs() -> None:
    manifest = json.loads((FIXTURE / MANIFEST).read_text(encoding="utf-8"))
    assert {
        "file",
        "sha256",
        "tokenizer_sha256",
        "max_length",
        "emotion_thresholds",
        "hybrid",
    } <= set(manifest)
    assert len(manifest["emotion_thresholds"]) == 7


def test_shipped_models_blend_the_encoder_with_the_baseline(analyzer: EncoderAnalyzer) -> None:
    from sentext.baseline import BaselineAnalyzer
    from sentext.encoder import ShippedModels

    texts = ["The battery is great.", "It broke after a day and nobody replied."]
    models = ShippedModels("encoder", encoder_folder=FIXTURE)
    assert models.notice is None and models.name == "encoder (tiny-fixture)"
    expected = analyzer.blend(texts, BaselineAnalyzer.load().predict(texts))
    got = models.predict(texts)
    assert np.allclose(got.sentiment, expected.sentiment, atol=1e-6)
    assert np.allclose(got.emotion, expected.emotion, atol=1e-6)
    assert (models.emotion_thresholds == analyzer.emotion_thresholds).all()

    plain = ShippedModels("baseline")
    assert plain.name == "baseline" and plain.encoder is None
    assert np.allclose(
        plain.predict(texts).sentiment, BaselineAnalyzer.load().predict(texts).sentiment
    )


def test_the_blend_is_tempered_when_the_manifest_says_so(analyzer: EncoderAnalyzer) -> None:
    from sentext.baseline import BaselineAnalyzer, temper

    texts = ["The battery is great.", "It broke after a day and nobody replied."]
    baseline = BaselineAnalyzer.load().predict(texts)
    plain = analyzer.blend(texts, baseline).sentiment
    # The fixture's manifest has no temperature, which means 1: no change.
    assert analyzer.sentiment_temperature == 1.0
    cooled = EncoderAnalyzer(FIXTURE)
    cooled.sentiment_temperature = 2.0
    got = cooled.blend(texts, baseline).sentiment
    assert np.allclose(got, temper(plain, 2.0), atol=1e-6)
    assert (got.argmax(axis=1) == plain.argmax(axis=1)).all()
    assert (got.max(axis=1) < plain.max(axis=1)).all()
