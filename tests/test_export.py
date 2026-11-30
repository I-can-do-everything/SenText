"""Exporting to ONNX: the exported model must say what the PyTorch one says."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")

from sentext.bpe import PAD_ID  # noqa: E402
from sentext.encoder import EncoderAnalyzer  # noqa: E402
from sentext.schema import EMOTIONS  # noqa: E402
from training.bpe_train import count_words, train  # noqa: E402
from training.encoder import Encoder, EncoderConfig  # noqa: E402
from training.export import export_onnx, passes_gate, quantize, write_manifest  # noqa: E402
from training.joint import JointModel, predict  # noqa: E402

TEXTS = [
    "the battery is great and lasts all day",
    "",
    "terrible support",
    "the parcel arrived on tuesday in a standard box and the screen is lovely but pricey",
]


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    folder = tmp_path_factory.mktemp("export")
    tokenizer = train(count_words([t for t in TEXTS if t] * 3), 150)
    tokenizer.save(folder / "tokenizer.json")
    config = EncoderConfig(
        vocab_size=len(tokenizer), max_length=16, embedding_size=16, hidden_size=32,
        layers=2, heads=4, feed_forward_size=64, dropout=0.1,
    )  # fmt: skip
    torch.manual_seed(0)
    model = JointModel(Encoder(config))
    export_onnx(model, folder / "encoder.onnx")
    hybrid = {
        "sentiment_encoder_share": 1.0,
        "emotion_encoder_share": 1.0,
        "emotion_thresholds": np.full(len(EMOTIONS), 0.5),
    }
    args = (
        config.to_dict(),
        np.full(len(EMOTIONS), 0.5),
        hybrid,
        "test",
        folder / "tokenizer.json",
    )
    write_manifest(folder, "encoder.onnx", "float32", *args)
    return folder, model, tokenizer, args


def test_exported_model_matches_pytorch(exported) -> None:
    folder, model, tokenizer, _ = exported
    want = predict(model, tokenizer, TEXTS, torch.device("cpu"))
    got = EncoderAnalyzer(folder).raw(TEXTS)
    assert np.abs(want[0] - got.sentiment).max() < 1e-4
    assert np.abs(want[1] - got.emotion).max() < 1e-4
    assert np.abs(want[2] - got.embedding).max() < 1e-4


def test_export_is_one_file_with_the_weights_inside(exported) -> None:
    folder = exported[0]
    assert sorted(p.name for p in folder.iterdir()) == [
        "encoder.json",
        "encoder.onnx",
        "tokenizer.json",
    ]


def test_exported_model_takes_any_batch_and_length_including_all_padding(exported) -> None:
    import onnxruntime

    folder, model, _, _ = exported
    session = onnxruntime.InferenceSession(str(folder / "encoder.onnx"))
    for batch, length in [(1, 3), (5, 16), (2, 9)]:
        ids = torch.randint(5, model.encoder.config.vocab_size, (batch, length))
        mask = torch.ones_like(ids)
        if batch > 1:
            ids[0], mask[0] = PAD_ID, 0
        with torch.no_grad():
            want = model(ids, mask)
        got = session.run(None, {"ids": ids.numpy(), "mask": mask.numpy()})
        for a, b in zip(want, got, strict=True):
            assert np.isfinite(b).all()
            assert np.abs(a.numpy() - b).max() < 1e-4


def test_quantised_model_is_smaller_and_stays_close(exported, tmp_path: Path) -> None:
    folder, _, _, args = exported
    small = tmp_path / "int8"
    small.mkdir()
    (small / "tokenizer.json").write_bytes((folder / "tokenizer.json").read_bytes())
    quantize(folder / "encoder.onnx", small / "encoder.onnx")
    write_manifest(small, "encoder.onnx", "int8", *args)
    assert (small / "encoder.onnx").stat().st_size < (folder / "encoder.onnx").stat().st_size
    full, quantised = EncoderAnalyzer(folder).raw(TEXTS), EncoderAnalyzer(small).raw(TEXTS)
    # Not identical, that is the point of the gate, but the same answers on easy input.
    assert np.abs(full.sentiment - quantised.sentiment).max() < 0.1
    assert (full.embedding * quantised.embedding).sum(axis=1)[[0, 2, 3]].min() > 0.9


def test_gate() -> None:
    full = {"sentiment_macro_f1": 0.70, "emotion_macro_f1": 0.60, "similarity_spearman": 0.65}
    assert passes_gate(full, {**full})
    assert passes_gate(
        full, {"sentiment_macro_f1": 0.695, "emotion_macro_f1": 0.595, "similarity_spearman": 0.635}
    )
    assert not passes_gate(full, {**full, "sentiment_macro_f1": 0.68})
    assert not passes_gate(full, {**full, "emotion_macro_f1": 0.58})
    assert not passes_gate(full, {**full, "similarity_spearman": 0.62})
    # Getting better is never a reason to refuse.
    assert passes_gate(
        full, {"sentiment_macro_f1": 0.9, "emotion_macro_f1": 0.9, "similarity_spearman": 0.9}
    )
