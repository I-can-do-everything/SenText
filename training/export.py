"""Export a jointly trained model to one ONNX file the tool can run without PyTorch.

Two versions are made: one with ordinary 32 bit weights and one with the
weights squeezed into 8 bit integers, a quarter of the size. The small one
is only kept if it scores almost as well on validation; otherwise the big
one ships.

Usage:
    uv run python -m training.export runs/joint/mlm/model.pt
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from sentext.baseline import MODELS_DIR
from sentext.encoder import MANIFEST, EncoderAnalyzer
from sentext.schema import EMOTIONS, SENTIMENTS
from training.data import TOKENIZER_PATH, file_sha256
from training.encoder import Encoder, EncoderConfig
from training.joint import JointModel, macro_f1, tune_thresholds

# The 8 bit model is kept only if it gives up no more than this on validation.
MAX_CLASSIFICATION_DROP = 0.01
MAX_SIMILARITY_DROP = 0.02


class _Exported(nn.Module):
    """The three outputs the tool needs, under fixed names."""

    def __init__(self, model: JointModel) -> None:
        super().__init__()
        self.model = model

    def forward(self, ids: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return self.model(ids, mask)


def export_onnx(model: JointModel, path: Path) -> None:
    """Write ``model`` as ONNX, accepting any batch size and any text length."""
    model = model.cpu().eval()
    # The fused attention is a PyTorch shortcut. The version written out by
    # hand does the same sums with plain operations that export cleanly.
    model.encoder.set_fused_attention(False)
    ids = torch.randint(5, model.encoder.config.vocab_size, (2, 8))
    batch, length = torch.export.Dim("batch"), torch.export.Dim("length")
    torch.onnx.export(
        _Exported(model),
        (ids, torch.ones_like(ids)),
        str(path),
        input_names=["ids", "mask"],
        output_names=["sentiment", "emotion", "vector"],
        dynamic_shapes={"ids": {0: batch, 1: length}, "mask": {0: batch, 1: length}},
        dynamo=True,
        # One file, with the weights inside it.
        external_data=False,
        verbose=False,
    )


def quantize(source: Path, target: Path) -> None:
    """Store the weight matrices as 8 bit integers. The arithmetic stays the same shape."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(source), str(target), weight_type=QuantType.QInt8)


def write_manifest(
    folder: Path,
    file_name: str,
    precision: str,
    encoder_config: dict[str, int | float],
    emotion_thresholds: np.ndarray,
    hybrid: dict[str, object],
    name: str,
    tokenizer_path: Path,
    validation: dict[str, object] | None = None,
) -> None:
    manifest = {
        "name": name,
        "file": file_name,
        "precision": precision,
        "sha256": file_sha256(folder / file_name),
        "tokenizer_sha256": file_sha256(tokenizer_path),
        "max_length": encoder_config["max_length"],
        "encoder_config": encoder_config,
        "sentiments": list(SENTIMENTS),
        "emotions": list(EMOTIONS),
        "emotion_thresholds": [round(float(t), 4) for t in emotion_thresholds],
        "hybrid": {
            "sentiment_encoder_share": float(hybrid["sentiment_encoder_share"]),
            "emotion_encoder_share": float(hybrid["emotion_encoder_share"]),
            "emotion_thresholds": [round(float(t), 4) for t in hybrid["emotion_thresholds"]],
            # Applied to the blended sentiment so its confidence is honest.
            # A checkpoint from before this existed has none: 1 changes nothing.
            "sentiment_temperature": float(hybrid.get("sentiment_temperature", 1.0)),
        },
        "validation": validation or {},
    }
    (folder / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def load_joint(path: Path) -> tuple[JointModel, dict[str, object]]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = JointModel(Encoder(EncoderConfig(**state["encoder_config"])))
    model.load_state_dict(state["model"])
    return model.eval(), state


def validation_scores(folder: Path) -> dict[str, float]:
    """Score an exported encoder, alone, on the validation sets. Needs the datasets."""
    from training.data import STSB, go_emotions_emotions, go_emotions_sentiment, load
    from training.evaluate import spearman

    analyzer = EncoderAnalyzer(folder)
    texts, labels = go_emotions_sentiment("validation")
    sentiment = analyzer.raw(texts).sentiment.argmax(axis=1)
    texts, flags = go_emotions_emotions("validation")
    emotion = analyzer.raw(texts).emotion
    pairs = load(STSB, "validation")
    a = analyzer.raw(list(pairs["sentence1"])).embedding
    b = analyzer.raw(list(pairs["sentence2"])).embedding
    return {
        "sentiment_macro_f1": round(macro_f1(np.array(labels), sentiment, len(SENTIMENTS)), 4),
        "emotion_macro_f1": round(tune_thresholds(emotion, flags)[1], 4),
        "similarity_spearman": round(spearman((a * b).sum(axis=1), np.array(pairs["score"])), 4),
    }


def passes_gate(full: dict[str, float], small: dict[str, float]) -> bool:
    return (
        full["sentiment_macro_f1"] - small["sentiment_macro_f1"] <= MAX_CLASSIFICATION_DROP
        and full["emotion_macro_f1"] - small["emotion_macro_f1"] <= MAX_CLASSIFICATION_DROP
        and full["similarity_spearman"] - small["similarity_spearman"] <= MAX_SIMILARITY_DROP
    )


def export(model_path: Path, out_dir: Path, tokenizer_path: Path, skip_gate: bool = False) -> None:
    model, state = load_joint(model_path)
    if state["tokenizer_sha256"] != file_sha256(tokenizer_path):
        raise SystemExit("This model was trained with a different tokenizer file.")
    out_dir.mkdir(parents=True, exist_ok=True)
    if tokenizer_path.resolve() != (out_dir / "tokenizer.json").resolve():
        shutil.copy(tokenizer_path, out_dir / "tokenizer.json")

    def stage(precision: str) -> Path:
        """A folder holding one candidate exactly as it would ship, so it can be scored."""
        folder = Path(tempfile.mkdtemp(prefix=f"sentext-{precision}-"))
        shutil.copy(tokenizer_path, folder / "tokenizer.json")
        return folder

    common = (
        state["encoder_config"],
        np.asarray(state["emotion_thresholds"]),
        state["hybrid"],
        str(state["name"]),
        tokenizer_path,
    )
    full_dir, small_dir = stage("float32"), stage("int8")
    export_onnx(model, full_dir / "encoder.onnx")
    quantize(full_dir / "encoder.onnx", small_dir / "encoder.onnx")
    write_manifest(full_dir, "encoder.onnx", "float32", *common)
    write_manifest(small_dir, "encoder.onnx", "int8", *common)
    sizes = {d.name: (d / "encoder.onnx").stat().st_size / 1e6 for d in (full_dir, small_dir)}
    print(f"float32 {sizes[full_dir.name]:.1f} MB, int8 {sizes[small_dir.name]:.1f} MB")

    chosen, precision, scores = small_dir, "int8", {}
    if not skip_gate:
        full, small = validation_scores(full_dir), validation_scores(small_dir)
        print(f"float32 on validation: {full}")
        print(f"int8 on validation:    {small}")
        scores = {"float32": full, "int8": small}
        if not passes_gate(full, small):
            chosen, precision = full_dir, "float32"
            print("int8 loses too much, keeping float32")
    shutil.copy(chosen / "encoder.onnx", out_dir / "encoder.onnx")
    write_manifest(out_dir, "encoder.onnx", precision, *common, validation=scores)
    for folder in (full_dir, small_dir):
        shutil.rmtree(folder, ignore_errors=True)
    print(f"wrote {out_dir / 'encoder.onnx'} ({precision}) and {out_dir / MANIFEST}")


def make_fixture(folder: Path, seed: int = 0) -> None:
    """A tiny random model exported the same way, for tests that must not need PyTorch.

    Usage: uv run python -c "from pathlib import Path; from training.export import \\
        make_fixture; make_fixture(Path('tests/fixtures/tiny_encoder'))"
    """
    from training.bpe_train import count_words, train

    texts = [
        "the battery is great and lasts all day",
        "terrible support, nobody replied to my email",
        "the parcel arrived on tuesday in a standard box",
        "lovely screen but the price is far too high",
    ]
    folder.mkdir(parents=True, exist_ok=True)
    tokenizer = train(count_words(texts * 3), 120)
    tokenizer.save(folder / "tokenizer.json")
    config = EncoderConfig(
        vocab_size=len(tokenizer),
        max_length=16,
        embedding_size=8,
        hidden_size=16,
        layers=1,
        heads=2,
        feed_forward_size=32,
        dropout=0.0,
    )
    torch.manual_seed(seed)
    export_onnx(JointModel(Encoder(config)), folder / "encoder.onnx")
    write_manifest(
        folder,
        "encoder.onnx",
        "float32",
        config.to_dict(),
        np.full(len(EMOTIONS), 0.5),
        {
            "sentiment_encoder_share": 0.5,
            "emotion_encoder_share": 0.25,
            "emotion_thresholds": np.full(len(EMOTIONS), 0.4),
        },
        "tiny-fixture",
        folder / "tokenizer.json",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model", type=Path, help="runs/joint/<name>/model.pt")
    parser.add_argument("--out", type=Path, default=MODELS_DIR)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER_PATH)
    parser.add_argument("--skip-gate", action="store_true", help="ship int8 without scoring it")
    args = parser.parse_args()
    export(args.model, args.out, args.tokenizer, args.skip_gate)


if __name__ == "__main__":
    main()
