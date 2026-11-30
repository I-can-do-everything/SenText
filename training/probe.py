"""A quick check that pretraining taught the encoder something useful.

The encoder is frozen and each text becomes one vector (the average of its
token vectors). A plain linear classifier is then trained on those vectors.
If the vectors from a pretrained checkpoint are no better than the vectors
from an untrained network with random weights, pretraining is broken, however
good its loss curve looks.

Usage:
    uv run python -m training.probe runs/mlm/last.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from sentext.bpe import PAD_ID, Tokenizer
from training.data import TOKENIZER_PATH, amazon_sample, go_emotions_sentiment
from training.encoder import Encoder, EncoderConfig, mean_pool
from training.pretrain import pick_device


def load_encoder(checkpoint: Path, device: torch.device) -> tuple[Encoder, int]:
    """The encoder from a pretraining checkpoint, and the step it was saved at."""
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    encoder = Encoder(EncoderConfig(**state["encoder_config"]))
    prefix = "encoder."
    weights = {k[len(prefix) :]: v for k, v in state["model"].items() if k.startswith(prefix)}
    encoder.load_state_dict(weights)
    return encoder.to(device).eval(), int(state["step"])


@torch.no_grad()
def embed(
    encoder: Encoder,
    tokenizer: Tokenizer,
    texts: list[str],
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    """One vector per text, in the order given."""
    encoded = [tokenizer.encode(text, max_length=encoder.config.max_length) for text in texts]
    # Batching texts of similar length together wastes far less on padding.
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    vectors = np.zeros((len(texts), encoder.config.hidden_size), dtype=np.float32)
    for start in range(0, len(order), batch_size):
        indices = order[start : start + batch_size]
        width = max(len(encoded[i]) for i in indices)
        ids = torch.full((len(indices), width), PAD_ID, dtype=torch.long)
        for row, i in enumerate(indices):
            ids[row, : len(encoded[i])] = torch.tensor(encoded[i])
        ids = ids.to(device)
        mask = (ids != PAD_ID).long()
        vectors[indices] = mean_pool(encoder(ids, mask), mask).float().cpu().numpy()
    return vectors


def linear_probe_accuracy(
    train_x: np.ndarray,
    train_y: list[int],
    test_x: np.ndarray,
    test_y: list[int],
    steps: int = 300,
    seed: int = 0,
) -> float:
    """Fit a linear classifier on the training vectors and score it on the test vectors."""
    torch.manual_seed(seed)
    mean, scale = train_x.mean(axis=0), train_x.std(axis=0) + 1e-6
    x = torch.from_numpy((train_x - mean) / scale)
    y = torch.tensor(train_y)
    classifier = nn.Linear(x.shape[1], int(y.max()) + 1)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=0.02, weight_decay=1e-4)
    for _ in range(steps):
        optimizer.zero_grad()
        nn.functional.cross_entropy(classifier(x), y).backward()
        optimizer.step()
    with torch.no_grad():
        predicted = classifier(torch.from_numpy((test_x - mean) / scale)).argmax(dim=1)
    return float((predicted == torch.tensor(test_y)).float().mean())


def majority_share(labels: list[int]) -> float:
    return float(np.bincount(labels).max() / len(labels))


def run(
    checkpoint: Path, tokenizer_path: Path, sample: int, device_name: str | None = None
) -> dict[str, object]:
    device = pick_device(device_name)
    tokenizer = Tokenizer.load(tokenizer_path)
    pretrained, step = load_encoder(checkpoint, device)
    torch.manual_seed(0)
    untrained = Encoder(pretrained.config).to(device).eval()

    tasks = {
        "amazon_polarity": (amazon_sample("train", sample), amazon_sample("test", sample // 4)),
        "go_emotions_sentiment": (
            tuple(part[:sample] for part in go_emotions_sentiment("train")),
            go_emotions_sentiment("validation"),
        ),
    }
    results: dict[str, object] = {"checkpoint": str(checkpoint), "step": step}
    passed = True
    print(f"checkpoint at step {step:,}, device {device}")
    print(f"{'task':<24}{'majority':>10}{'untrained':>11}{'pretrained':>12}")
    for name, ((train_texts, train_y), (test_texts, test_y)) in tasks.items():
        scores = {}
        for label, encoder in (("untrained", untrained), ("pretrained", pretrained)):
            train_x = embed(encoder, tokenizer, list(train_texts), device)
            test_x = embed(encoder, tokenizer, list(test_texts), device)
            scores[label] = linear_probe_accuracy(train_x, list(train_y), test_x, list(test_y))
        scores["majority"] = majority_share(list(test_y))
        results[name] = scores
        print(
            f"{name:<24}{scores['majority']:>10.3f}"
            f"{scores['untrained']:>11.3f}{scores['pretrained']:>12.3f}"
        )
        passed = passed and scores["pretrained"] > scores["untrained"] + 0.02
    results["passed"] = passed
    print("PASS" if passed else "FAIL: pretrained is not clearly better than untrained")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER_PATH)
    parser.add_argument("--sample", type=int, default=20_000, help="training texts per task")
    parser.add_argument("--device", help="cpu, mps or cuda (default: the fastest available)")
    args = parser.parse_args()
    results = run(args.checkpoint, args.tokenizer, args.sample, args.device)
    out = args.checkpoint.with_name(f"probe_step{results['step']}.json")
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
