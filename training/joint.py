"""Joint training: turn a pretrained encoder into one that does three jobs at once.

Every step trains three things on the same encoder and adds their losses:

  sentiment     negative, neutral or positive, one of three
  emotion       seven yes or no answers, since a text can show several
  similarity    the same text read twice should land in the same place,
                and different texts apart (a contrastive loss)

Training them together matters. Trained one after another, each stage would
overwrite what the one before it taught the encoder.

Usage:
    uv run python -m training.joint --checkpoint runs/mlm/last.pt --name mlm
    uv run python -m training.joint --from-scratch --name scratch
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sentext.baseline import BaselineAnalyzer
from sentext.bpe import PAD_ID, Tokenizer
from sentext.schema import EMOTIONS, SENTIMENTS
from training.data import (
    STSB,
    TOKENIZER_PATH,
    amazon_sample,
    file_sha256,
    go_emotions_emotions,
    go_emotions_sentiment,
    in_calibration_split,
    load,
)
from training.encoder import Encoder, EncoderConfig, mean_pool
from training.pretrain import learning_rate_scale, make_optimizer, pick_device

RESULTS_PATH = Path("benchmarks/results.json")


@dataclass(frozen=True)
class JointConfig:
    steps: int = 6_000
    batch_size: int = 64
    # Lower than in pretraining. The encoder already knows something, and a
    # high rate would shake that loose before the new heads have settled.
    learning_rate: float = 1e-4
    warmup_steps: int = 300
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    # How sharply the contrastive loss separates "the same text" from "a
    # different one". Small values make it strict.
    temperature: float = 0.05
    seed: int = 0
    eval_every: int = 500


@dataclass
class JointData:
    """Everything joint training reads, already split. Tests pass a tiny made up one."""

    sentiment_texts: list[str]
    sentiment_labels: np.ndarray  # (n,) an index into SENTIMENTS
    emotion_texts: list[str]
    emotion_flags: np.ndarray  # (n, 7) zeros and ones
    validation_sentiment: tuple[list[str], np.ndarray]
    validation_emotion: tuple[list[str], np.ndarray]
    # Pairs of sentences with a human similarity score, used only to watch
    # the vectors improve. Never trained on.
    similarity_pairs: tuple[list[str], list[str], np.ndarray] | None = None


def load_data(amazon_reviews: int = 150_000) -> JointData:
    """The same training texts the baseline was fitted on, minus the calibration split."""

    def keep(texts: list[str], labels: np.ndarray) -> tuple[list[str], np.ndarray]:
        mask = np.array([not in_calibration_split(text) for text in texts])
        return [text for text, kept in zip(texts, mask, strict=True) if kept], labels[mask]

    reddit_texts, reddit_labels = go_emotions_sentiment("train")
    review_texts, review_labels = amazon_sample("train", amazon_reviews)
    sentiment_texts, sentiment_labels = keep(
        [*reddit_texts, *review_texts],
        np.array([*reddit_labels, *(2 * np.array(review_labels))]),
    )
    emotion_texts, emotion_flags = keep(*go_emotions_emotions("train"))
    validation_sentiment = go_emotions_sentiment("validation")
    pairs = load(STSB, "validation")
    return JointData(
        sentiment_texts,
        sentiment_labels,
        emotion_texts,
        emotion_flags,
        (validation_sentiment[0], np.array(validation_sentiment[1])),
        go_emotions_emotions("validation"),
        (list(pairs["sentence1"]), list(pairs["sentence2"]), np.array(pairs["score"])),
    )


class JointModel(nn.Module):
    """The encoder with two small heads on the averaged token vectors."""

    def __init__(self, encoder: Encoder) -> None:
        super().__init__()
        self.encoder = encoder
        hidden = encoder.config.hidden_size
        self.dropout = nn.Dropout(encoder.config.dropout)
        self.sentiment = nn.Linear(hidden, len(SENTIMENTS))
        self.emotion = nn.Linear(hidden, len(EMOTIONS))

    def embed(self, ids: Tensor, mask: Tensor) -> Tensor:
        """One vector per text, before any head. (B, H)."""
        return mean_pool(self.encoder(ids, mask), mask)

    def forward(self, ids: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Sentiment logits (B, 3), emotion logits (B, 7) and the unit length vector (B, H)."""
        pooled = self.embed(ids, mask)
        dropped = self.dropout(pooled)
        return self.sentiment(dropped), self.emotion(dropped), F.normalize(pooled, dim=-1)


def contrastive_loss(first: Tensor, second: Tensor, temperature: float) -> Tensor:
    """Pull the two readings of each text together and push different texts apart.

    first and second are (B, H): the same B texts encoded twice. Dropout
    makes the two readings slightly different. Row i of ``first`` should be
    closer to row i of ``second`` than to any other row, which is a
    classification problem with B classes where the right answer for row i
    is i.
    """
    first, second = F.normalize(first, dim=-1), F.normalize(second, dim=-1)
    similarity = first @ second.T / temperature
    target = torch.arange(len(first), device=first.device)
    # Both directions: each first reading finds its second, and the other way round.
    return (F.cross_entropy(similarity, target) + F.cross_entropy(similarity.T, target)) / 2


def pad_batch(encoded: list[list[int]]) -> tuple[Tensor, Tensor]:
    """Bring a list of token id lists to one length. Returns the ids and the mask, (B, T)."""
    width = max(len(ids) for ids in encoded)
    batch = torch.full((len(encoded), width), PAD_ID, dtype=torch.long)
    for row, ids in enumerate(encoded):
        batch[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    return batch, (batch != PAD_ID).long()


def encode_all(tokenizer: Tokenizer, texts: list[str], max_length: int) -> list[list[int]]:
    return [tokenizer.encode(text, max_length=max_length) for text in texts]


@torch.no_grad()
def predict(
    model: JointModel,
    tokenizer: Tokenizer,
    texts: list[str],
    device: torch.device,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sentiment probabilities, emotion probabilities and vectors, in the order given."""
    model.eval()
    encoded = encode_all(tokenizer, texts, model.encoder.config.max_length)
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    sentiment = np.zeros((len(texts), len(SENTIMENTS)), dtype=np.float32)
    emotion = np.zeros((len(texts), len(EMOTIONS)), dtype=np.float32)
    vectors = np.zeros((len(texts), model.encoder.config.hidden_size), dtype=np.float32)
    for start in range(0, len(order), batch_size):
        indices = order[start : start + batch_size]
        ids, mask = pad_batch([encoded[i] for i in indices])
        sentiment_logits, emotion_logits, vector = model(ids.to(device), mask.to(device))
        sentiment[indices] = sentiment_logits.float().softmax(dim=-1).cpu().numpy()
        emotion[indices] = emotion_logits.float().sigmoid().cpu().numpy()
        vectors[indices] = vector.float().cpu().numpy()
    return sentiment, emotion, vectors


def macro_f1(truth: np.ndarray, predicted: np.ndarray, classes: int) -> float:
    """The F1 of each class, averaged, so a rare class counts as much as a common one."""
    scores = []
    for index in range(classes):
        hits = float(((predicted == index) & (truth == index)).sum())
        precision = hits / max(1.0, float((predicted == index).sum()))
        recall = hits / max(1.0, float((truth == index).sum()))
        scores.append(2 * precision * recall / (precision + recall) if hits else 0.0)
    return float(np.mean(scores))


def tune_thresholds(probabilities: np.ndarray, flags: np.ndarray) -> tuple[np.ndarray, float]:
    """The best cut off per emotion on these examples, and the macro F1 it gives."""
    # The grid is in the same 32 bit floats the thresholds are stored in, so a
    # cut off behaves the same later as it did when it was chosen.
    grid = np.arange(0.05, 0.96, 0.025).astype(np.float32)
    thresholds = np.full(flags.shape[1], 0.5, dtype=np.float32)
    scores = []
    for column in range(flags.shape[1]):
        truth = flags[:, column] == 1
        best = 0.0
        for cut in grid:
            said = probabilities[:, column] >= cut
            hits = float((said & truth).sum())
            score = 2 * hits / max(1.0, float(said.sum() + truth.sum()))
            if score > best:
                best, thresholds[column] = score, cut
        scores.append(best)
    return thresholds, float(np.mean(scores))


def best_mix(first: np.ndarray, second: np.ndarray, score) -> tuple[float, float]:
    """The share of ``first`` in a blend of two sets of probabilities that scores best.

    0 means use only ``second``, 1 only ``first``. Returns the share and its score.
    """
    best_share, best_score = 0.0, -1.0
    for share in np.linspace(0.0, 1.0, 21):
        value = score(share * first + (1 - share) * second)
        if value > best_score:
            best_share, best_score = float(share), float(value)
    return best_share, best_score


class JointTrainer:
    def __init__(
        self,
        encoder: Encoder,
        tokenizer: Tokenizer,
        data: JointData,
        config: JointConfig,
        device: torch.device | None = None,
    ) -> None:
        self.config = config
        self.device = device or pick_device()
        self.tokenizer = tokenizer
        self.data = data
        torch.manual_seed(config.seed)
        self.model = JointModel(encoder).to(self.device)
        self.optimizer = make_optimizer(self.model, config)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lambda step: learning_rate_scale(step, config.warmup_steps, config.steps),
        )
        max_length = encoder.config.max_length
        self._sentiment = encode_all(tokenizer, data.sentiment_texts, max_length)
        self._emotion = encode_all(tokenizer, data.emotion_texts, max_length)
        # Batches are drawn one class at a time, so each of the three
        # sentiments is a third of every batch however lopsided the data is.
        self._by_sentiment = [
            np.flatnonzero(data.sentiment_labels == index) for index in range(len(SENTIMENTS))
        ]
        # For the contrastive loss, each distinct text once. Two copies of
        # "great product" in a batch would be told to move apart.
        distinct: dict[tuple[int, ...], None] = {}
        for ids in [*self._sentiment, *self._emotion]:
            distinct.setdefault(tuple(ids), None)
        self._contrast = [list(ids) for ids in distinct]
        self.step = 0
        self.history: list[dict[str, float]] = []
        self.best_score = -1.0
        self.best_state: dict[str, Tensor] | None = None

    def _batches(
        self, step: int
    ) -> tuple[list[list[int]], Tensor, list[list[int]], Tensor, list[list[int]]]:
        rng = np.random.default_rng([self.config.seed, step])
        size = self.config.batch_size
        classes = rng.integers(len(SENTIMENTS), size=size)
        sentiment_rows = [int(rng.choice(self._by_sentiment[c])) for c in classes]
        emotion_rows = rng.integers(len(self._emotion), size=size)
        contrast_rows = rng.choice(
            len(self._contrast), size=min(size, len(self._contrast)), replace=False
        )
        return (
            [self._sentiment[i] for i in sentiment_rows],
            torch.from_numpy(self.data.sentiment_labels[sentiment_rows]).long(),
            [self._emotion[i] for i in emotion_rows],
            torch.from_numpy(self.data.emotion_flags[emotion_rows]).float(),
            [self._contrast[i] for i in contrast_rows],
        )

    def train_step(self) -> dict[str, float]:
        self.model.train()
        sentiment_ids, sentiment_y, emotion_ids, emotion_y, contrast_ids = self._batches(self.step)

        ids, mask = (t.to(self.device) for t in pad_batch(sentiment_ids))
        sentiment_loss = F.cross_entropy(self.model(ids, mask)[0], sentiment_y.to(self.device))

        ids, mask = (t.to(self.device) for t in pad_batch(emotion_ids))
        emotion_loss = F.binary_cross_entropy_with_logits(
            self.model(ids, mask)[1], emotion_y.to(self.device)
        )

        # The same batch through the encoder twice. In train mode dropout
        # switches off different units each time, which is the only thing
        # that makes the two readings differ.
        ids, mask = (t.to(self.device) for t in pad_batch(contrast_ids))
        contrast = contrastive_loss(
            self.model.embed(ids, mask), self.model.embed(ids, mask), self.config.temperature
        )

        loss = sentiment_loss + emotion_loss + contrast
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
        self.optimizer.step()
        self.scheduler.step()
        self.step += 1
        return {
            "loss": loss.item(),
            "sentiment_loss": sentiment_loss.item(),
            "emotion_loss": emotion_loss.item(),
            "contrastive_loss": contrast.item(),
        }

    def validate(self) -> dict[str, float]:
        texts, labels = self.data.validation_sentiment
        sentiment = predict(self.model, self.tokenizer, texts, self.device)[0]
        texts, flags = self.data.validation_emotion
        emotion = predict(self.model, self.tokenizer, texts, self.device)[1]
        scores = {
            "validation_sentiment_macro_f1": macro_f1(
                labels, sentiment.argmax(axis=1), len(SENTIMENTS)
            ),
            "validation_emotion_macro_f1": tune_thresholds(emotion, flags)[1],
        }
        if self.data.similarity_pairs is not None:
            from training.evaluate import spearman

            first, second, human = self.data.similarity_pairs
            a = predict(self.model, self.tokenizer, first, self.device)[2]
            b = predict(self.model, self.tokenizer, second, self.device)[2]
            scores["validation_similarity_spearman"] = spearman((a * b).sum(axis=1), human)
        return scores

    def run(self) -> None:
        """Train, checking on validation as it goes and keeping the best weights seen."""
        started = time.perf_counter()
        window: dict[str, float] = {}
        count = 0
        while self.step < self.config.steps:
            for key, value in self.train_step().items():
                window[key] = window.get(key, 0.0) + value
            count += 1
            if self.step % self.config.eval_every == 0 or self.step == self.config.steps:
                record = {
                    "step": float(self.step),
                    **{key: round(value / count, 4) for key, value in window.items()},
                    **{key: round(value, 4) for key, value in self.validate().items()},
                    "minutes": round((time.perf_counter() - started) / 60, 2),
                }
                print(json.dumps(record))
                self.history.append(record)
                window, count = {}, 0
                # The checkpoint that is kept is the one that does best on
                # the two labelled tasks together, not simply the last one.
                score = (
                    record["validation_sentiment_macro_f1"] + record["validation_emotion_macro_f1"]
                ) / 2
                if score > self.best_score:
                    self.best_score = score
                    self.best_state = {
                        name: value.detach().cpu().clone()
                        for name, value in self.model.state_dict().items()
                    }
        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)


def finish(
    trainer: JointTrainer, name: str, out_dir: Path, source: dict[str, object]
) -> dict[str, object]:
    """Score the trained model on the test sets, alone and mixed with the baseline, and save it."""
    from training.baselines import baseline_predict
    from training.evaluate import spearman, test_scores

    model, tokenizer, device = trainer.model, trainer.tokenizer, trainer.device

    def encoder_predict(texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        sentiment, emotion, _ = predict(model, tokenizer, texts, device)
        return sentiment, emotion

    tfidf_predict = baseline_predict(BaselineAnalyzer.load())

    # Everything chosen here (thresholds, mixing shares) is chosen on validation.
    texts, labels = trainer.data.validation_sentiment
    encoder_sentiment, tfidf_sentiment = encoder_predict(texts)[0], tfidf_predict(texts)[0]
    sentiment_share, _ = best_mix(
        encoder_sentiment,
        tfidf_sentiment,
        lambda mixed: macro_f1(labels, mixed.argmax(axis=1), len(SENTIMENTS)),
    )
    texts, flags = trainer.data.validation_emotion
    encoder_emotion, tfidf_emotion = encoder_predict(texts)[1], tfidf_predict(texts)[1]
    encoder_thresholds, _ = tune_thresholds(encoder_emotion, flags)
    emotion_share, _ = best_mix(
        encoder_emotion, tfidf_emotion, lambda mixed: tune_thresholds(mixed, flags)[1]
    )
    hybrid_thresholds, _ = tune_thresholds(
        emotion_share * encoder_emotion + (1 - emotion_share) * tfidf_emotion, flags
    )

    def hybrid_predict(texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        ours, theirs = encoder_predict(texts), tfidf_predict(texts)
        return (
            sentiment_share * ours[0] + (1 - sentiment_share) * theirs[0],
            emotion_share * ours[1] + (1 - emotion_share) * theirs[1],
        )

    # The blend's confidence gets a temperature of its own, fitted on the
    # held out calibration split the same way the baseline's was. It does
    # not change which label wins, so the test scores below are unaffected.
    from training.calibrate import fit_and_measure

    calibration = fit_and_measure(hybrid_predict)
    sentiment_temperature = float(calibration["sentiment_temperature"])  # type: ignore[arg-type]

    record: dict[str, object] = {
        "source": source,
        "config": asdict(trainer.config),
        "validation_history": trainer.history,
        "encoder_alone": test_scores(encoder_predict, encoder_thresholds),
        "hybrid": {
            "sentiment_encoder_share": sentiment_share,
            "emotion_encoder_share": emotion_share,
            **test_scores(hybrid_predict, hybrid_thresholds),
            "calibration": calibration,
        },
    }
    pairs = load(STSB, "test")
    a = predict(model, tokenizer, list(pairs["sentence1"]), device)[2]
    b = predict(model, tokenizer, list(pairs["sentence2"]), device)[2]
    record["stsb_test_spearman"] = round(spearman((a * b).sum(axis=1), np.array(pairs["score"])), 4)

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "encoder_config": model.encoder.config.to_dict(),
            "tokenizer_sha256": file_sha256(TOKENIZER_PATH),
            "emotion_thresholds": encoder_thresholds,
            "hybrid": {
                "sentiment_encoder_share": sentiment_share,
                "emotion_encoder_share": emotion_share,
                "emotion_thresholds": hybrid_thresholds,
                "sentiment_temperature": sentiment_temperature,
            },
            "name": name,
        },
        out_dir / "model.pt",
    )
    (out_dir / "history.json").write_text(json.dumps(trainer.history, indent=2), encoding="utf-8")

    everything: dict[str, object] = {}
    if RESULTS_PATH.exists():
        everything = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    everything[f"encoder_{name}"] = record
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(everything, indent=2) + "\n", encoding="utf-8")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--checkpoint", type=Path, help="a pretraining checkpoint, runs/.../last.pt"
    )
    parser.add_argument("--from-scratch", action="store_true", help="start from random weights")
    parser.add_argument("--name", required=True, help="a label for this run, such as mlm or rtd")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=JointConfig.steps)
    parser.add_argument("--learning-rate", type=float, default=JointConfig.learning_rate)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER_PATH)
    parser.add_argument("--device", help="cpu, mps or cuda (default: the fastest available)")
    args = parser.parse_args()
    if (args.checkpoint is None) == (not args.from_scratch):
        parser.error("give either --checkpoint or --from-scratch")

    device = pick_device(args.device)
    tokenizer = Tokenizer.load(args.tokenizer)
    if args.from_scratch:
        torch.manual_seed(args.seed)
        encoder = Encoder(EncoderConfig(vocab_size=len(tokenizer)))
        source: dict[str, object] = {"pretraining": "none"}
    else:
        from training.probe import load_encoder

        state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        recorded = state["train_config"].get("tokenizer_sha256")
        if recorded and recorded != file_sha256(args.tokenizer):
            raise SystemExit("This checkpoint was pretrained with a different tokenizer file.")
        encoder, step = load_encoder(args.checkpoint, device)
        source = {
            "pretraining": state["train_config"].get("objective", "mlm"),
            "pretraining_steps": step,
            "checkpoint": str(args.checkpoint),
        }
    name = args.name if args.seed == 0 else f"{args.name}_seed{args.seed}"
    config = JointConfig(steps=args.steps, learning_rate=args.learning_rate, seed=args.seed)
    print(f"device {device}, run {name}, {json.dumps(source)}")
    trainer = JointTrainer(encoder, tokenizer, load_data(), config, device)
    trainer.run()
    record = finish(trainer, name, Path("runs/joint") / name, source)
    for row in ("encoder_alone", "hybrid"):
        scores: dict[str, dict[str, float]] = record[row]
        print(
            f"{row:<14} emotion macro F1 {scores['go_emotions_emotion_test']['macro_f1']:.4f}  "
            f"sentiment macro F1 {scores['go_emotions_sentiment_test']['macro_f1']:.4f}  "
            f"Amazon {scores['amazon_polarity_test_sample']['accuracy_two_way']:.4f}"
        )
    print(f"similarity (STS-B test, Spearman) {record['stsb_test_spearman']}")
    print(f"saved runs/joint/{name}/model.pt and updated {RESULTS_PATH}")


if __name__ == "__main__":
    main()
