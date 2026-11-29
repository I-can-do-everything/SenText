"""Pretraining: teach the encoder the language before it sees a single label.

The model reads text with some tokens hidden and has to fill them in (a
masked language model). Nobody labels anything; the text is its own answer
key.

Usage:
    uv run python -m training.pretrain benchmark
    uv run python -m training.pretrain train --run-dir runs/mlm --steps 100000

``train`` picks up from ``<run-dir>/last.pt`` if it exists, so after a crash,
a closed laptop or a Colab disconnect the same command carries on.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sentext.bpe import CLS_ID, MASK_ID, PAD_ID, SEP_ID, SPECIAL_TOKENS, Tokenizer
from training.data import DATA_DIR, TOKENIZER_PATH, file_sha256, meta_path, offsets_path
from training.encoder import Encoder, EncoderConfig, MaskedTokenHead

FIRST_NORMAL_ID = len(SPECIAL_TOKENS)


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 100_000
    batch_size: int = 128
    learning_rate: float = 5e-4
    warmup_steps: int = 3_000
    weight_decay: float = 0.01
    mask_rate: float = 0.15
    grad_clip: float = 1.0
    seed: int = 0
    # Hash of the tokenizer file the corpus was encoded with. Empty in tests.
    tokenizer_sha256: str = ""
    log_every: int = 50
    eval_every: int = 1_000
    checkpoint_every: int = 500
    eval_batches: int = 20


RESUMABLE_SETTINGS = {"log_every", "eval_every", "checkpoint_every", "eval_batches"}


class Corpus:
    """The tokenized corpus on disk, read through a memory map.

    The last 1% of documents are held back to measure progress on text the
    model has not trained on.
    """

    TRAIN, VALIDATION = 0, 1

    def __init__(self, path: Path, max_length: int, seed: int, validation_share: float = 0.01):
        self.tokens = np.memmap(path, dtype=np.uint16, mode="r")
        self.offsets = np.load(offsets_path(path))
        self.max_length = max_length
        self.seed = seed
        documents = len(self.offsets) - 1
        self.first_validation_doc = documents - max(1, int(documents * validation_share))
        if self.first_validation_doc < 1:
            raise ValueError("corpus is too small to split")

    def _doc_range(self, split: int) -> tuple[int, int]:
        if split == self.TRAIN:
            return 0, self.first_validation_doc
        return self.first_validation_doc, len(self.offsets) - 1

    def batch(self, step: int, batch_size: int, split: int = TRAIN) -> tuple[Tensor, Tensor]:
        """The batch for ``step``: token ids and a mask of real tokens, both (B, T).

        A batch depends only on the seed, the split and the step number. That
        is what makes a resumed run see exactly the data it would have seen.

        Even steps are full windows cut from anywhere in the stream. Odd
        steps are the start of single documents, cut to a random length, so
        the model also learns from short texts that begin at [CLS], which is
        what it will be given once it is in use.
        """
        rng = np.random.default_rng([self.seed, split, step])
        first_doc, last_doc = self._doc_range(split)
        body = self.max_length - 2
        if step % 2 == 0:
            low, high = int(self.offsets[first_doc]), int(self.offsets[last_doc]) - body
            starts = rng.integers(low, max(high, low + 1), size=batch_size)
            windows = self.tokens[starts[:, None] + np.arange(body)[None, :]]
            ids = np.full((batch_size, self.max_length), SEP_ID, dtype=np.int64)
            ids[:, 0] = CLS_ID
            ids[:, 1:-1] = windows
            return torch.from_numpy(ids), torch.ones(batch_size, self.max_length, dtype=torch.long)

        length = int(rng.integers(8, body + 1))
        docs = rng.integers(first_doc, last_doc, size=batch_size)
        ids = np.full((batch_size, length + 2), PAD_ID, dtype=np.int64)
        ids[:, 0] = CLS_ID
        for row, doc in enumerate(docs):
            # The stored document ends with [SEP]; drop it and add it back
            # after cutting, so a shortened text still ends properly.
            tokens = self.tokens[self.offsets[doc] : self.offsets[doc + 1] - 1][:length]
            ids[row, 1 : 1 + len(tokens)] = tokens
            ids[row, 1 + len(tokens)] = SEP_ID
        ids = ids[:, : int((ids != PAD_ID).sum(axis=1).max())]
        return torch.from_numpy(ids), torch.from_numpy((ids != PAD_ID).astype(np.int64))


def mask_tokens(
    ids: Tensor,
    mask: Tensor,
    generator: torch.Generator,
    mask_rate: float,
    vocab_size: int,
    always_mask_token: bool = False,
) -> tuple[Tensor, Tensor]:
    """Hide a share of the tokens. Returns the corrupted ids and which positions were chosen.

    Of the chosen positions 80% become [MASK], 10% become a random token and
    10% are left alone. The model is asked to predict all of them, so it
    cannot assume that a token it can see is the right one.
    """
    candidates = mask.bool() & (ids >= FIRST_NORMAL_ID)
    chosen = (torch.rand(ids.shape, generator=generator) < mask_rate) & candidates
    if not chosen.any():
        first = candidates.flatten().nonzero()[0]
        chosen.view(-1)[first] = True
    corrupted = ids.clone()
    if always_mask_token:
        corrupted[chosen] = MASK_ID
        return corrupted, chosen
    roll = torch.rand(ids.shape, generator=generator)
    corrupted[chosen & (roll < 0.8)] = MASK_ID
    swap = chosen & (roll >= 0.8) & (roll < 0.9)
    random_ids = torch.randint(FIRST_NORMAL_ID, vocab_size, ids.shape, generator=generator)
    corrupted[swap] = random_ids[swap]
    return corrupted, chosen


class MaskedLanguageModel(nn.Module):
    def __init__(self, config: EncoderConfig) -> None:
        super().__init__()
        self.encoder = Encoder(config)
        self.head = MaskedTokenHead(config, self.encoder.embeddings)

    def forward(
        self, corrupted: Tensor, mask: Tensor, chosen: Tensor, original: Tensor
    ) -> tuple[Tensor, dict[str, float]]:
        hidden = self.encoder(corrupted, mask)
        # Pick out the hidden positions before the vocabulary sized layer.
        # Scoring all 16,000 tokens at every position would add about two
        # thirds to the time of a step (0.99 s against 0.59 s on a 4 core
        # CPU at batch size 32), for outputs nobody looks at.
        logits = self.head(hidden[chosen]).float()
        targets = original[chosen]
        loss = F.cross_entropy(logits, targets)
        accuracy = (logits.argmax(dim=-1) == targets).float().mean().item()
        return loss, {"loss": loss.item(), "masked_accuracy": accuracy}


def learning_rate_scale(step: int, warmup_steps: int, total_steps: int) -> float:
    """Climb in a straight line to the peak, then fall in a straight line to zero."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))


def make_optimizer(model: nn.Module, config: TrainConfig) -> torch.optim.AdamW:
    # Weight decay pulls weights towards zero. That makes sense for the big
    # matrices and none for biases or normalisation scales.
    decay, no_decay = [], []
    for parameter in model.parameters():
        (decay if parameter.ndim >= 2 else no_decay).append(parameter)
    groups = [
        {"params": decay, "weight_decay": config.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=config.learning_rate)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Trainer:
    def __init__(
        self,
        corpus: Corpus,
        encoder_config: EncoderConfig,
        config: TrainConfig,
        run_dir: Path | None,
        device: torch.device | None = None,
    ) -> None:
        self.corpus = corpus
        self.encoder_config = encoder_config
        self.config = config
        self.run_dir = run_dir
        self.device = device or pick_device()
        torch.manual_seed(config.seed)
        self.model = MaskedLanguageModel(encoder_config).to(self.device)
        self.optimizer = make_optimizer(self.model, config)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lambda step: learning_rate_scale(step, config.warmup_steps, config.steps),
        )
        # Half precision roughly doubles speed on an NVIDIA GPU. The scaler
        # keeps small gradients from rounding to zero in 16 bits.
        self.half_precision = self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.half_precision)
        self.step = 0
        if run_dir is not None:
            run_dir.mkdir(parents=True, exist_ok=True)
            if (run_dir / "last.pt").exists():
                self.load(run_dir / "last.pt")

    def _prepare(self, step: int, split: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        ids, mask = self.corpus.batch(step, self.config.batch_size, split)
        generator = torch.Generator().manual_seed(
            (self.config.seed * 1_000_003 + split) * 1_000_003 + step
        )
        corrupted, chosen = mask_tokens(
            ids, mask, generator, self.config.mask_rate, self.encoder_config.vocab_size
        )
        return (
            corrupted.to(self.device),
            mask.to(self.device),
            chosen.to(self.device),
            ids.to(self.device),
        )

    def _precision(self) -> contextlib.AbstractContextManager[object]:
        if self.half_precision:
            return torch.autocast("cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    def train_step(self) -> dict[str, float]:
        self.model.train()
        corrupted, mask, chosen, ids = self._prepare(self.step, Corpus.TRAIN)
        with self._precision():
            loss, metrics = self.model(corrupted, mask, chosen, ids)
        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()
        self.step += 1
        metrics["tokens"] = float(mask.sum().item())
        return metrics

    @torch.no_grad()
    def evaluate(self) -> dict[str, float]:
        self.model.eval()
        totals = {"loss": 0.0, "masked_accuracy": 0.0}
        for index in range(self.config.eval_batches):
            corrupted, mask, chosen, ids = self._prepare(index, Corpus.VALIDATION)
            _, metrics = self.model(corrupted, mask, chosen, ids)
            for key in totals:
                totals[key] += metrics[key] / self.config.eval_batches
        return {f"validation_{key}": value for key, value in totals.items()}

    def save(self, path: Path) -> None:
        state = {
            "step": self.step,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "encoder_config": self.encoder_config.to_dict(),
            "train_config": asdict(self.config),
            # Dropout draws from this. Without it a resumed run would drop
            # different units than the uninterrupted one.
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if self.device.type == "cuda" else None,
        }
        # Write to a temporary file and rename. A crash halfway through a
        # save then leaves the previous checkpoint intact instead of half a file.
        temporary = path.with_suffix(".tmp")
        torch.save(state, temporary)
        os.replace(temporary, path)

    def load(self, path: Path) -> None:
        state = torch.load(path, map_location=self.device, weights_only=False)
        if state["encoder_config"] != self.encoder_config.to_dict():
            raise ValueError("checkpoint was made with a different model shape")
        saved, wanted = state["train_config"], asdict(self.config)
        if saved["steps"] != wanted["steps"]:
            raise ValueError(
                f"checkpoint was planned for {saved['steps']} steps, "
                f"not {wanted['steps']}; the learning rate schedule depends on it"
            )
        # How often to log or save can change between sessions. Anything that
        # changes what the model sees or how it is updated cannot.
        # A setting the checkpoint does not record at all (it was saved by an
        # older version of this file) is not held against it.
        different = [
            name
            for name in wanted
            if name not in RESUMABLE_SETTINGS and name in saved and saved[name] != wanted[name]
        ]
        if different:
            raise ValueError(f"checkpoint was made with different settings: {', '.join(different)}")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.step = state["step"]
        torch.set_rng_state(state["torch_rng"])
        if state["cuda_rng"] is not None and self.device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])

    def log(self, record: dict[str, float]) -> None:
        if self.run_dir is None:
            return
        with (self.run_dir / "log.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    def run(self, stop_at: int | None = None, max_hours: float | None = None) -> None:
        """Train until the planned number of steps, ``stop_at`` or the time limit."""
        last_step = min(self.config.steps, stop_at or self.config.steps)
        started = time.perf_counter()
        window_loss, window_accuracy, window_tokens, window_steps = 0.0, 0.0, 0.0, 0
        window_started = started
        if self.step:
            print(f"resuming at step {self.step:,}")
        try:
            while self.step < last_step:
                metrics = self.train_step()
                if not math.isfinite(metrics["loss"]):
                    raise RuntimeError(f"loss is {metrics['loss']} at step {self.step}")
                window_loss += metrics["loss"]
                window_accuracy += metrics["masked_accuracy"]
                window_tokens += metrics["tokens"]
                window_steps += 1

                if self.step % self.config.log_every == 0:
                    now = time.perf_counter()
                    record = {
                        "step": self.step,
                        "loss": round(window_loss / window_steps, 4),
                        "masked_accuracy": round(window_accuracy / window_steps, 4),
                        "learning_rate": self.scheduler.get_last_lr()[0],
                        "tokens_per_second": round(window_tokens / (now - window_started)),
                        "hours": round((now - started) / 3600, 3),
                    }
                    if self.step % self.config.eval_every == 0:
                        record.update({k: round(v, 4) for k, v in self.evaluate().items()})
                    print(json.dumps(record))
                    self.log(record)
                    window_loss, window_accuracy, window_tokens, window_steps = 0.0, 0.0, 0.0, 0
                    window_started = time.perf_counter()

                if self.run_dir is not None and self.step % self.config.checkpoint_every == 0:
                    self.save(self.run_dir / "last.pt")
                if max_hours is not None and time.perf_counter() - started > max_hours * 3600:
                    print(f"time limit reached at step {self.step:,}")
                    break
        except KeyboardInterrupt:
            print(f"\nstopped by hand at step {self.step:,}")
        if self.run_dir is not None:
            self.save(self.run_dir / "last.pt")
            print(f"saved {self.run_dir / 'last.pt'} at step {self.step:,}")


def benchmark(corpus: Corpus, encoder_config: EncoderConfig, steps: int) -> None:
    """Time a few steps and say how many fit in a night."""
    trainer = Trainer(corpus, encoder_config, TrainConfig(steps=10**9), run_dir=None)
    print(f"device: {trainer.device}")
    for _ in range(10):
        trainer.train_step()
    if trainer.device.type == "cuda":
        torch.cuda.synchronize()
    started, tokens = time.perf_counter(), 0.0
    for _ in range(steps):
        tokens += trainer.train_step()["tokens"]
    if trainer.device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    per_second = steps / elapsed
    print(f"{tokens / elapsed:,.0f} tokens/s, {per_second:.2f} steps/s")
    for hours in (3.5, 9, 18, 24):
        print(f"  {hours:>4} hours is about {int(per_second * hours * 3600 * 0.95):,} steps")


def check_corpus_matches_tokenizer(corpus_bin: Path, tokenizer_sha256: str) -> None:
    """Refuse to train on token ids that a different tokenizer produced."""
    meta_file = meta_path(corpus_bin)
    if not meta_file.exists():
        raise SystemExit(
            f"{meta_file} is missing. Encode the corpus again with "
            "`python -m training.data encode` so it records which tokenizer made it."
        )
    encoded_with = json.loads(meta_file.read_text(encoding="utf-8"))["tokenizer_sha256"]
    if encoded_with != tokenizer_sha256:
        raise SystemExit(
            "The corpus was encoded with a different tokenizer file than the one given. "
            "Run `python -m training.data encode` again."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["benchmark", "train"])
    parser.add_argument("--corpus", type=Path, default=DATA_DIR / "corpus.bin")
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER_PATH)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/mlm"))
    parser.add_argument("--steps", type=int, default=TrainConfig.steps)
    parser.add_argument("--max-hours", type=float, default=None)
    parser.add_argument("--benchmark-steps", type=int, default=200)
    args = parser.parse_args()

    encoder_config = EncoderConfig(vocab_size=len(Tokenizer.load(args.tokenizer)))
    config = TrainConfig(steps=args.steps, tokenizer_sha256=file_sha256(args.tokenizer))
    check_corpus_matches_tokenizer(args.corpus, config.tokenizer_sha256)
    corpus = Corpus(args.corpus, encoder_config.max_length, config.seed)
    if args.command == "benchmark":
        benchmark(corpus, encoder_config, args.benchmark_steps)
    else:
        Trainer(corpus, encoder_config, config, args.run_dir).run(max_hours=args.max_hours)


if __name__ == "__main__":
    main()
