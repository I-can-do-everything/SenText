"""Datasets: where they come from, and the pretraining corpus built from them.

Every dataset is pinned to an exact revision, so a rerun months from now reads
the same rows. Licences are the ones stated at the source; see DATA.md.

Usage:
    uv run python -m training.data check     # load a few rows of everything
    uv run python -m training.data corpus    # write data/corpus.txt
    uv run python -m training.data encode    # write data/corpus.bin from corpus.txt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import re
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sentext.bpe import SEP_ID, Tokenizer
from sentext.schema import EMOTIONS

DATA_DIR = Path("data")
TOKENIZER_PATH = Path("src/sentext/assets/models/tokenizer.json")


@dataclass(frozen=True)
class HubDataset:
    repo: str
    revision: str
    config: str | None = None


AMAZON = HubDataset("fancyzhx/amazon_polarity", "9d9c45c18f8c3cf1b23a3c27917b60cbf28f3289")
GO_EMOTIONS = HubDataset(
    "google-research-datasets/go_emotions",
    "add492243ff905527e67aeb8b80c082af02207c3",
    config="simplified",
)
# Evaluation only. Nothing is ever trained on these two.
SST2 = HubDataset("stanfordnlp/sst2", "8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb")
STSB = HubDataset("sentence-transformers/stsb", "ab7a5ac0e35aa22088bdcf23e7fd99b220e53308")


def load(dataset: HubDataset, split: str):
    from datasets import load_dataset

    return load_dataset(dataset.repo, dataset.config, split=split, revision=dataset.revision)


# The official groupings of the 27 GoEmotions labels, copied from
# goemotions/data/ekman_mapping.json and sentiment_mapping.json in the
# google-research repository. "neutral" is a 28th label that sits outside both.
EKMAN_GROUPS = {
    "anger": ["anger", "annoyance", "disapproval"],
    "disgust": ["disgust"],
    "fear": ["fear", "nervousness"],
    "joy": [
        "joy", "amusement", "approval", "excitement", "gratitude", "love",
        "optimism", "relief", "pride", "admiration", "desire", "caring",
    ],
    "sadness": ["sadness", "disappointment", "embarrassment", "grief", "remorse"],
    "surprise": ["surprise", "realization", "confusion", "curiosity"],
}  # fmt: skip
SENTIMENT_GROUPS = {
    "positive": [
        "amusement", "excitement", "joy", "love", "desire", "optimism",
        "caring", "pride", "admiration", "gratitude", "relief", "approval",
    ],
    "negative": [
        "fear", "nervousness", "remorse", "embarrassment", "disappointment",
        "sadness", "grief", "disgust", "anger", "annoyance", "disapproval",
    ],
    "ambiguous": ["realization", "surprise", "curiosity", "confusion"],
}  # fmt: skip
SENTIMENTS = ("negative", "neutral", "positive")


def sentiment_of(emotions: list[str]) -> str | None:
    """The single sentiment a set of GoEmotions labels points to, or None if unclear.

    A comment tagged only with positive emotions is positive, only "neutral"
    is neutral, and so on. Mixed or ambiguous ones give no clean label.
    """
    found = set()
    for emotion in emotions:
        if emotion == "neutral":
            found.add("neutral")
        for sentiment, members in SENTIMENT_GROUPS.items():
            if emotion in members:
                found.add(sentiment)
    if len(found) == 1 and "ambiguous" not in found:
        return found.pop()
    return None


def go_emotions_sentiment(split: str) -> tuple[list[str], list[int]]:
    """GoEmotions comments that have one clear sentiment, with it as an index into SENTIMENTS."""
    rows = load(GO_EMOTIONS, split)
    names = rows.features["labels"].feature.names
    texts: list[str] = []
    labels: list[int] = []
    for text, label_ids in zip(rows["text"], rows["labels"], strict=True):
        sentiment = sentiment_of([names[i] for i in label_ids])
        if sentiment is not None:
            texts.append(text)
            labels.append(SENTIMENTS.index(sentiment))
    return texts, labels


def go_emotions_emotions(split: str) -> tuple[list[str], np.ndarray]:
    """Every GoEmotions comment with a 0/1 flag for each of the seven emotion groups.

    A comment can carry several emotions at once, so this is a table of
    flags, not one label per comment. The column order is sentext.schema.EMOTIONS.
    """
    rows = load(GO_EMOTIONS, split)
    names = rows.features["labels"].feature.names
    group_of = {emotion: group for group, members in EKMAN_GROUPS.items() for emotion in members}
    group_of["neutral"] = "neutral"
    flags = np.zeros((len(rows), len(EMOTIONS)), dtype=np.int8)
    for index, label_ids in enumerate(rows["labels"]):
        for label_id in label_ids:
            flags[index, EMOTIONS.index(group_of[names[label_id]])] = 1
    return list(rows["text"]), flags


def in_calibration_split(text: str) -> bool:
    """One training text in twenty is set aside and never trained on.

    Confidence scores are tuned on these later. They cannot be tuned on the
    training data (the model is overconfident about what it has memorised)
    or on the validation data (already used to pick settings), so a third
    slice is carved out before any training starts. Using a hash of the
    text keeps the choice the same for every model and every run.
    """
    return fingerprint(text) % 20 == 0


def amazon_sample(split: str, count: int, seed: int = 0) -> tuple[list[str], list[int]]:
    """A fixed random sample of reviews. Label 0 is negative, 1 is positive."""
    rows = load(AMAZON, split)
    picked = np.sort(np.random.default_rng(seed).choice(len(rows), size=count, replace=False))
    sample = rows.select(picked)
    texts = [amazon_text(t, c) for t, c in zip(sample["title"], sample["content"], strict=True)]
    return texts, list(sample["label"])


_SPACES = re.compile(r"\s+")


def one_line(text: str) -> str:
    return _SPACES.sub(" ", text).strip()


def amazon_text(title: str, content: str) -> str:
    """A review as one piece of text: the title reads as its first sentence."""
    title, content = one_line(title), one_line(content)
    if not title:
        return content
    if title[-1] not in ".!?":
        title += "."
    return f"{title} {content}"


def fingerprint(text: str) -> int:
    """A 64 bit hash of the text with case and spacing ignored.

    Used to spot the same text twice without keeping millions of strings in
    memory. Two different texts colliding is possible but vanishingly rare.
    """
    key = one_line(text).lower().encode("utf-8")
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")


def held_out_texts() -> Iterator[str]:
    """Every text that a benchmark number will be computed on.

    None of these may appear in the pretraining corpus, or the model would
    have seen its own exam.
    """
    for split in ("validation", "test"):
        yield from load(GO_EMOTIONS, split)["text"]
    for row in load(AMAZON, "test"):
        yield amazon_text(row["title"], row["content"])
    yield from load(SST2, "validation")["sentence"]
    for split in ("validation", "test"):
        rows = load(STSB, split)
        yield from rows["sentence1"]
        yield from rows["sentence2"]


def corpus_texts(max_reviews: int | None) -> Iterator[str]:
    """Unlabelled text for pretraining: training splits only."""
    yield from load(GO_EMOTIONS, "train")["text"]
    reviews = load(AMAZON, "train")
    if max_reviews is not None:
        reviews = reviews.select(range(min(max_reviews, len(reviews))))
    for batch in reviews.iter(batch_size=2000):
        for title, content in zip(batch["title"], batch["content"], strict=True):
            yield amazon_text(title, content)


def filter_corpus(texts: Iterable[str], blocked: set[int], min_chars: int = 10) -> Iterator[str]:
    """Drop held out texts, exact repeats and near empty lines."""
    seen: set[int] = set()
    for text in texts:
        text = one_line(text)
        if len(text) < min_chars:
            continue
        key = fingerprint(text)
        if key in blocked or key in seen:
            continue
        seen.add(key)
        yield text


def build_corpus(out: Path, max_reviews: int | None) -> None:
    started = time.perf_counter()
    blocked = {fingerprint(text) for text in held_out_texts()}
    print(f"{len(blocked):,} held out texts to keep out of the corpus")
    out.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with out.open("w", encoding="utf-8") as handle:
        for text in filter_corpus(corpus_texts(max_reviews), blocked):
            handle.write(text + "\n")
            kept += 1
    size_mb = out.stat().st_size / 1e6
    print(f"wrote {kept:,} documents, {size_mb:,.0f} MB, {time.perf_counter() - started:.0f}s")


_worker_tokenizer: Tokenizer | None = None


def _start_worker(tokenizer_path: str) -> None:
    global _worker_tokenizer
    _worker_tokenizer = Tokenizer.load(tokenizer_path)


def _encode_lines(lines: list[str]) -> tuple[np.ndarray, np.ndarray]:
    assert _worker_tokenizer is not None
    ids: list[int] = []
    lengths: list[int] = []
    for line in lines:
        before = len(ids)
        ids.extend(_worker_tokenizer.encode(line, add_special_tokens=False))
        if len(ids) == before:
            continue
        # Each document ends with [SEP], so a window cut from the stream
        # still shows the model where one text stops and the next starts.
        ids.append(SEP_ID)
        lengths.append(len(ids) - before)
    return np.asarray(ids, dtype=np.uint16), np.asarray(lengths, dtype=np.int64)


def _chunks(path: Path, size: int) -> Iterator[list[str]]:
    chunk: list[str] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            chunk.append(line)
            if len(chunk) == size:
                yield chunk
                chunk = []
    if chunk:
        yield chunk


def encode_corpus(corpus: Path, tokenizer_path: Path, out: Path, workers: int) -> None:
    """Tokenize the corpus into one flat array of ids on disk.

    Writes ``out`` (uint16 token ids, every document followed by [SEP]) and
    ``out`` with an ``.offsets.npy`` suffix (where each document starts, plus
    one final entry for the end). uint16 is enough because the vocabulary has
    fewer than 65,536 tokens.
    """
    if len(Tokenizer.load(tokenizer_path)) > np.iinfo(np.uint16).max:
        raise ValueError("vocabulary too large for uint16 token ids")
    started = time.perf_counter()
    total = 0
    lengths: list[np.ndarray] = []
    # "spawn" starts each worker as a fresh process on every system. macOS
    # does that anyway; asking for it on Linux too keeps the two the same.
    context = multiprocessing.get_context("spawn")
    with (
        context.Pool(workers, _start_worker, (str(tokenizer_path),)) as pool,
        out.open("wb") as handle,
    ):
        for ids, doc_lengths in pool.imap(_encode_lines, _chunks(corpus, 5000)):
            ids.tofile(handle)
            lengths.append(doc_lengths)
            total += len(ids)
    offsets = np.concatenate([[0], np.cumsum(np.concatenate(lengths))])
    np.save(offsets_path(out), offsets)
    # Token ids only mean something together with the tokenizer that made
    # them, so its hash is written next to the corpus and checked before training.
    meta = {
        "tokenizer_sha256": file_sha256(tokenizer_path),
        "tokens": total,
        "documents": len(offsets) - 1,
    }
    meta_path(out).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    elapsed = time.perf_counter() - started
    print(
        f"wrote {total:,} tokens in {len(offsets) - 1:,} documents "
        f"({total / elapsed / 1e6:.2f}M tokens/s, {elapsed:.0f}s)"
    )


def offsets_path(corpus_bin: Path) -> Path:
    return corpus_bin.with_suffix(".offsets.npy")


def meta_path(corpus_bin: Path) -> Path:
    return corpus_bin.with_suffix(".meta.json")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check() -> None:
    """Load every dataset and print its size and one row. Run this first on a new machine."""
    for dataset, split in [
        (AMAZON, "train"),
        (AMAZON, "test"),
        (GO_EMOTIONS, "train"),
        (GO_EMOTIONS, "validation"),
        (GO_EMOTIONS, "test"),
        (SST2, "validation"),
        (STSB, "validation"),
        (STSB, "test"),
    ]:
        rows = load(dataset, split)
        first = {key: str(value)[:60] for key, value in rows[0].items()}
        print(f"{dataset.repo} [{split}] {len(rows):,} rows  {first}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    corpus = commands.add_parser("corpus")
    corpus.add_argument("--out", type=Path, default=DATA_DIR / "corpus.txt")
    corpus.add_argument("--max-reviews", type=int, default=None)
    encode = commands.add_parser("encode")
    encode.add_argument("--corpus", type=Path, default=DATA_DIR / "corpus.txt")
    encode.add_argument("--tokenizer", type=Path, default=TOKENIZER_PATH)
    encode.add_argument("--out", type=Path, default=DATA_DIR / "corpus.bin")
    encode.add_argument("--workers", type=int, default=max(1, multiprocessing.cpu_count() - 1))
    args = parser.parse_args()

    if args.command == "check":
        check()
    elif args.command == "corpus":
        build_corpus(args.out, args.max_reviews)
    else:
        encode_corpus(args.corpus, args.tokenizer, args.out, args.workers)


if __name__ == "__main__":
    main()
