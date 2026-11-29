"""TF-IDF features and linear models over them, in plain numpy.

A text becomes a long, mostly empty vector with one slot per known word or
word pair. The value in a slot says how characteristic that term is of the
text: high if the text uses it and few other texts do. A linear model then
scores the text as a weighted sum of those values.

The same code builds the features when the baseline models are trained and
when they are used, so the two cannot drift apart.
"""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sentext.bpe import split_words

# Punctuation that changes how a sentence reads. Everything else that is not
# a word (commas, quotes, brackets) is dropped.
_KEPT_PUNCTUATION = {"!", "?"}


def terms(text: str) -> list[str]:
    """The words of a text, then each pair of neighbouring words.

    Pairs let a linear model tell "not good" from "good", which single
    words cannot.
    """
    words = [w for w in split_words(text) if w[0].isalnum() or w in _KEPT_PUNCTUATION]
    return [*words, *(f"{a} {b}" for a, b in itertools.pairwise(words))]


@dataclass
class Sparse:
    """A batch of sparse rows in the usual compressed layout.

    Row i owns the entries from ``starts[i]`` up to ``starts[i + 1]``:
    ``columns`` says which slots are filled and ``values`` with what.
    """

    starts: np.ndarray  # int64 (rows + 1,)
    columns: np.ndarray  # int32 (entries,)
    values: np.ndarray  # float32 (entries,)
    width: int

    def __len__(self) -> int:
        return len(self.starts) - 1


class Featurizer:
    """Turns texts into TF-IDF rows, given a fixed vocabulary and its IDF weights."""

    def __init__(self, vocabulary: Sequence[str], idf: np.ndarray) -> None:
        if len(vocabulary) != len(idf):
            raise ValueError("vocabulary and idf have different lengths")
        self.vocabulary = list(vocabulary)
        self.idf = np.asarray(idf, dtype=np.float32)
        self._index = {term: i for i, term in enumerate(self.vocabulary)}

    def transform(self, texts: Sequence[str]) -> Sparse:
        starts = [0]
        columns: list[int] = []
        values: list[float] = []
        for text in texts:
            counts = Counter(i for term in terms(text) if (i := self._index.get(term)) is not None)
            if counts:
                indices = np.fromiter(counts.keys(), dtype=np.int32, count=len(counts))
                tf = np.fromiter(counts.values(), dtype=np.float32, count=len(counts))
                # 1 + log(count): the tenth "great" in a review adds much
                # less than the first.
                weights = (1.0 + np.log(tf)) * self.idf[indices]
                # Unit length, so a long review does not outweigh a short one.
                weights /= np.linalg.norm(weights)
                order = np.argsort(indices)
                columns.extend(indices[order].tolist())
                values.extend(weights[order].tolist())
            starts.append(len(columns))
        return Sparse(
            np.asarray(starts, dtype=np.int64),
            np.asarray(columns, dtype=np.int32),
            np.asarray(values, dtype=np.float32),
            len(self.vocabulary),
        )

    def save(self, vocabulary_path: Path) -> None:
        """One term per line; the line number is the slot. Readable, and it diffs."""
        vocabulary_path.write_text("\n".join(self.vocabulary) + "\n", encoding="utf-8")

    @staticmethod
    def load_vocabulary(vocabulary_path: Path) -> list[str]:
        return vocabulary_path.read_text(encoding="utf-8").split("\n")[:-1]


def project(rows: Sparse, weights: np.ndarray) -> np.ndarray:
    """Multiply sparse rows by a dense matrix. weights: (width, k). Returns (rows, k).

    Each row's result is the sum of the weight rows for its filled slots,
    scaled by the values. This is the whole of a linear model's forward pass.
    """
    out = np.zeros((len(rows), weights.shape[1]), dtype=np.float32)
    if len(rows.columns) == 0:
        return out
    contributions = weights[rows.columns].astype(np.float32) * rows.values[:, None]
    filled = np.flatnonzero(np.diff(rows.starts))
    # reduceat sums each stretch between consecutive starts. It misbehaves on
    # empty stretches, so only the rows that have entries are passed to it.
    out[filled] = np.add.reduceat(contributions, rows.starts[filled], axis=0)
    return out


def document_frequencies(texts: Sequence[str]) -> Counter[str]:
    """In how many texts each term appears at least once."""
    counts: Counter[str] = Counter()
    for text in texts:
        counts.update(set(terms(text)))
    return counts


def fit_featurizer(texts: Sequence[str], max_features: int, min_documents: int = 3) -> Featurizer:
    """Choose the vocabulary and IDF weights from a set of training texts."""
    frequencies = document_frequencies(texts)
    kept = [(term, n) for term, n in frequencies.items() if n >= min_documents]
    # Most common first, ties broken alphabetically so the result is stable.
    kept.sort(key=lambda item: (-item[1], item[0]))
    kept = kept[:max_features]
    vocabulary = sorted(term for term, _ in kept)
    in_documents = dict(kept)
    counts = np.array([in_documents[term] for term in vocabulary], dtype=np.float64)
    # Rare terms get a large weight, terms found everywhere a weight near 1.
    idf = np.log((1 + len(texts)) / (1 + counts)) + 1.0
    return Featurizer(vocabulary, idf.astype(np.float32))
