"""Themes: grouping rows that are about the same thing.

Each row is a vector, and rows about similar things point in similar
directions. k-means finds k directions (centres) such that every row is close
to one of them. Each group is then named by the terms that are common inside
it and uncommon elsewhere.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from sentext.tfidf import Sparse

NO_THEME = -1


def choose_k(rows: int) -> int:
    """A sensible number of themes when none is asked for: more rows, a few more themes."""
    if rows < 20:
        return 2
    return int(np.clip(round(np.log2(rows)) - 3, 3, 10))


def _unit(vectors: np.ndarray) -> np.ndarray:
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(lengths, 1e-9)  # type: ignore[no-any-return]


def kmeans(vectors: np.ndarray, k: int, seed: int = 0, iterations: int = 30) -> np.ndarray:
    """Find k centres for unit length vectors. Returns the centres, (k, d), unit length.

    Closeness is the dot product, which for unit vectors is the cosine of
    the angle between them.
    """
    rng = np.random.default_rng(seed)
    vectors = vectors.astype(np.float32)
    k = min(k, len(vectors))

    # k-means++ start: pick the first centre at random, then each next one
    # with a preference for rows far from every centre chosen so far. A
    # plain random start often puts two centres in the same clump.
    centres = [vectors[rng.integers(len(vectors))]]
    for _ in range(k - 1):
        distance = 1.0 - np.max(vectors @ np.stack(centres).T, axis=1)
        distance = np.clip(distance, 0.0, None) ** 2
        total = float(distance.sum())
        if total <= 0:
            centres.append(vectors[rng.integers(len(vectors))])
        else:
            centres.append(vectors[rng.choice(len(vectors), p=distance / total)])
    centre_matrix = np.stack(centres)

    labels = np.full(len(vectors), -1)
    for _ in range(iterations):
        similarity = vectors @ centre_matrix.T
        new_labels = similarity.argmax(axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for index in range(k):
            members = vectors[labels == index]
            if len(members):
                centre_matrix[index] = members.mean(axis=0)
            else:
                # A centre nobody chose is moved to the row that fits its
                # current centre worst.
                centre_matrix[index] = vectors[similarity.max(axis=1).argmin()]
        centre_matrix = _unit(centre_matrix)
    return centre_matrix


def assign(vectors: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """The nearest centre for each row. Rows with an all zero vector get NO_THEME."""
    labels = (vectors.astype(np.float32) @ centres.T).argmax(axis=1).astype(np.int16)
    labels[~vectors.any(axis=1)] = NO_THEME
    return labels  # type: ignore[no-any-return]


@dataclass
class Theme:
    id: int
    rows: int
    share: float
    terms: list[str]
    examples: list[str]


def theme_terms(
    rows: Sparse,
    labels: np.ndarray,
    k: int,
    vocabulary: Sequence[str],
    allowed: np.ndarray,
    top: int = 5,
) -> list[list[str]]:
    """For each theme, the terms that are heavier inside it than in the file as a whole."""
    totals = np.zeros((k + 1, rows.width), dtype=np.float64)
    row_of_entry = np.repeat(np.arange(len(rows)), np.diff(rows.starts))
    # Rows with no theme are counted in an extra last row, which is ignored.
    np.add.at(totals, (labels[row_of_entry], rows.columns), rows.values)
    sizes = np.bincount(labels[labels >= 0], minlength=k).astype(np.float64)
    overall = totals[:k].sum(axis=0) / max(1.0, sizes.sum())
    result: list[list[str]] = []
    for index in range(k):
        lift = totals[index] / max(1.0, sizes[index]) - overall
        lift[~allowed] = -np.inf
        chosen: list[str] = []
        for column in np.argsort(-lift, kind="stable"):
            if lift[column] <= 0 or len(chosen) == top:
                break
            term = vocabulary[column]
            if any(term in other.split(" ") or other in term.split(" ") for other in chosen):
                continue
            chosen.append(term)
        result.append(chosen)
    return result


def closest_rows(
    vectors: np.ndarray, labels: np.ndarray, centres: np.ndarray, top: int = 3
) -> list[list[int]]:
    """For each theme, the rows nearest its centre: the most typical examples."""
    result: list[list[int]] = []
    for index in range(len(centres)):
        members = np.flatnonzero(labels == index)
        similarity = vectors[members].astype(np.float32) @ centres[index]
        result.append(members[np.argsort(-similarity, kind="stable")[:top]].tolist())
    return result
