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

from sentext.tfidf import Sparse, project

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


def keep_columns(rows: Sparse, allowed: np.ndarray) -> Sparse:
    """Drop every entry whose column is not allowed, and bring the rows back to unit length.

    Used to cluster on content words only. With "the" and "was" left in,
    rows group by how they are written more than by what they are about.
    """
    keep = allowed[rows.columns]
    row_of_entry = np.repeat(np.arange(len(rows)), np.diff(rows.starts))[keep]
    values = rows.values[keep].astype(np.float32)
    squares = np.bincount(row_of_entry, weights=values**2, minlength=len(rows))
    values = values / np.sqrt(squares[row_of_entry])
    starts = np.concatenate([[0], np.cumsum(np.bincount(row_of_entry, minlength=len(rows)))])
    return Sparse(
        starts.astype(np.int64), rows.columns[keep], values.astype(np.float32), rows.width
    )


def stack(parts: list[Sparse]) -> Sparse:
    """Join batches of sparse rows into one."""
    starts = [np.zeros(1, dtype=np.int64)]
    offset = 0
    for part in parts:
        starts.append(part.starts[1:] + offset)
        offset += int(part.starts[-1])
    return Sparse(
        np.concatenate(starts),
        np.concatenate([part.columns for part in parts]),
        np.concatenate([part.values for part in parts]),
        parts[0].width,
    )


def take_rows(rows: Sparse, indices: np.ndarray) -> Sparse:
    lengths = np.diff(rows.starts)[indices]
    entries = np.concatenate(
        [np.arange(rows.starts[i], rows.starts[i + 1]) for i in indices]
        or [np.zeros(0, dtype=np.int64)]
    ).astype(np.int64)
    starts = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    return Sparse(starts, rows.columns[entries], rows.values[entries], rows.width)


def _mean_rows(rows: Sparse, labels: np.ndarray, k: int) -> np.ndarray:
    """The average row of each group, as dense unit vectors. (k, width)."""
    totals = np.zeros((k, rows.width), dtype=np.float32)
    row_of_entry = np.repeat(np.arange(len(rows)), np.diff(rows.starts))
    np.add.at(totals, (labels[row_of_entry], rows.columns), rows.values)
    return _unit(totals)


def kmeans_sparse(
    rows: Sparse, k: int, seed: int = 0, iterations: int = 30, restarts: int = 8
) -> np.ndarray:
    """k-means for sparse unit length rows. Returns the centres as dense rows, (k, width).

    The same procedure as ``kmeans``. The rows stay sparse; only the k
    centres are dense, which is small even with a 30,000 term vocabulary.

    k-means only ever improves on where it started, so a poor start gives a
    poor answer (two topics sharing a centre, one topic split in two). It
    is run from several starts and the tightest result is kept: the one
    where rows are on average closest to their own centre.
    """
    best_centres, best_fit = None, -np.inf
    for attempt in range(restarts):
        centres = _kmeans_sparse_once(rows, k, np.random.default_rng([seed, attempt]), iterations)
        fit = float(project(rows, centres.T).max(axis=1).mean())
        if fit > best_fit:
            best_centres, best_fit = centres, fit
    assert best_centres is not None
    return best_centres


def _kmeans_sparse_once(
    rows: Sparse, k: int, rng: np.random.Generator, iterations: int
) -> np.ndarray:
    k = min(k, len(rows))

    def dense_row(index: int) -> np.ndarray:
        row = np.zeros(rows.width, dtype=np.float32)
        span = slice(rows.starts[index], rows.starts[index + 1])
        row[rows.columns[span]] = rows.values[span]
        return row

    centres = [dense_row(int(rng.integers(len(rows))))]
    best = project(rows, centres[0][:, None])[:, 0]
    for _ in range(k - 1):
        distance = np.clip(1.0 - best, 0.0, None) ** 2
        total = float(distance.sum())
        pick = rng.integers(len(rows)) if total <= 0 else rng.choice(len(rows), p=distance / total)
        centres.append(dense_row(int(pick)))
        best = np.maximum(best, project(rows, centres[-1][:, None])[:, 0])
    centre_matrix = np.stack(centres)

    labels = np.full(len(rows), -1)
    for _ in range(iterations):
        similarity = project(rows, centre_matrix.T)
        new_labels = similarity.argmax(axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        centre_matrix = _mean_rows(rows, labels, k)
        for index in np.flatnonzero(np.bincount(labels, minlength=k) == 0):
            centre_matrix[index] = dense_row(int(similarity.max(axis=1).argmin()))
    return centre_matrix


def assign_sparse(rows: Sparse, centres: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The nearest centre for each row and how close it is. Empty rows get NO_THEME."""
    similarity = project(rows, centres.T)
    labels = similarity.argmax(axis=1).astype(np.int16)
    labels[np.diff(rows.starts) == 0] = NO_THEME
    return labels, similarity.max(axis=1)
