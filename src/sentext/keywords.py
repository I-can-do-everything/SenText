"""Keywords: the terms that are most characteristic of a row, and of the whole file."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from sentext.tfidf import Sparse

# Words that carry grammar, not content. "not" and "no" are left out on
# purpose: "not working" is exactly the kind of phrase a keyword list is for.
STOPWORDS = frozenset(
    """
    a about above after again all also am an and any are as at be because been before being
    below between both but by can could did do does doing down during each few for from further
    had has have having he her here hers him his how i if in into is it its itself just me more
    most my myself of off on once only or other our ours out over own same she should so some
    such than that the their theirs them then there these they this those through to too under
    until up very was we were what when where which while who whom why will with would you your
    yours ve ll re s t d m got get one really much many even still well
    """.split()  # noqa: SIM905
)


def content_terms(vocabulary: Sequence[str]) -> np.ndarray:
    """Which vocabulary entries are worth showing as a keyword. One True or False per term.

    A single word qualifies if it is not a stopword, has a letter in it and
    is longer than two characters. A pair qualifies if neither word is a
    stopword or punctuation: "battery life" yes, "of the" and "great !" no.
    """

    def good(word: str) -> bool:
        return word not in STOPWORDS and len(word) > 2 and any(c.isalpha() for c in word)

    return np.array([all(good(word) for word in term.split(" ")) for term in vocabulary])


def row_keywords(
    rows: Sparse, vocabulary: Sequence[str], allowed: np.ndarray, top: int = 3
) -> list[list[str]]:
    """The highest weighted content terms of each row, best first."""
    result: list[list[str]] = []
    for index in range(len(rows)):
        span = slice(rows.starts[index], rows.starts[index + 1])
        columns, values = rows.columns[span], rows.values[span]
        keep = allowed[columns]
        columns, values = columns[keep], values[keep]
        chosen: list[str] = []
        for position in np.argsort(-values, kind="stable"):
            term = vocabulary[columns[position]]
            # Skip "battery" once "battery life" is in, and the other way round.
            if any(term in other.split(" ") or other in term.split(" ") for other in chosen):
                continue
            chosen.append(term)
            if len(chosen) == top:
                break
        result.append(chosen)
    return result


class KeywordTotals:
    """Adds up term weights over every batch, for the keywords of the whole file."""

    def __init__(self, vocabulary: Sequence[str], allowed: np.ndarray) -> None:
        self.vocabulary = vocabulary
        self.allowed = allowed
        self.weight = np.zeros(len(vocabulary), dtype=np.float64)
        self.rows = np.zeros(len(vocabulary), dtype=np.int64)

    def add(self, rows: Sparse) -> None:
        np.add.at(self.weight, rows.columns, rows.values)
        np.add.at(self.rows, rows.columns, 1)

    def top(self, count: int = 20) -> list[tuple[str, int]]:
        """The heaviest content terms and how many rows each appears in."""
        weight = np.where(self.allowed, self.weight, 0.0)
        order = np.argsort(-weight, kind="stable")[:count]
        return [(self.vocabulary[i], int(self.rows[i])) for i in order if weight[i] > 0]
