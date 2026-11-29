from pathlib import Path

import numpy as np

from sentext.tfidf import Featurizer, Sparse, fit_featurizer, project, terms

TEXTS = [
    "The battery is great, really great!",
    "The battery is not great.",
    "Screen cracked after a week?",
    "Great screen, great battery.",
    "",
]


def dense(rows: Sparse) -> np.ndarray:
    out = np.zeros((len(rows), rows.width), dtype=np.float32)
    for i in range(len(rows)):
        span = slice(rows.starts[i], rows.starts[i + 1])
        out[i, rows.columns[span]] = rows.values[span]
    return out


def test_terms_are_words_then_neighbouring_pairs() -> None:
    assert terms("Not good, at all!") == [
        "not", "good", "at", "all", "!",
        "not good", "good at", "at all", "all !",
    ]  # fmt: skip
    assert terms("") == []


def test_fit_keeps_terms_seen_in_enough_documents() -> None:
    featurizer = fit_featurizer(TEXTS, max_features=100, min_documents=2)
    assert "battery" in featurizer.vocabulary and "great" in featurizer.vocabulary
    assert "cracked" not in featurizer.vocabulary
    assert featurizer.vocabulary == sorted(featurizer.vocabulary)
    limited = fit_featurizer(TEXTS, max_features=3, min_documents=1)
    assert len(limited.vocabulary) == 3


def test_rare_terms_weigh_more_than_common_ones() -> None:
    featurizer = fit_featurizer(TEXTS, max_features=100, min_documents=1)
    idf = dict(zip(featurizer.vocabulary, featurizer.idf, strict=True))
    assert idf["cracked"] > idf["screen"] > idf["great"]


def test_rows_have_unit_length_and_empty_text_gives_an_empty_row() -> None:
    featurizer = fit_featurizer(TEXTS, max_features=100, min_documents=1)
    rows = featurizer.transform(TEXTS)
    matrix = dense(rows)
    assert np.allclose(np.linalg.norm(matrix[:4], axis=1), 1.0, atol=1e-5)
    assert not matrix[4].any()
    assert rows.starts[5] == rows.starts[4]


def test_repeating_a_word_adds_less_each_time() -> None:
    featurizer = Featurizer(["great", "ok"], np.ones(2, dtype=np.float32))
    once = dense(featurizer.transform(["great ok"]))[0]
    thrice = dense(featurizer.transform(["great great great ok"]))[0]
    assert np.isclose(once[0], once[1])
    ratio = thrice[0] / thrice[1]
    assert np.isclose(ratio, 1 + np.log(3), atol=1e-5)


def test_unknown_words_are_ignored() -> None:
    featurizer = Featurizer(["great"], np.ones(1, dtype=np.float32))
    assert len(featurizer.transform(["nothing known here"]).columns) == 0


def test_project_matches_a_dense_multiplication() -> None:
    featurizer = fit_featurizer(TEXTS, max_features=100, min_documents=1)
    rows = featurizer.transform(["", *TEXTS, "", "zzz unknown", "great"])
    weights = np.random.default_rng(0).normal(size=(rows.width, 5)).astype(np.float32)
    assert np.allclose(project(rows, weights), dense(rows) @ weights, atol=1e-5)


def test_project_with_nothing_but_empty_rows() -> None:
    featurizer = Featurizer(["great"], np.ones(1, dtype=np.float32))
    rows = featurizer.transform(["", ""])
    assert project(rows, np.ones((1, 3), dtype=np.float32)).shape == (2, 3)


def test_vocabulary_round_trip(tmp_path: Path) -> None:
    featurizer = fit_featurizer(TEXTS, max_features=100, min_documents=1)
    path = tmp_path / "vocab.txt"
    featurizer.save(path)
    assert Featurizer.load_vocabulary(path) == featurizer.vocabulary
