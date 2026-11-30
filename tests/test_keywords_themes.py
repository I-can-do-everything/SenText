import numpy as np

from sentext.keywords import KeywordTotals, content_terms, row_keywords
from sentext.tfidf import fit_featurizer
from sentext.themes import (
    NO_THEME,
    assign,
    assign_sparse,
    choose_k,
    closest_rows,
    keep_columns,
    kmeans,
    kmeans_sparse,
    stack,
    take_rows,
    theme_terms,
)

BATTERY = [
    "The battery life is terrible, it will not hold a charge.",
    "Battery life is poor and the charger stopped working.",
    "Charging is slow and the battery life gets worse every week.",
    "The battery drains overnight even when the phone is off.",
]
DELIVERY = [
    "Delivery was late and the box arrived damaged.",
    "The courier left the parcel outside, delivery was two days late.",
    "Late delivery again, and the box was crushed.",
    "Parcel arrived damaged after a very late delivery.",
]
TEXTS = [*BATTERY, *DELIVERY]


def fitted():
    featurizer = fit_featurizer(TEXTS, max_features=500, min_documents=1)
    return featurizer, featurizer.transform(TEXTS), content_terms(featurizer.vocabulary)


def test_content_terms_drop_stopwords_punctuation_and_keep_negation() -> None:
    vocabulary = [
        "the",
        "battery",
        "battery life",
        "of the",
        "great !",
        "not working",
        "is",
        "ok",
        "2023",
    ]
    assert content_terms(vocabulary).tolist() == [
        False, True, True, False, False, True, False, False, False,
    ]  # fmt: skip


def test_row_keywords_are_content_terms_without_overlap() -> None:
    featurizer, rows, allowed = fitted()
    keywords = row_keywords(rows, featurizer.vocabulary, allowed, top=3)
    assert len(keywords) == len(TEXTS)
    first = keywords[0]
    assert 1 <= len(first) <= 3
    assert all(word not in {"the", "is", "it"} for term in first for word in term.split())
    for term in first:
        for other in first:
            assert term == other or term not in other.split(" ")


def test_row_keywords_of_an_empty_row() -> None:
    featurizer, _, allowed = fitted()
    assert row_keywords(featurizer.transform([""]), featurizer.vocabulary, allowed) == [[]]


def test_keyword_totals_across_batches() -> None:
    featurizer, _, allowed = fitted()
    totals = KeywordTotals(featurizer.vocabulary, allowed)
    totals.add(featurizer.transform(BATTERY))
    totals.add(featurizer.transform(DELIVERY))
    top = dict(totals.top(30))
    assert top["battery life"] == 3
    assert top["delivery"] == 4
    assert "the" not in top


def two_clumps(rng: np.random.Generator, each: int = 60) -> np.ndarray:
    a = rng.normal([1, 0, 0], 0.1, size=(each, 3))
    b = rng.normal([0, 1, 0], 0.1, size=(each, 3))
    vectors = np.concatenate([a, b]).astype(np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def test_kmeans_separates_two_obvious_clumps() -> None:
    vectors = two_clumps(np.random.default_rng(0))
    centres = kmeans(vectors, k=2, seed=0)
    labels = assign(vectors, centres)
    assert len(set(labels[:60])) == 1 and len(set(labels[60:])) == 1
    assert labels[0] != labels[-1]
    assert np.allclose(np.linalg.norm(centres, axis=1), 1.0, atol=1e-5)


def test_kmeans_is_repeatable_and_copes_with_more_centres_than_rows() -> None:
    vectors = two_clumps(np.random.default_rng(1))
    assert np.array_equal(kmeans(vectors, 3, seed=5), kmeans(vectors, 3, seed=5))
    assert len(kmeans(vectors[:2], k=5)) == 2


def test_rows_with_no_vector_get_no_theme() -> None:
    vectors = two_clumps(np.random.default_rng(0))
    vectors[3] = 0
    assert assign(vectors, kmeans(vectors, 2))[3] == NO_THEME


def test_choose_k_grows_slowly() -> None:
    assert choose_k(10) == 2
    assert choose_k(200) == 5
    assert choose_k(5_000) == 9
    assert choose_k(1_000_000) == 10


def test_themes_are_named_by_what_sets_them_apart() -> None:
    featurizer, rows, allowed = fitted()
    labels = np.array([0] * 4 + [1] * 4, dtype=np.int16)
    terms = theme_terms(rows, labels, 2, featurizer.vocabulary, allowed, top=4)
    assert any("battery" in term for term in terms[0])
    assert any("delivery" in term or "late" in term for term in terms[1])
    assert not any("battery" in term for term in terms[1])


def test_theme_terms_ignore_rows_without_a_theme() -> None:
    featurizer, rows, allowed = fitted()
    labels = np.array([0, 0, 0, NO_THEME, 1, 1, 1, 1], dtype=np.int16)
    terms = theme_terms(rows, labels, 2, featurizer.vocabulary, allowed)
    assert len(terms) == 2 and all(terms)


def test_closest_rows_are_the_most_typical_members() -> None:
    vectors = two_clumps(np.random.default_rng(0))
    centres = kmeans(vectors, 2, seed=0)
    labels = assign(vectors, centres)
    examples = closest_rows(vectors, labels, centres, top=3)
    for theme, rows in enumerate(examples):
        assert len(rows) == 3
        assert all(labels[row] == theme for row in rows)


def test_keep_columns_drops_entries_and_restores_unit_length() -> None:
    featurizer, rows, allowed = fitted()
    kept = keep_columns(rows, allowed)
    assert len(kept) == len(rows) and kept.width == rows.width
    assert allowed[kept.columns].all()
    for index in range(len(kept)):
        values = kept.values[kept.starts[index] : kept.starts[index + 1]]
        assert np.isclose(np.linalg.norm(values), 1.0, atol=1e-5)
    nothing = keep_columns(featurizer.transform(["the of and", "battery"]), allowed)
    assert nothing.starts.tolist() == [0, 0, 1]


def test_stack_and_take_rows_round_trip() -> None:
    featurizer, rows, _ = fitted()
    halves = stack([featurizer.transform(TEXTS[:3]), featurizer.transform(TEXTS[3:])])
    assert np.array_equal(halves.starts, rows.starts)
    assert np.array_equal(halves.columns, rows.columns)
    picked = take_rows(rows, np.array([5, 0]))
    assert np.array_equal(picked.columns, featurizer.transform([TEXTS[5], TEXTS[0]]).columns)
    assert len(take_rows(rows, np.array([], dtype=np.int64))) == 0


def test_sparse_kmeans_separates_two_topics() -> None:
    _, rows, allowed = fitted()
    content = keep_columns(rows, allowed)
    centres = kmeans_sparse(content, k=2, seed=0)
    labels, closeness = assign_sparse(content, centres)
    assert len(set(labels[:4])) == 1 and len(set(labels[4:])) == 1 and labels[0] != labels[4]
    assert ((closeness > 0) & (closeness <= 1.0001)).all()
    assert np.array_equal(kmeans_sparse(content, 2, seed=3), kmeans_sparse(content, 2, seed=3))


def test_rows_with_no_content_words_get_no_theme() -> None:
    featurizer, _, allowed = fitted()
    content = keep_columns(featurizer.transform([*TEXTS, "the of and"]), allowed)
    labels, _ = assign_sparse(content, kmeans_sparse(content, 2))
    assert labels[-1] == NO_THEME
