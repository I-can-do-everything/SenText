import numpy as np
import pytest

from sentext.quality import (
    BROKEN_ENCODING,
    DUPLICATE,
    EMPTY,
    HAS_EMAIL,
    HAS_PHONE,
    HAS_URL,
    NOT_LATIN_SCRIPT,
    SHORT,
    QualityChecker,
    flag_names,
    summarise,
)


def flags_of(text: str) -> int:
    return int(QualityChecker().check([text])[0])


@pytest.mark.parametrize("text", ["", "   ", "\n\t", "...", "!!!"])
def test_empty(text: str) -> None:
    assert flags_of(text) & EMPTY


def test_short_is_fewer_than_three_words() -> None:
    assert flags_of("ok") & SHORT
    assert flags_of("not good") & SHORT
    assert not flags_of("not very good") & SHORT
    assert not flags_of("") & SHORT


def test_only_later_copies_are_duplicates_and_case_and_spacing_do_not_matter() -> None:
    checker = QualityChecker()
    flags = checker.check(["Great product", "great   PRODUCT ", "Great products", ""])
    assert [bool(f & DUPLICATE) for f in flags] == [False, True, False, False]
    # The memory carries over to the next batch.
    assert checker.check(["GREAT PRODUCT"])[0] & DUPLICATE


def test_empty_rows_are_not_called_duplicates_of_each_other() -> None:
    flags = QualityChecker().check(["", "", "  "])
    assert not any(f & DUPLICATE for f in flags)


def test_broken_encoding() -> None:
    assert flags_of("caf� was lovely") & BROKEN_ENCODING
    assert not flags_of("café was lovely") & BROKEN_ENCODING


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The delivery was late again", False),
        ("Le café était très bon, merci", False),
        ("Доставка опоздала на два дня", True),
        ("配送が二日遅れました、残念です", True),
        ("بہت اچھا پروڈکٹ ہے", True),
        ("ok 👍", False),
        ("12345", False),
    ],
)
def test_not_latin_script(text: str, expected: bool) -> None:
    assert bool(flags_of(text) & NOT_LATIN_SCRIPT) is expected


@pytest.mark.parametrize(
    ("text", "flag", "expected"),
    [
        ("mail me at sara.khan+orders@example.co.uk please", HAS_EMAIL, True),
        ("rated 5 @ checkout", HAS_EMAIL, False),
        ("see https://example.com/track?id=9 for details", HAS_URL, True),
        ("see www.example.com", HAS_URL, True),
        ("the http protocol", HAS_URL, False),
        ("call +92 300 1234567 after 5", HAS_PHONE, True),
        ("call (021) 555-0182", HAS_PHONE, True),
        ("order 12345 arrived", HAS_PHONE, False),
        ("bought in 2023 for 1,299.00", HAS_PHONE, False),
        ("version 10.15.7 crashes", HAS_PHONE, False),
        ("ref 1234567890123456789", HAS_PHONE, False),
    ],
)
def test_patterns(text: str, flag: int, expected: bool) -> None:
    assert bool(flags_of(text) & flag) is expected


def test_a_row_can_have_several_problems() -> None:
    assert set(flag_names(flags_of("x@y.io www.y.io"))) == {"has_email", "has_url"}
    second_copy = QualityChecker().check(["Great product", "great product"])[1]
    assert set(flag_names(int(second_copy))) == {"short", "duplicate"}


def test_summary_counts_rows_per_problem() -> None:
    flags = QualityChecker().check(["", "ok", "ok", "a perfectly fine review"])
    counts = summarise(flags)
    assert counts["empty"] == 1 and counts["short"] == 2 and counts["duplicate"] == 1
    assert counts["has_email"] == 0
    assert flags.dtype == np.uint16
