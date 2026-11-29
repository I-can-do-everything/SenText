"""Data quality checks: the problems in a text column that have nothing to do with meaning.

Every check is a simple rule. None of them is a model, so they give the same
answer every time and can be read in a minute.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

import numpy as np

# One bit per problem, so a row can carry several at once in a single number.
EMPTY = 1
SHORT = 2
DUPLICATE = 4
BROKEN_ENCODING = 8
NOT_LATIN_SCRIPT = 16
HAS_EMAIL = 32
HAS_URL = 64
HAS_PHONE = 128

FLAG_NAMES = {
    EMPTY: "empty",
    SHORT: "short",
    DUPLICATE: "duplicate",
    BROKEN_ENCODING: "broken_encoding",
    NOT_LATIN_SCRIPT: "not_latin_script",
    HAS_EMAIL: "has_email",
    HAS_URL: "has_url",
    HAS_PHONE: "has_phone",
}

SHORT_WORDS = 3

_SPACES = re.compile(r"\s+")
_WORD = re.compile(r"\w+")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
# A run of digits with the separators people put in phone numbers. Whether it
# has enough digits to be one is checked afterwards.
_PHONE_SHAPE = re.compile(r"(?<![\w.])\+?\d[\d\s().-]{6,18}\d(?!\w)")


def _looks_like_a_phone_number(text: str) -> bool:
    for match in _PHONE_SHAPE.finditer(text):
        digits = sum(char.isdigit() for char in match.group())
        if 8 <= digits <= 15:
            return True
    return False


def _mostly_not_latin(text: str) -> bool:
    """True when most of the letters are from a script other than Latin.

    The models here were trained on English only. This does not detect the
    language (French passes), it catches text they certainly cannot read.
    """
    letters = [char for char in text if char.isalpha()]
    if len(letters) < 5:
        return False
    latin = sum(char.isascii() or "À" <= char <= "ɏ" for char in letters)
    return latin < len(letters) / 2


def _fingerprint(text: str) -> bytes:
    normalised = _SPACES.sub(" ", text).strip().lower().encode("utf-8")
    return hashlib.blake2b(normalised, digest_size=8).digest()


class QualityChecker:
    """Flags rows batch by batch. Keeps what it needs to spot repeats across batches."""

    def __init__(self) -> None:
        self._seen: set[bytes] = set()

    def check(self, texts: Sequence[str]) -> np.ndarray:
        """One number per text with a bit set for each problem found."""
        flags = np.zeros(len(texts), dtype=np.uint16)
        for index, text in enumerate(texts):
            words = _WORD.findall(text)
            value = 0
            if not words:
                value |= EMPTY
            elif len(words) < SHORT_WORDS:
                value |= SHORT
            if words:
                # Only the second and later copies are flagged, so removing
                # every flagged row keeps exactly one of each text.
                key = _fingerprint(text)
                if key in self._seen:
                    value |= DUPLICATE
                self._seen.add(key)
            # U+FFFD is what a reader puts in place of bytes it could not decode.
            if "�" in text:
                value |= BROKEN_ENCODING
            if _mostly_not_latin(text):
                value |= NOT_LATIN_SCRIPT
            if _EMAIL.search(text):
                value |= HAS_EMAIL
            if _URL.search(text):
                value |= HAS_URL
            if _looks_like_a_phone_number(text):
                value |= HAS_PHONE
            flags[index] = value
        return flags


def flag_names(value: int) -> list[str]:
    return [name for bit, name in FLAG_NAMES.items() if value & bit]


def summarise(flags: np.ndarray) -> dict[str, int]:
    """How many rows have each problem."""
    return {name: int((flags & bit > 0).sum()) for bit, name in FLAG_NAMES.items()}
