"""Tone scores that are worked out, not trained.

Intensity says how forcefully something is written, whatever its
sentiment: "It broke." and "IT BROKE AGAIN!!! Absolutely furious." are both
negative, and only one of them is shouting.

No dataset with intensity labels could be used under this project's
licence rules, so nothing here is fitted. The score combines cues that
can be named and checked by eye:

    how sure the model is that some emotion other than neutral is present
    exclamation marks
    words written in capitals
    stretched words ("sooo")
    words that turn the volume up ("very", "extremely", "absolutely")

Half of the score is the first cue, what the model reads in the words.
The other half is how the text is written: the four surface cues combined
as "any of these", so that one is enough to register and several add up.
How much each surface cue counts for (one exclamation mark a quarter, a
stretched word four tenths) is a judgement. Nothing was fitted to data.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np

from sentext.schema import EMOTIONS

NEUTRAL = EMOTIONS.index("neutral")
INTENSIFIERS = frozenset(
    {
        "absolutely",
        "awfully",
        "completely",
        "deeply",
        "extremely",
        "highly",
        "incredibly",
        "insanely",
        "really",
        "so",
        "such",
        "super",
        "terribly",
        "too",
        "totally",
        "utterly",
        "very",
    }
)
_WORD = re.compile(r"[^\W\d_]{2,}")
_STRETCHED = re.compile(r"([^\W\d_])\1{2,}")


def surface_cues(text: str) -> tuple[float, float, float, float]:
    """Exclamation marks, capitals, stretched words and intensifiers, each from 0 to 1."""
    words = _WORD.findall(text)
    # A quarter for each exclamation mark, and a fourth adds nothing.
    exclamations = min(text.count("!"), 3) / 4
    # One word in capitals is often a name or an acronym, so it counts for
    # little; a text that is mostly capitals is shouting.
    capitals = sum(word.isupper() for word in words) / len(words) if words else 0.0
    stretched = 0.4 if _STRETCHED.search(text) else 0.0
    intensifiers = min(sum(word.lower() in INTENSIFIERS for word in words), 2) / 4
    return exclamations, capitals, stretched, intensifiers


def any_of(cues: np.ndarray) -> np.ndarray:
    """Combine cues in 0 to 1 along the last axis: 1 minus the chance that none of them fired."""
    combined: np.ndarray = 1.0 - np.prod(1.0 - np.clip(cues, 0.0, 1.0), axis=-1)
    return combined


def intensity(texts: Sequence[str], emotion: np.ndarray) -> np.ndarray:
    """One number from 0 to 100 per text.

    emotion is the (n, 7) table of emotion probabilities for the same texts.
    """
    if len(texts) == 0:
        return np.zeros(0, dtype=np.int16)
    surface = np.array([surface_cues(text) for text in texts], dtype=np.float64)
    felt = np.delete(emotion, NEUTRAL, axis=1).max(axis=1)
    scores: np.ndarray = np.rint(50 * felt + 50 * any_of(surface)).astype(np.int16)
    return scores
