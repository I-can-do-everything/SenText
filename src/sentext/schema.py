"""The shapes of data that move between the parts of the tool."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SENTIMENTS = ("negative", "neutral", "positive")
EMOTIONS = ("anger", "disgust", "fear", "joy", "sadness", "surprise", "neutral")

# Every column the tool adds starts with this, so it can never collide with
# a column the file already has.
COLUMN_PREFIX = "sx_"


@dataclass(frozen=True)
class Config:
    """What to analyse and how. The defaults suit a file of a few thousand rows."""

    # None: use the column whose values are longest on average.
    text_column: str | None = None
    date_column: str | None = None
    batch_size: int = 256
    max_rows: int | None = None
    # Longer texts are cut before modelling. The models read 128 tokens at most.
    max_chars: int = 2_000
    # Guard exported files against spreadsheet formula injection.
    sanitize: bool = True
    # "auto" uses the trained encoder when one is installed and the baseline
    # models otherwise. "baseline" and "encoder" force one or the other.
    backend: str = "auto"
    # A row whose sentiment confidence is under this is marked for a person
    # to look at. The confidence is calibrated, so under 0.5 means the model
    # expects to be wrong about that row more often than right.
    review_below: float = 0.5
    seed: int = 0


@dataclass
class Predictions:
    """What a model says about one batch of n texts."""

    sentiment: np.ndarray  # float32 (n, 3): a probability for each of SENTIMENTS
    emotion: np.ndarray  # float32 (n, 7): a probability for each of EMOTIONS, not summing to 1
    embedding: np.ndarray  # float32 (n, d): one vector per text, unit length


@dataclass(frozen=True)
class Progress:
    stage: str
    fraction: float
    rows_done: int
