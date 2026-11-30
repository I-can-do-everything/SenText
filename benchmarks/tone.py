"""Check the tone scores against things they were not built from.

Two checks, both evaluation only:

    pairs     hand written pairs, the same remark said calmly and forcefully.
              The forceful one has to get the higher intensity.
    EmoBank   10,000 sentences that people rated for valence (pleasant or
              unpleasant) and arousal (calm or worked up). Positivity is
              compared with valence and intensity with arousal.

EmoBank is licensed CC BY-SA 4.0, so it is never trained on and is not in
this repository. Get it and point this script at the file:

    git clone https://github.com/JULIELab/EmoBank
    python -m benchmarks.tone --emobank EmoBank/corpus/emobank.csv --write

Without --emobank only the pairs are run.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from sentext.encoder import ShippedModels
from sentext.pipeline import positivity
from sentext.tone import NEUTRAL, any_of, intensity, surface_cues

RESULTS_PATH = Path(__file__).parent / "results.json"
# What the plan asks of each score before it stops being called experimental.
VALENCE_BAR, AROUSAL_BAR, PAIRS_BAR = 0.50, 0.35, 0.80

# (said calmly, said forcefully)
INTENSITY_PAIRS = [
    ("The delivery was late.", "The delivery was late AGAIN!!!"),
    ("I like this phone.", "I absolutely love this phone!"),
    ("The food was bad.", "The food was so incredibly bad!!"),
    ("Thanks for the help.", "THANK YOU SO MUCH!!!"),
    ("It stopped working.", "It stopped working and I am furious!"),
    ("The room was nice.", "The room was sooo nice!"),
    ("I am not happy with the service.", "I am extremely unhappy with the service!!!"),
    ("Please fix this.", "FIX THIS NOW!"),
    ("The update is good.", "The update is really, really good!"),
    ("I was a bit annoyed.", "I was absolutely livid."),
    ("The staff were helpful.", "The staff were incredibly helpful, I was so happy!"),
    ("This is a problem.", "This is a total disaster!!!"),
    ("I am worried about the delay.", "I am terrified this will never arrive!"),
    ("It was fine.", "It was AMAZING."),
]


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    return round(float(np.corrcoef(a, b)[0, 1]), 4)


def run_pairs(models: ShippedModels) -> dict[str, object]:
    calm = [a for a, _ in INTENSITY_PAIRS]
    forceful = [b for _, b in INTENSITY_PAIRS]
    low = intensity(calm, models.predict(calm).emotion)
    high = intensity(forceful, models.predict(forceful).emotion)
    failed = [
        f"{a} ({int(x)}) / {b} ({int(y)})"
        for (a, b), x, y in zip(INTENSITY_PAIRS, low, high, strict=True)
        if not y > x
    ]
    return {
        "cases": len(INTENSITY_PAIRS),
        "passed": len(INTENSITY_PAIRS) - len(failed),
        "failed": failed,
    }


def run_emobank(models: ShippedModels, path: Path) -> dict[str, object]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["text"].strip()]
    texts = [row["text"] for row in rows]
    valence = np.array([float(row["V"]) for row in rows])
    arousal = np.array([float(row["A"]) for row in rows])
    sentiment, emotion = [], []
    for start in range(0, len(texts), 2000):
        batch = models.predict(texts[start : start + 2000])
        sentiment.append(batch.sentiment)
        emotion.append(batch.emotion)
    sentiments, emotions = np.concatenate(sentiment), np.concatenate(emotion)
    felt = np.delete(emotions, NEUTRAL, axis=1).max(axis=1)
    written = any_of(np.array([surface_cues(text) for text in texts]))
    return {
        "sentences": len(texts),
        "positivity_against_valence": pearson(positivity(sentiments), valence),
        "intensity_against_arousal": pearson(intensity(texts, emotions), arousal),
        # The two halves of intensity by themselves, to show which one carries it.
        "felt_emotion_against_arousal": pearson(felt, arousal),
        "written_cues_against_arousal": pearson(written, arousal),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--emobank", type=Path, help="path to EmoBank's corpus/emobank.csv")
    parser.add_argument("--emobank-revision", default="", help="the commit of the EmoBank clone")
    parser.add_argument("--write", action="store_true", help="store the numbers in results.json")
    args = parser.parse_args(argv)
    models = ShippedModels("baseline")
    record: dict[str, object] = {}
    pairs = run_pairs(models)
    print(f"intensity pairs  {pairs['passed']} of {pairs['cases']}")
    for line in pairs["failed"]:  # type: ignore[attr-defined]
        print(f"    failed: {line}")
    record["intensity_pairs"] = {"cases": pairs["cases"], "passed": pairs["passed"]}
    if args.emobank is not None:
        emobank = run_emobank(models, args.emobank)
        emobank["revision"] = args.emobank_revision
        print(json.dumps(emobank, indent=2))
        record["emobank"] = emobank
    if args.write:
        everything = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        # Running the pairs alone must not throw away a stored EmoBank result.
        everything["baseline"]["tone"] = {**everything["baseline"].get("tone", {}), **record}
        RESULTS_PATH.write_text(json.dumps(everything, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
