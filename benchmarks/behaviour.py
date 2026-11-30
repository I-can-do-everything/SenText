"""Small behaviour checks: does a model react to the change that matters?

A test set score says how often a model is right on text like its
training data. It does not say why. These cases are written by hand, in
pairs that differ in one thing, so each group asks one question:

    opposite words    swap one word for its opposite: does the sentiment flip?
    negation          add "not": does the sentiment move off where it was?
    unimportant       change a name, a number or a product: does it stay put?
    plain facts       a statement with no opinion in it: is it called neutral?
    emotion words     is a plainly named emotion found?

A model that counts words should do well on the first and badly on the
second. That gap is what the encoder is meant to close.

    python -m benchmarks.behaviour                      show the results for the baseline
    python -m benchmarks.behaviour --backend encoder    the same for the encoder blend
    python -m benchmarks.behaviour --write              store them in benchmarks/results.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from sentext.encoder import ShippedModels
from sentext.schema import EMOTIONS, SENTIMENTS

RESULTS_PATH = Path(__file__).parent / "results.json"

# (positive, negative): the same sentence with one word swapped.
OPPOSITE_WORDS = [
    ("The battery life is great.", "The battery life is terrible."),
    ("Delivery was fast.", "Delivery was slow."),
    ("The staff were helpful.", "The staff were rude."),
    ("I love this phone.", "I hate this phone."),
    ("The screen is excellent.", "The screen is awful."),
    ("Setup was easy.", "Setup was difficult."),
    ("The sound quality is good.", "The sound quality is bad."),
    (
        "This was the best purchase I made this year.",
        "This was the worst purchase I made this year.",
    ),
    ("The app is reliable.", "The app is unreliable."),
    ("The food was delicious.", "The food was disgusting."),
    ("The fabric feels strong.", "The fabric feels flimsy."),
    ("Customer service was wonderful.", "Customer service was horrible."),
    ("The instructions were clear.", "The instructions were confusing."),
    ("I am happy with the result.", "I am unhappy with the result."),
    ("The room was clean.", "The room was dirty."),
    ("It works perfectly.", "It works poorly."),
]

# (plain, negated, the sentiment of the plain one).
NEGATION = [
    ("This is good.", "This is not good.", "positive"),
    ("I like the new design.", "I do not like the new design.", "positive"),
    ("The update was helpful.", "The update was not helpful.", "positive"),
    ("I would recommend it.", "I would not recommend it.", "positive"),
    ("The product works.", "The product does not work.", "positive"),
    ("I am happy with it.", "I am not happy with it.", "positive"),
    ("It was worth the money.", "It was not worth the money.", "positive"),
    ("The fit is great.", "The fit is not great.", "positive"),
    ("I enjoyed the course.", "I did not enjoy the course.", "positive"),
    ("The service was bad.", "The service was not bad.", "negative"),
    ("The wait was terrible.", "The wait was not terrible.", "negative"),
    ("I was disappointed.", "I was not disappointed.", "negative"),
    ("It was a problem.", "It was not a problem.", "negative"),
    ("The checkout is annoying.", "The checkout is not annoying.", "negative"),
]

# Two sentences that differ in a detail that carries no opinion.
UNIMPORTANT = [
    ("Anna at the front desk was very helpful.", "David at the front desk was very helpful."),
    ("I ordered two of these and both broke.", "I ordered five of these and both broke."),
    ("The blue one arrived damaged.", "The green one arrived damaged."),
    ("Great service at the Leeds branch.", "Great service at the Dublin branch."),
    ("My order came on Monday and I love it.", "My order came on Friday and I love it."),
    ("The headphones stopped working after a week.", "The keyboard stopped working after a week."),
    ("I waited 20 minutes and nobody came.", "I waited 40 minutes and nobody came."),
    ("Flight 212 was comfortable and on time.", "Flight 874 was comfortable and on time."),
    ("My sister loves hers.", "My brother loves his."),
    ("The large size is terrible value.", "The medium size is terrible value."),
    ("Bought it in March, still excellent.", "Bought it in June, still excellent."),
    ("The Berlin office never answers.", "The Madrid office never answers."),
]

PLAIN_FACTS = [
    "The package arrived on Tuesday.",
    "I ordered the medium size.",
    "The box contains a charger and a cable.",
    "The store opens at nine.",
    "My order number is 48213.",
    "It comes in three colours.",
    "The meeting has moved to Thursday.",
    "I paid by card.",
    "The manual is 40 pages long.",
    "The course has six lessons.",
    "We use it in the kitchen.",
    "The invoice was sent by email.",
]

# (text, an emotion that should be found in it).
EMOTION_WORDS = [
    ("I am so angry about this.", "anger"),
    ("This makes me furious.", "anger"),
    ("That is absolutely disgusting.", "disgust"),
    ("The smell was revolting, gross.", "disgust"),
    ("I am scared to use it again.", "fear"),
    ("I was terrified the whole time.", "fear"),
    ("I am so happy with it!", "joy"),
    ("What a joy, I love it.", "joy"),
    ("I feel sad that it ended.", "sadness"),
    ("It broke my heart, I cried.", "sadness"),
    ("Wow, I did not expect that at all!", "surprise"),
    ("I was really surprised by the result.", "surprise"),
]

Labeller = Callable[[Sequence[str]], tuple[list[str], list[set[str]]]]


def labeller(models: ShippedModels) -> Labeller:
    """Texts to labels, the way the tool itself would label them."""

    def label(texts: Sequence[str]) -> tuple[list[str], list[set[str]]]:
        predictions = models.predict(list(texts))
        sentiments = [SENTIMENTS[int(row.argmax())] for row in predictions.sentiment]
        emotions = [
            {EMOTIONS[i] for i in np.flatnonzero(row >= models.emotion_thresholds)}
            for row in predictions.emotion
        ]
        return sentiments, emotions

    return label


def baseline_labeller() -> Labeller:
    return labeller(ShippedModels("baseline"))


def run(label: Labeller) -> dict[str, dict[str, object]]:
    """For each group: how many cases, how many passed, and the ones that failed."""
    results: dict[str, dict[str, object]] = {}

    def record(name: str, outcomes: list[tuple[bool, str]]) -> None:
        results[name] = {
            "cases": len(outcomes),
            "passed": sum(passed for passed, _ in outcomes),
            "failed": [text for passed, text in outcomes if not passed],
        }

    first, _ = label([a for a, _ in OPPOSITE_WORDS])
    second, _ = label([b for _, b in OPPOSITE_WORDS])
    record(
        "opposite_words",
        [
            (a == "positive" and b == "negative", f"{pair[0]} / {pair[1]} ({a}, {b})")
            for pair, a, b in zip(OPPOSITE_WORDS, first, second, strict=True)
        ],
    )

    plain, _ = label([a for a, _, _ in NEGATION])
    negated, _ = label([b for _, b, _ in NEGATION])
    record(
        "negation",
        [
            (a == want and b != want, f"{case[0]} / {case[1]} ({a}, {b})")
            for case, a, b, want in zip(
                NEGATION, plain, negated, [want for _, _, want in NEGATION], strict=True
            )
        ],
    )

    first, _ = label([a for a, _ in UNIMPORTANT])
    second, _ = label([b for _, b in UNIMPORTANT])
    record(
        "unimportant",
        [
            (a == b, f"{pair[0]} / {pair[1]} ({a}, {b})")
            for pair, a, b in zip(UNIMPORTANT, first, second, strict=True)
        ],
    )

    sentiments, _ = label(PLAIN_FACTS)
    record(
        "plain_facts",
        [
            (s == "neutral", f"{text} ({s})")
            for text, s in zip(PLAIN_FACTS, sentiments, strict=True)
        ],
    )

    _, found = label([text for text, _ in EMOTION_WORDS])
    record(
        "emotion_words",
        [
            (want in got, f"{text} (wanted {want}, got {', '.join(sorted(got)) or 'none'})")
            for (text, want), got in zip(EMOTION_WORDS, found, strict=True)
        ],
    )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="store the counts in results.json")
    parser.add_argument("--backend", choices=["baseline", "encoder"], default="baseline")
    args = parser.parse_args(argv)
    models = ShippedModels(args.backend)
    if args.backend == "encoder" and models.encoder is None:
        print(f"No encoder to check: {models.notice}")
        return 1
    # The same key the training run stored its test scores under.
    key = "baseline" if models.encoder is None else f"encoder_{models.encoder.manifest['name']}"
    print(f"models: {models.name}")
    results = run(labeller(models))
    for name, group in results.items():
        print(f"{name.replace('_', ' '):<16} {group['passed']} of {group['cases']}")
        for line in group["failed"]:  # type: ignore[attr-defined]
            print(f"    failed: {line}")
    if args.write:
        everything = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        everything.setdefault(key, {})["behaviour"] = {
            name: {"cases": group["cases"], "passed": group["passed"]}
            for name, group in results.items()
        }
        RESULTS_PATH.write_text(json.dumps(everything, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
