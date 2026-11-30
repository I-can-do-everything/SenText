import json
from collections.abc import Sequence

from benchmarks import behaviour
from sentext.schema import EMOTIONS, SENTIMENTS


def test_cases_are_well_formed() -> None:
    texts = (
        [text for pair in behaviour.OPPOSITE_WORDS for text in pair]
        + [text for case in behaviour.NEGATION for text in case[:2]]
        + [text for pair in behaviour.UNIMPORTANT for text in pair]
        + behaviour.PLAIN_FACTS
        + [text for text, _ in behaviour.EMOTION_WORDS]
    )
    assert len(texts) == len(set(texts))
    assert {want for _, _, want in behaviour.NEGATION} <= set(SENTIMENTS)
    assert {want for _, want in behaviour.EMOTION_WORDS} <= set(EMOTIONS)
    # Each pair really is a pair: the two sentences differ.
    assert all(a != b for a, b in behaviour.OPPOSITE_WORDS + behaviour.UNIMPORTANT)


def test_a_model_that_is_always_right_passes_everything() -> None:
    sentiment: dict[str, str] = {text: "neutral" for text in behaviour.PLAIN_FACTS}
    for positive, negative in behaviour.OPPOSITE_WORDS:
        sentiment[positive], sentiment[negative] = "positive", "negative"
    for plain, negated, want in behaviour.NEGATION:
        sentiment[plain], sentiment[negated] = want, "neutral"
    for a, b in behaviour.UNIMPORTANT:
        sentiment[a] = sentiment[b] = "positive"
    emotion = dict(behaviour.EMOTION_WORDS)

    def label(texts: Sequence[str]) -> tuple[list[str], list[set[str]]]:
        return (
            [sentiment.get(text, "neutral") for text in texts],
            [{emotion[text]} if text in emotion else set() for text in texts],
        )

    results = behaviour.run(label)
    assert set(results) == set(
        behaviour.run(lambda texts: (["neutral"] * len(texts), [set()] * len(texts)))
    )
    for group in results.values():
        assert group["passed"] == group["cases"] and group["failed"] == []


def test_a_model_that_says_neutral_to_everything_passes_only_the_groups_it_should() -> None:
    results = behaviour.run(lambda texts: (["neutral"] * len(texts), [set()] * len(texts)))
    passed = {name: group["passed"] for name, group in results.items()}
    assert (
        passed["opposite_words"] == 0 and passed["negation"] == 0 and passed["emotion_words"] == 0
    )
    # Saying the same thing every time is consistent, and facts are neutral.
    assert passed["unimportant"] == len(behaviour.UNIMPORTANT)
    assert passed["plain_facts"] == len(behaviour.PLAIN_FACTS)


def test_stored_counts_are_what_the_shipped_baseline_does() -> None:
    # If this fails after retraining the baseline: python -m benchmarks.behaviour --write
    stored = json.loads(behaviour.RESULTS_PATH.read_text(encoding="utf-8"))["baseline"]["behaviour"]
    now = behaviour.run(behaviour.baseline_labeller())
    assert stored == {
        name: {"cases": group["cases"], "passed": group["passed"]} for name, group in now.items()
    }
