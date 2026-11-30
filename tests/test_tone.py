import json

import numpy as np
import pytest

from benchmarks import tone as checks
from sentext.encoder import ShippedModels
from sentext.schema import EMOTIONS
from sentext.tone import any_of, intensity, surface_cues

NO_EMOTION = np.zeros((1, len(EMOTIONS)), dtype=np.float32)


def test_surface_cues() -> None:
    assert surface_cues("The package arrived on Tuesday.") == (0.0, 0.0, 0.0, 0.0)
    assert surface_cues("Late again!")[0] == 0.25
    assert surface_cues("Late again!!!!!!")[0] == 0.75
    # One acronym among five words is a fifth; a shouted sentence is all of it.
    assert surface_cues("My USB cable is fine.")[1] == pytest.approx(0.2)
    assert surface_cues("FIX THIS NOW")[1] == 1.0
    assert surface_cues("thanks sooo much")[2] == 0.4 and surface_cues("too good")[2] == 0.0
    assert surface_cues("very good")[3] == 0.25
    assert surface_cues("Very, very, VERY good")[3] == 0.5
    assert surface_cues("") == (0.0, 0.0, 0.0, 0.0)
    # Digits and single letters are not words, so "I" and "A4" are not shouting.
    assert surface_cues("I need 2 A4 pads")[1] == 0.0


def test_any_of() -> None:
    assert any_of(np.array([0.0, 0.0])) == 0.0
    assert any_of(np.array([0.5, 0.5])) == pytest.approx(0.75)
    assert any_of(np.array([1.0, 0.2])) == 1.0
    assert any_of(np.array([[0.3, 0.0], [0.0, 0.3]])).tolist() == pytest.approx([0.3, 0.3])


def test_intensity_is_half_what_is_felt_and_half_how_it_is_written() -> None:
    plain, loud = "It broke.", "IT BROKE!!!"
    assert intensity([plain], NO_EMOTION).tolist() == [0]
    # Capitals in full and three exclamation marks: 1 - 0 * 0.25, times 50.
    assert intensity([loud], NO_EMOTION).tolist() == [50]
    angry = NO_EMOTION.copy()
    angry[0, EMOTIONS.index("anger")] = 0.8
    assert intensity([plain], angry).tolist() == [40]
    assert intensity([loud], angry).tolist() == [90]
    # "neutral" is not an emotion that makes a text intense.
    calm = NO_EMOTION.copy()
    calm[0, EMOTIONS.index("neutral")] = 1.0
    assert intensity([plain], calm).tolist() == [0]
    assert intensity([], np.zeros((0, len(EMOTIONS)))).shape == (0,)


def test_pairs_are_well_formed() -> None:
    texts = [text for pair in checks.INTENSITY_PAIRS for text in pair]
    assert len(texts) == len(set(texts)) == 2 * len(checks.INTENSITY_PAIRS)


def test_stored_pair_counts_are_what_the_shipped_baseline_does() -> None:
    # If this fails after retraining the baseline: python -m benchmarks.tone --write
    stored = json.loads(checks.RESULTS_PATH.read_text(encoding="utf-8"))["baseline"]["tone"]
    now = checks.run_pairs(ShippedModels("baseline"))
    assert stored["intensity_pairs"] == {"cases": now["cases"], "passed": now["passed"]}
    assert now["passed"] / now["cases"] >= checks.PAIRS_BAR


def test_emobank_numbers_are_computed_from_the_file(tmp_path) -> None:
    # A tiny stand in with the real file's columns, so the reading and the
    # arithmetic are tested without the corpus itself.
    path = tmp_path / "emobank.csv"
    path.write_text(
        "id,split,V,A,D,text\n"
        "a,train,4.5,4.2,3.0,I LOVE this so much!!!\n"
        "b,train,1.5,4.0,3.0,This is absolutely terrible and I am furious!\n"
        "c,test,3.0,2.5,3.0,The meeting is on Tuesday.\n"
        "d,test,3.1,2.6,3.0,It comes in three colours.\n"
        "e,test,3.0,3.0,3.0,\n",
        encoding="utf-8",
    )
    result = checks.run_emobank(ShippedModels("baseline"), path)
    assert result["sentences"] == 4
    assert result["positivity_against_valence"] > 0.5
    assert result["intensity_against_arousal"] > 0.5
