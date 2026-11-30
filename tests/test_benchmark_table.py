import json

from benchmarks.table import (
    README_PATH,
    RESULTS_PATH,
    TABLES,
    cell,
    in_readme,
    render,
    render_behaviour,
    with_table,
)


def scores(emotion: float, sentiment: float) -> dict:
    return {
        "go_emotions_emotion_test": {"macro_f1": emotion},
        "go_emotions_sentiment_test": {"macro_f1": sentiment},
        "amazon_polarity_test_sample": {"accuracy_two_way": 0.9},
    }


def run(kind: str, emotion: float, similarity: float) -> dict:
    return {
        "source": {"pretraining": kind},
        "encoder_alone": scores(emotion, 0.5),
        "hybrid": scores(emotion + 0.1, 0.6),
        "stsb_test_spearman": similarity,
    }


def test_cell_shows_one_run_as_a_number_and_several_as_mean_and_range() -> None:
    assert cell([0.57663]) == "0.577"
    assert cell([0.5, 0.6, None, 0.7]) == "0.600 (0.500 to 0.700)"
    assert cell([]) == "" and cell([None]) == ""


def test_seeds_of_one_model_share_a_row() -> None:
    table = render(
        {
            "baseline": {"scores": scores(0.4, 0.5)},
            "encoder_mlm": run("mlm", 0.30, 0.20),
            "encoder_mlm_seed1": run("mlm", 0.40, 0.30),
            "encoder_scratch": run("none", 0.20, 0.10),
        }
    ).splitlines()
    assert len(table) == 2 + 1 + 2 + 2
    assert table[2].startswith("| Baseline")
    # Nothing was measured for SST-2 here or for the baseline's similarity.
    assert table[2].endswith("| 0.900 |  |  |")
    alone, blended = table[3], table[4]
    assert "masked language model, 2 seeds, alone" in alone
    assert "0.350 (0.300 to 0.400)" in alone and "0.250 (0.200 to 0.300)" in alone
    assert "blended with the baseline" in blended and "0.450 (0.400 to 0.500)" in blended
    assert "no pretraining, alone" in table[5] and "seeds" not in table[5]


def test_readme_round_trip() -> None:
    readme = "intro\n<!-- benchmarks:start -->\nold\n<!-- benchmarks:end -->\noutro\n"
    updated = with_table(readme, "| new |")
    assert in_readme(updated) == "| new |"
    assert updated.startswith("intro\n") and updated.endswith("\noutro\n")
    assert in_readme("no markers here") is None


def test_behaviour_table_has_a_column_for_each_model_that_was_checked() -> None:
    counts = {"negation": {"cases": 14, "passed": 8}}
    table = render_behaviour(
        {
            "baseline": {"behaviour": counts},
            "encoder_mlm": {"behaviour": {"negation": {"cases": 14, "passed": 11}}},
            "encoder_scratch": {},
        }
    ).splitlines()
    assert table[0] == "| Question | Baseline | Encoder blend (mlm) |"
    negation = next(line for line in table if "not" in line)
    assert negation.endswith("| 8 of 14 | 11 of 14 |")
    # A group that was not run for a model is left empty, not counted as zero.
    assert table[2].endswith("|  |  |")


def test_two_tables_can_share_a_readme() -> None:
    readme = (
        "<!-- benchmarks:start -->\na\n<!-- benchmarks:end -->\n"
        "between\n<!-- behaviour:start -->\nb\n<!-- behaviour:end -->\n"
    )
    updated = with_table(readme, "B", "behaviour")
    assert in_readme(updated, "behaviour") == "B" and in_readme(updated) == "a"
    assert "between" in updated


def test_the_readme_tables_match_the_stored_results() -> None:
    # If this fails after new results: python -m benchmarks.table --write
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    readme = README_PATH.read_text(encoding="utf-8")
    for name, build in TABLES.items():
        assert in_readme(readme, name) == build(results), name
