import ast
import importlib.util
import json
import re
from pathlib import Path

NOTEBOOKS = Path(__file__).parent.parent / "notebooks"


def code_cells(name: str) -> list[str]:
    notebook = json.loads((NOTEBOOKS / name).read_text(encoding="utf-8"))
    return ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]


def test_kaggle_notebook_is_clean_and_every_cell_compiles() -> None:
    notebook = json.loads((NOTEBOOKS / "pretrain_kaggle.ipynb").read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            # Saved without outputs, so a committed notebook never carries a run's text.
            assert cell["outputs"] == [] and cell["execution_count"] is None
    for source in code_cells("pretrain_kaggle.ipynb"):
        ast.parse(source)


def test_kaggle_notebook_has_no_colab_parts() -> None:
    everything = "\n".join(code_cells("pretrain_kaggle.ipynb"))
    assert "google.colab" not in everything and "/content/" not in everything
    assert "MyDrive" not in everything
    # No shell escapes or magics: those are the notebook's own syntax, not Python,
    # and a failing "!" command would not stop the run.
    assert not re.search(r"^\s*[!%]", everything, flags=re.MULTILINE)


def test_kaggle_notebook_calls_modules_and_flags_that_exist() -> None:
    from training.pretrain import TrainConfig  # noqa: F401

    everything = "\n".join(code_cells("pretrain_kaggle.ipynb"))
    for module in sorted(set(re.findall(r'"(training\.[a-z_]+)"', everything))):
        assert importlib.util.find_spec(module) is not None, module
    pretrain = (Path(__file__).parent.parent / "training" / "pretrain.py").read_text(
        encoding="utf-8"
    )
    for flag in re.findall(r'"(--[a-z-]+)"', everything):
        assert f'"{flag}"' in pretrain, flag


def test_the_run_directory_and_steps_are_what_the_checklist_says() -> None:
    everything = "\n".join(code_cells("pretrain_kaggle.ipynb"))
    assert 'RUN = "/kaggle/working/runs/rtd"' in everything
    assert "STEPS = 160812" in everything
