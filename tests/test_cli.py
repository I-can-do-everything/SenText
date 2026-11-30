import csv
import shutil
from pathlib import Path

import pytest

from sentext.cli import main

SAMPLE = Path(__file__).parent.parent / "src" / "sentext" / "assets" / "sample.csv"


def test_profile_writes_both_files_and_prints_a_summary(tmp_path: Path, capsys) -> None:
    code = main(["profile", str(SAMPLE), "--date-column", "date", "-o", str(tmp_path)])
    assert code == 0
    printed = capsys.readouterr().out
    assert "200 rows" in printed and "Sentiment" in printed and "Themes" in printed
    assert "Data quality" in printed and "has email" in printed
    assert (tmp_path / "sample.sentext.json").exists()
    with (tmp_path / "sample.sentext.csv").open(newline="", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 200


def test_output_goes_next_to_the_file_by_default(tmp_path: Path, capsys) -> None:
    copy = tmp_path / "mine.csv"
    shutil.copy(SAMPLE, copy)
    assert main(["profile", str(copy), "--quiet", "--max-rows", "20"]) == 0
    assert capsys.readouterr().out == ""
    assert (tmp_path / "mine.sentext.csv").exists()


def test_raw_csv_leaves_formulas_alone(tmp_path: Path) -> None:
    main(["profile", str(SAMPLE), "-q", "-o", str(tmp_path / "safe")])
    main(["profile", str(SAMPLE), "-q", "--raw-csv", "-o", str(tmp_path / "raw")])
    assert "'=HYPERLINK" in (tmp_path / "safe" / "sample.sentext.csv").read_text(encoding="utf-8")
    assert "'=HYPERLINK" not in (tmp_path / "raw" / "sample.sentext.csv").read_text(
        encoding="utf-8"
    )


def test_mistakes_get_one_line_and_exit_code_2(tmp_path: Path, capsys) -> None:
    assert main(["profile", str(tmp_path / "missing.csv")]) == 2
    assert "does not exist" in capsys.readouterr().err
    assert main(["profile", str(SAMPLE), "--text-column", "body", "-o", str(tmp_path)]) == 2
    error = capsys.readouterr().err
    assert "no column named 'body'" in error and "Traceback" not in error


def test_text_command(capsys) -> None:
    assert main(["text", "I love it, the battery is wonderful."]) == 0
    printed = capsys.readouterr().out
    assert "sentiment   positive" in printed and "positivity" in printed and "emotions" in printed
    # Asking for an encoder that is not there still answers, and says what it used.
    assert main(["text", "--backend", "encoder", "Terrible, it broke."]) == 0
    captured = capsys.readouterr()
    assert "sentiment   negative" in captured.out


def test_info_and_version(capsys) -> None:
    assert main(["info"]) == 0
    assert "baseline" in capsys.readouterr().out
    with pytest.raises(SystemExit) as stopped:
        main(["--version"])
    assert stopped.value.code == 0


def test_sample_command_writes_the_packaged_file_once(tmp_path: Path, capsys) -> None:
    assert main(["sample", "-o", str(tmp_path)]) == 0
    written = tmp_path / "sample.csv"
    assert written.read_bytes() == SAMPLE.read_bytes()
    assert str(written) in capsys.readouterr().out
    # It never overwrites a file that is already there.
    assert main(["sample", "-o", str(tmp_path)]) == 2
    assert "already exists" in capsys.readouterr().err
