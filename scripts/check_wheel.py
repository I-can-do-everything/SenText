"""Check a built wheel the way a user would meet it.

    python scripts/check_wheel.py dist/sentext-0.1.0-py3-none-any.whl

First the contents: the models and the web page have to be inside, and the
tests and the training code must not be. Then the wheel is installed into
a fresh environment in an empty folder, far from this repository, and the
tool is run from there. A package can pass every test in its own checkout
and still be broken once installed, because a data file was left out.

Needs uv on the PATH. Uses only the standard library.
"""

from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

REQUIRED = [
    "sentext/cli.py",
    "sentext/py.typed",
    "sentext/assets/sample.csv",
    "sentext/assets/report.html.j2",
    "sentext/assets/models/baseline.npz",
    "sentext/assets/models/baseline_vocab.txt",
    "sentext/assets/models/tokenizer.json",
    "sentext/assets/web/index.html",
    "sentext/assets/web/app.js",
    "sentext/assets/web/app.css",
]
MAX_BYTES = 12_000_000


def check_contents(wheel: Path) -> None:
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
    missing = [name for name in REQUIRED if name not in names]
    if missing:
        raise SystemExit(f"missing from the wheel: {', '.join(missing)}")
    stray = sorted(
        name
        for name in names
        if not name.startswith(("sentext/", "sentext-")) or "__pycache__" in name
    )
    if stray:
        raise SystemExit(f"should not be in the wheel: {', '.join(stray[:10])}")
    # An encoder ships as two files or not at all.
    encoder = {"sentext/assets/models/encoder.onnx", "sentext/assets/models/encoder.json"} & names
    if len(encoder) == 1:
        raise SystemExit("the wheel has half an encoder: the model and its manifest go together")
    size = wheel.stat().st_size
    if size > MAX_BYTES:
        raise SystemExit(f"the wheel is {size:,} bytes, over the {MAX_BYTES:,} limit")
    print(f"contents ok: {len(names)} files, {size / 1e6:.1f} MB")


def run(*command: str, cwd: Path) -> str:
    done = subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise SystemExit(f"{' '.join(command)} failed:\n{done.stdout}\n{done.stderr}")
    return done.stdout


def check_install(wheel: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="sentext-wheel-") as name:
        folder = Path(name)
        run("uv", "venv", "--quiet", ".venv", cwd=folder)
        python = folder / ".venv" / ("Scripts" if sys.platform == "win32" else "bin") / "python"
        run("uv", "pip", "install", "--quiet", "--python", str(python), str(wheel), cwd=folder)
        tool = [str(python), "-m", "sentext"]
        print(run(*tool, "info", cwd=folder).strip())
        run(*tool, "sample", cwd=folder)
        run(*tool, "profile", "sample.csv", "--date-column", "date", "-o", "out", "-q", cwd=folder)
        with (folder / "out" / "sample.sentext.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != 200 or not any(row["sx_sentiment"] == "positive" for row in rows):
            raise SystemExit("the installed tool did not analyse the sample file properly")
        if "<h2>Sentiment</h2>" not in (folder / "out" / "sample.sentext.html").read_text("utf-8"):
            raise SystemExit("the installed tool did not write a report")
        text = run(*tool, "text", "I love it, the battery is wonderful.", cwd=folder)
        if "sentiment   positive" not in text:
            raise SystemExit(f"unexpected answer from the installed tool:\n{text}")
    print("install ok: the tool runs from the wheel alone")


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    wheel = Path(sys.argv[1]).resolve()
    check_contents(wheel)
    check_install(wheel)


if __name__ == "__main__":
    main()
