"""The command line.

sentext profile reviews.csv --date-column date -o out/
sentext text "The battery died after a week."
sentext sample
sentext info
"""

from __future__ import annotations

import argparse
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from sentext import __version__
from sentext.baseline import MODELS_DIR, BaselineAnalyzer
from sentext.encoder import ShippedModels, load_encoder
from sentext.pipeline import positivity, profile
from sentext.readers import SourceError
from sentext.schema import EMOTIONS, SENTIMENTS, Config, Progress
from sentext.tone import intensity

SAMPLE = Path(__file__).parent / "assets" / "sample.csv"


def _bar(share: float, width: int = 24) -> str:
    filled = round(share * width)
    return "#" * filled + "." * (width - filled)


def _print_summary(report: dict[str, object]) -> None:
    source: dict[str, object] = report["source"]  # type: ignore[assignment]
    print(
        f"\n{source['file']}: {source['rows']:,} rows, text column "
        f"{source['text_column']!r}, {report['rows_per_second']:,} rows/s"
    )
    if report.get("notice"):
        print(f"  note: {report['notice']}")
    print(f"  models: {report['model']}")
    if source["lines_skipped"]:
        print(f"  {source['lines_skipped']} lines could not be read and were skipped")

    print("\nSentiment")
    sentiment: dict[str, dict[str, float]] = report["sentiment"]  # type: ignore[assignment]
    for name, entry in sentiment.items():
        print(f"  {name:<9} {_bar(entry['share'])} {entry['share']:6.1%}  {int(entry['rows']):,}")
    review: dict[str, float] = report["needs_review"]  # type: ignore[assignment]
    if review["rows"]:
        print(f"  {int(review['rows']):,} rows marked for review (low confidence)")

    themes: list[dict[str, object]] = report["themes"]  # type: ignore[assignment]
    if themes:
        print("\nThemes")
        for theme in themes:
            mix: dict[str, dict[str, float]] = theme["sentiment"]  # type: ignore[assignment]
            terms: list[str] = theme["terms"]  # type: ignore[assignment]
            print(
                f"  {theme['share']:6.1%}  {', '.join(terms[:4]):<48} "
                f"{mix['negative']['share']:4.0%} negative"
            )

    quality: dict[str, int] = report["quality"]  # type: ignore[assignment]
    problems = {name: count for name, count in quality.items() if count}
    if problems:
        print("\nData quality")
        for name, count in problems.items():
            print(f"  {name.replace('_', ' '):<18} {count:,} rows")


def _profile(args: argparse.Namespace) -> int:
    config = Config(
        text_column=args.text_column,
        date_column=args.date_column,
        max_rows=args.max_rows,
        sanitize=not args.raw_csv,
        backend=args.backend,
    )

    def show(progress: Progress) -> None:
        if not args.quiet and sys.stderr.isatty():
            line = f"\r{progress.stage:<16}{progress.fraction:5.0%}  {progress.rows_done:,} rows"
            print(line, end="", file=sys.stderr, flush=True)

    out_dir = args.out if args.out is not None else Path(args.file).parent
    result = profile(args.file, config, out_dir=out_dir, progress=show)
    if not args.quiet:
        if sys.stderr.isatty():
            print(file=sys.stderr)
        _print_summary(result.report)
        print(f"\nwrote {result.html_path}\nwrote {result.csv_path}\nwrote {result.report_path}")
    return 0


def _text(args: argparse.Namespace) -> int:
    models = ShippedModels(args.backend)
    if models.notice:
        print(f"note: {models.notice}", file=sys.stderr)
    predictions = models.predict([args.text])
    sentiment = predictions.sentiment[0]
    present = np.flatnonzero(predictions.emotion[0] >= models.emotion_thresholds)
    print(f"sentiment   {SENTIMENTS[int(sentiment.argmax())]} ({sentiment.max():.0%})")
    print(f"positivity  {int(positivity(predictions.sentiment)[0])} of 100")
    print(f"intensity   {int(intensity([args.text], predictions.emotion)[0])} of 100")
    print(f"emotions    {', '.join(EMOTIONS[i] for i in present) or 'none detected'}")
    return 0


def _serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn

        from sentext.web import create_app
    except ImportError:
        print(
            "sentext: the web demo needs extra packages. Install them with: "
            'pip install "sentext[web]"',
            file=sys.stderr,
        )
        return 2
    # One worker process: jobs are kept in memory, so two processes would
    # not see each other's.
    uvicorn.run(create_app(), host=args.host, port=args.port, workers=1)
    return 0


def _sample(args: argparse.Namespace) -> int:
    target: Path = args.out / SAMPLE.name
    if target.exists():
        raise ValueError(f"{target} already exists")
    args.out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SAMPLE, target)
    print(f"wrote {target}\ntry: sentext profile {target} --date-column date")
    return 0


def _info(_: argparse.Namespace) -> int:
    baseline = BaselineAnalyzer.load()
    encoder, notice = load_encoder("encoder")
    print(f"sentext {__version__}")
    print(
        f"baseline  TF-IDF and logistic regression, {len(baseline.featurizer.vocabulary):,} terms"
    )
    if encoder is None:
        print(
            f"encoder   not in use ({(notice or '').removeprefix('using the baseline models: ')})"
        )
    else:
        manifest = encoder.manifest
        print(
            f"encoder   {manifest['name']}, {manifest['precision']}, "
            f"up to {manifest['max_length']} tokens"
        )
    print(f"files     {MODELS_DIR}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sentext", description="Profile a text dataset on your own machine."
    )
    parser.add_argument("--version", action="version", version=f"sentext {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("profile", help="analyse a CSV or JSONL file")
    run.add_argument("file", type=Path)
    run.add_argument("--text-column", help="default: the column with the longest values")
    run.add_argument("--date-column", help="adds sentiment by month to the report")
    run.add_argument("-o", "--out", type=Path, help="output folder (default: next to the file)")
    run.add_argument("--max-rows", type=int, help="only read this many rows")
    backend = {
        "choices": ["auto", "baseline", "encoder"],
        "default": "auto",
        "help": "which models to use (default: the encoder if one is installed)",
    }
    run.add_argument("--backend", **backend)  # type: ignore[arg-type]
    run.add_argument(
        "--raw-csv",
        action="store_true",
        help="do not put an apostrophe in front of cells a spreadsheet would run as a formula",
    )
    run.add_argument("-q", "--quiet", action="store_true")
    run.set_defaults(handler=_profile)

    one = commands.add_parser("text", help="analyse one piece of text")
    one.add_argument("text")
    one.add_argument("--backend", **backend)  # type: ignore[arg-type]
    one.set_defaults(handler=_text)

    serve = commands.add_parser("serve", help="start the demo web app")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(handler=_serve)

    sample = commands.add_parser("sample", help="write the packaged sample file, to try the tool")
    sample.add_argument("-o", "--out", type=Path, default=Path("."), help="folder to write it to")
    sample.set_defaults(handler=_sample)

    info = commands.add_parser("info", help="show the version and the model in use")
    info.set_defaults(handler=_info)

    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (SourceError, ValueError) as error:
        # A wrong column name or a missing file is the user's to fix, so it
        # gets one plain line and not a traceback.
        print(f"sentext: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
