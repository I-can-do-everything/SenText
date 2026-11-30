"""Turn a report into one HTML file that opens anywhere.

The file is self contained: no scripts, no fonts or images fetched from
elsewhere, and every piece of text from the input is escaped. A review that
contains HTML shows up as the characters that were typed, never as markup.
"""

from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

EXPLANATIONS = {
    "empty": "No words in the text column. Left out of every count above.",
    "short": "Fewer than three words. Analysed, but there is little to go on.",
    "duplicate": "The same text as an earlier row, ignoring case and spacing.",
    "broken_encoding": "Contains characters that were damaged when the file was saved.",
    "not_latin_script": (
        "Mostly in another script. The models read English only, so it is left out."
    ),
    "has_email": "Contains something shaped like an email address.",
    "has_url": "Contains a link.",
    "has_phone": "Contains something shaped like a phone number.",
}

_ENVIRONMENT = Environment(
    loader=FileSystemLoader(Path(__file__).parent / "assets"),
    # Escaping is on for everything. This is the line that keeps text from
    # the input file from being read as HTML.
    autoescape=True,
    # A misspelt name in the template is an error, not a silent blank.
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
)


def _percent(share: float) -> str:
    return f"{100 * share:.1f}"


def render_html(report: dict[str, object]) -> str:
    quality: dict[str, int] = report["quality"]  # type: ignore[assignment]
    problems = [(name, count) for name, count in quality.items() if count]
    template = _ENVIRONMENT.get_template("report.html.j2")
    return template.render(**report, problems=problems, explanations=EXPLANATIONS, pct=_percent)
