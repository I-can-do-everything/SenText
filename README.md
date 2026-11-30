# sentext

Profile a text dataset on your own machine. Point it at a CSV of reviews,
survey answers or support tickets and get back the same file with
sentiment, emotion and tone per row, plus one report covering the themes
in the data and its quality problems.

No API key and no model download. Every model in here is trained in this
repo, from the tokenizer up.

## Try it

From a clone of this repository:

```bash
uv sync
```

```bash
uv run sentext profile src/sentext/assets/sample.csv --date-column date -o out/
```

That reads the sample file (200 made up reviews), prints a summary and
writes three files to `out/`: a report to open in a browser
(`sample.sentext.html`), the same rows with seven new `sx_` columns
(sentiment, confidence, positivity, emotions, theme, keywords, quality
flags), and the report's numbers as JSON.

```text
sample.csv: 200 rows, text column 'review'

Sentiment
  negative  ########................  34.5%  68
  neutral   ####....................  18.3%  36
  positive  ###########.............  47.2%  93

Themes
   23.0%  battery, day, lasts, arrived                      29% negative
   21.4%  post, standard, came, delivered                   21% negative
   21.4%  screen, display, sharp, bright                    48% negative
   17.3%  expensive, money, excellent value, waste          50% negative
   16.8%  support, hour, fixed, customer                    27% negative
```

One piece of text:

```bash
uv run sentext text "The battery died after a week and support never replied."
```

## The web demo

The same analysis behind a small upload page. It needs two more
packages:

```bash
uv sync --extra web
```

```bash
uv run sentext serve
```

Then open http://127.0.0.1:8000 and press "Try the sample". The demo
reads at most 5 MB and 5,000 rows, analyses one file at a time, and
deletes everything a few minutes after the report is ready. There is a
`Dockerfile` for running it elsewhere.

## Status

Early, and English only. What works today runs on the baseline models:
TF-IDF features with logistic regression, trained in this repo. Their
scores are in `benchmarks/results.json` (0.58 macro F1 on GoEmotions
emotions, 91% on Amazon review polarity).

Still to come:

1. A small transformer encoder, pretrained here two ways. The code is in
   `training/` and `RUNBOOK.md` says how to run it. It replaces a
   baseline only where it measures better.
2. A first release, and a hosted copy of the demo. Nothing is on PyPI yet.

## Development

```bash
uv sync
```

```bash
uv run pytest
```

```bash
uv run ruff check . && uv run mypy
```

## Licence

MIT
