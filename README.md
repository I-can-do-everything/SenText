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
writes two files to `out/`: the same rows with seven new `sx_` columns
(sentiment, confidence, positivity, emotions, theme, keywords, quality
flags) and a JSON report.

```text
sample.csv: 200 rows, text column 'review'

Sentiment
  negative  #########...............  36.0%  71
  neutral   ####....................  18.3%  36
  positive  ###########.............  45.7%  90

Themes
   24.5%  post, standard, came, price                       21% negative
   24.0%  battery, day, lasts, two days                     45% negative
   19.4%  support, customer, hour, fixed                    29% negative
   16.8%  screen, sharp, bright, wonderful                  36% negative
   15.3%  money, excellent value, expensive, waste          57% negative
```

One piece of text:

```bash
uv run sentext text "The battery died after a week and support never replied."
```

## Status

Early, and English only. What works today runs on the baseline models:
TF-IDF features with logistic regression, trained in this repo. Their
scores are in `benchmarks/results.json` (0.58 macro F1 on GoEmotions
emotions, 91% on Amazon review polarity).

Still to come:

1. A small transformer encoder, pretrained here two ways. The code is in
   `training/` and `RUNBOOK.md` says how to run it. It replaces a
   baseline only where it measures better.
2. An HTML report and a small web demo.
3. A first release. Nothing is on PyPI yet.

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
