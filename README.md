# sentext

Profile a text dataset on your own machine. Point it at a CSV of reviews,
survey answers or support tickets and get back the same file with
sentiment, emotion and tone per row, plus one report covering the themes
in the data and its quality problems.

No API key and no model download. Every model in here is trained in this
repo, from the tokenizer up.

## Try it

From a wheel (a release will have one attached; `uv build` makes one from a
clone). Nothing but numpy and jinja2 comes with it:

```bash
uv tool install sentext-0.1.0-py3-none-any.whl
```

```bash
sentext sample
```

```bash
sentext profile sample.csv --date-column date -o out/
```

Or from a clone of this repository:

```bash
uv sync
```

```bash
uv run sentext profile src/sentext/assets/sample.csv --date-column date -o out/
```

That reads the sample file (200 made up reviews), prints a summary and
writes three files to `out/`: a report to open in a browser
(`sample.sentext.html`), the same rows with nine new `sx_` columns
(sentiment, confidence, needs review, positivity, intensity, emotions,
theme, keywords, quality flags), and the report's numbers as JSON.

```text
sample.csv: 200 rows, text column 'review'

Sentiment
  negative  ########................  34.5%  68
  neutral   ####....................  18.3%  36
  positive  ###########.............  47.2%  93
  12 rows marked for review (low confidence)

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

## Benchmarks

Every model is scored on test data it never saw in training. The table
is generated from `benchmarks/results.json` by `benchmarks/table.py`.

<!-- benchmarks:start -->
| Model | Emotion, macro F1 | Sentiment, macro F1 | Amazon polarity, accuracy | SST-2, accuracy | STS-B, Spearman |
|---|---|---|---|---|---|
| Baseline: TF-IDF and logistic regression | 0.577 | 0.640 | 0.916 | 0.751 |  |
<!-- benchmarks:end -->

- Emotion and sentiment are the GoEmotions test split (7 emotions, more
  than one can apply; 3 sentiments). Macro F1 counts a rare class as
  much as a common one.
- Amazon polarity is 20,000 reviews from its test split, positive or
  negative.
- SST-2 is film review sentences. No model here was trained on it, so
  it shows what happens on text from somewhere else. The baseline calls
  a third of those sentences neutral, and each of those counts as wrong.
- STS-B is sentence similarity, for models that produce a vector.

### Behaviour checks

A test score says how often a model is right, not why. These are a few
dozen sentences written by hand for this project, in pairs that differ
in one thing, so each row asks one question. They are in
`benchmarks/behaviour.py`, and `python -m benchmarks.behaviour` lists
every case that fails.

<!-- behaviour:start -->
| Question | Baseline |
|---|---|
| One word swapped for its opposite: does the sentiment flip? | 11 of 16 |
| With "not" added: does the sentiment move off where it was? | 8 of 14 |
| A name, number or product changed: does the sentiment stay put? | 11 of 12 |
| A statement with no opinion in it: is it called neutral? | 9 of 12 |
| A plainly named emotion: is it found? | 10 of 12 |
<!-- behaviour:end -->

The baseline counts words and pairs of words, so a sentence with "not"
in it often gets the wrong answer. Closing that gap is what the encoder
is for.

### Can the confidence be trusted?

Every row gets a sentiment and a confidence. A confidence is only
useful if 70% means right about 70% of the time, so after training one
number (a temperature) is fitted on text held out for that purpose, and
the gap between confidence and accuracy is measured on the test sets.
Rows under 50% confidence are marked in an `sx_needs_review` column.

<!-- calibration:start -->
| Test set | Calibration error, as trained | Calibrated | Rows marked for review | Accuracy on those | Accuracy on the rest |
|---|---|---|---|---|---|
| GoEmotions test | 0.175 | 0.084 | 10.8% | 43.3% | 68.5% |
| Amazon polarity test | 0.022 | 0.030 | 1.0% | 51.0% | 91.6% |
<!-- calibration:end -->

One temperature cannot suit every kind of text. It halves the error on
Reddit comments, where the model was far too sure of itself, and costs
a little on product reviews, where it was already close.

### Tone

Two numbers from 0 to 100 on every row. Positivity is the sentiment
probabilities on one scale. Intensity is how forcefully something is
written, whatever its sentiment: half from the emotion the model reads
in it, half from exclamation marks, capitals, stretched words and words
like "extremely". No intensity data fits this project's licence rules,
so nothing in it is fitted. Both are checked against EmoBank, 10,000
sentences that people rated, which is never trained on.

<!-- tone:start -->
| Score | Checked against | Correlation | Bar | Hand written pairs | Status |
|---|---|---|---|---|---|
| Positivity | EmoBank valence | 0.38 | 0.50 |  | experimental |
| Intensity | EmoBank arousal | 0.23 | 0.35 | 13 of 14 | experimental |
<!-- tone:end -->

The bars were set before anything was measured, and both scores miss
theirs, so both are labelled experimental in the report. Intensity does
put the forceful version of a remark above the calm one, which is the
use it is meant for. Neither should be read as a measurement of mood.

## Status

Early, and English only. What works today runs on the baseline models:
TF-IDF features with logistic regression, trained in this repo.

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

MIT. The data every model was trained on, and the checks on its licences, are
listed in `DATA.md`. The final check on those licences has not been done yet.
