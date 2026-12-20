# Changelog

## 0.1.0 (not released)

What is in the package at this point, for a first release.

- Reads CSV, TSV and JSONL. Writes the same rows back with nine new `sx_`
  columns, a report to open in a browser, and the report's numbers as JSON.
- Sentiment, emotion, positivity and intensity per row, from models trained in
  this repository (TF-IDF with logistic regression). The sentiment confidence is
  calibrated and rows under 50% are marked in `sx_needs_review`.
- Themes by k-means on content words, keywords, data quality flags, sentiment by
  month.
- `sentext profile`, `text`, `sample`, `serve` and `info`. A demo web app with
  upload limits, one job at a time and results deleted after a few minutes, and a
  `Dockerfile` for it.
- An optional transformer encoder, run with onnxruntime and blended with the
  baseline only where it measures better. **No trained encoder is included yet.**
  Everything needed to train, export and check one is in `training/`.
- Benchmarks, behaviour checks, calibration and tone checks, all generated from
  `benchmarks/results.json` into this README.

### Known limits

- English only.
- Positivity and intensity are labelled experimental: both miss the bars set for
  them against EmoBank (0.38 against 0.50 for positivity, 0.23 against 0.35 for
  intensity).
- Politeness is not built.
- The baseline gets 8 of 14 negation checks right.
