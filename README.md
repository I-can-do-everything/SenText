# sentext

Profile a text dataset on your own machine. Point it at a CSV of reviews,
survey answers or support tickets and get back the same file with
sentiment, emotion and tone per row, plus one report covering the themes
in the data and its quality problems.

No API key and no model download. Every model in here is trained in this
repo, from the tokenizer up.

## Status

Early. I am rebuilding this from a small prototype that wrapped four
pretrained models. The plan is:

1. The whole tool working end to end on simple TF-IDF models.
2. A small transformer encoder, pretrained here, measured against those
   models and used only where it does better.

Nothing is released yet.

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
