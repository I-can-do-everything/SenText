# Running the training

The installed tool needs none of this. This is how the models that ship
with it get trained, step by step, on a laptop and on a free Colab GPU.

Everything here is resumable. If a run is interrupted, run the same
command again and it carries on from the last checkpoint.

## What you need

- [uv](https://docs.astral.sh/uv/) and git
- About 8 GB of free disk: the dataset cache, the corpus as text
  (1.6 GB) and as token ids (0.7 GB), and the training environment
- For Colab, a Google account

## 1. Set up

```bash
git clone https://github.com/I-can-do-everything/SenText.git
```

```bash
cd SenText
```

```bash
uv sync --group train
```

```bash
uv run pytest
```

All tests should pass before anything long is started. They include the
two that matter most for a long run: the model can memorise one batch,
and a run that is killed and resumed ends with exactly the same weights
as one that was not.

## 2. Build the corpus

Check that every dataset loads:

```bash
uv run python -m training.data check
```

Build the pretraining text (about 4 minutes, writes `data/corpus.txt`):

```bash
uv run python -m training.data corpus
```

Turn it into token ids (a few minutes, writes `data/corpus.bin`):

```bash
uv run python -m training.data encode
```

You should see 3,642,325 documents and 367,018,284 tokens. The script is
deterministic, so every machine that runs it gets the same file.

The tokenizer is already in the repo
(`src/sentext/assets/models/tokenizer.json`). It only needs retraining if
the corpus or the way text is split changes:

```bash
uv run python -m training.bpe_train data/corpus.txt --max-lines 1500000 --out src/sentext/assets/models/tokenizer.json
```

## 3. Measure the speed

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python -m training.pretrain benchmark --objective mlm
```

This prints tokens per second and how many steps fit in 3.5, 9, 18 and 24
hours on this machine. Pick the number of steps for the time you can
really give it. The learning rate falls to zero at the last step, so a
run that finishes its plan beats a longer plan that gets cut off. Plan
short if unsure.

`PYTORCH_ENABLE_MPS_FALLBACK=1` only matters on a Mac. If the Apple GPU
backend lacks an operation, PyTorch then runs that one on the CPU instead
of stopping.

On a Mac the Apple GPU is only used on macOS 15 or later. On macOS 14,
PyTorch 2.15 crashes on its first operation on the GPU (a long Apple
error starting `NSInvalidArgumentException` and naming `MPSNDArray`), so
the scripts print a note and train on the processor instead. That is
slower than a GPU but not hopeless: an M1 Pro measured 11,503 tokens a
second, 0.97 steps a second, which is about 80,000 steps in 24 hours.

`--device cpu`, `--device mps` or `--device cuda` on any training command
overrides the choice.

## 4. Pretrain: masked language model

Replace 100000 with the step count you picked:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 caffeinate -i uv run python -m training.pretrain train --objective mlm --steps 100000
```

`caffeinate -i` keeps a Mac from going to sleep while the command runs.
Keep it plugged in. On Linux, leave `caffeinate -i` out.

While it runs:

- Checkpoints and the log go to `runs/mlm/`.
- A line is printed every 50 steps and saved to `runs/mlm/log.jsonl`.
  The loss should fall. Every 1,000 steps the line also has
  `validation_masked_accuracy`, the share of hidden tokens it gets right
  on text it has not trained on. That should rise.
- A checkpoint is written to `runs/mlm/last.pt` every 500 steps.
- Ctrl-C stops it cleanly and saves. The same command resumes it.
- The step count is fixed once a run has started. Asking for a different
  number on resume is refused, because the learning rate schedule
  depends on it.

## 5. Pretrain a second way on Colab: replaced token detection

The same script trains with a second method (`--objective rtd`). A small
generator network fills in the hidden tokens and the encoder learns to
say, for every token, whether it is the original or a replacement. The
two runs use the same data and the same encoder shape, so their results
can be compared directly.

Open `notebooks/pretrain_colab.ipynb` in Colab (File, Open notebook,
GitHub, then this repository), set the runtime to a T4 GPU, and run the
cells from the top. The notebook mounts Google Drive and keeps the
checkpoints and the encoded corpus there, so a session that ends early
loses at most 2,000 steps. To carry on, open it again and run every cell.

The log for this method has more columns. The ones to watch:

- `masked_accuracy` is the generator's. It should rise, but slowly; the
  generator is small on purpose.
- `f1` is how well the discriminator finds replaced tokens. Do not judge
  it by accuracy: about nine tokens in ten are originals, so always
  answering "original" scores 90% while finding nothing. `f1` is 0 for
  that case. It can stay near 0 for the first few thousand steps.
- `replaced_share` is the fraction of tokens the generator got wrong.

It also runs anywhere else, for example:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python -m training.pretrain train --objective rtd --steps 100000
```

## 6. Check that it is learning something useful

This can be run at any time, also while training is still going:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python -m training.probe runs/mlm/last.pt
```

It freezes the encoder, trains a plain linear classifier on its output
for two tasks, and does the same with an untrained encoder. It prints
PASS when the pretrained one is clearly better on both. A FAIL after
several thousand steps means something is wrong with pretraining, however
good the loss looks.

## 7. Joint training: sentiment, emotion and similarity together

Pretraining teaches the encoder the language. This step teaches it the
three jobs the tool needs, all at once, starting from a pretraining
checkpoint. It also scores the result on the test sets, alone and mixed
with the TF-IDF baseline, and writes the numbers to
`benchmarks/results.json` next to the baseline's.

For the masked language model checkpoint from step 4:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 caffeinate -i uv run python -m training.joint --checkpoint runs/mlm/last.pt --name mlm
```

For the Colab checkpoint, download `last.pt` from
`MyDrive/sentext/runs/rtd/` on Google Drive, put it at
`runs/rtd/last.pt`, then:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 caffeinate -i uv run python -m training.joint --checkpoint runs/rtd/last.pt --name rtd
```

Each run prints a line every 500 steps with the validation scores, keeps
the best weights it saw, and ends with three lines: the encoder alone,
the hybrid, and the similarity score. The plan allows about an hour and a
quarter per run on the Mac; that is an estimate and has not been timed.

To see what pretraining was worth, train the same thing from random
weights:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 caffeinate -i uv run python -m training.joint --from-scratch --name scratch
```

And for the better of the two checkpoints, two more seeds, so the final
table can show a spread and not a single run (replace `mlm` if `rtd`
won):

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 caffeinate -i uv run python -m training.joint --checkpoint runs/mlm/last.pt --name mlm --seed 1
```

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 caffeinate -i uv run python -m training.joint --checkpoint runs/mlm/last.pt --name mlm --seed 2
```

The trained models are saved under `runs/joint/`. They stay on the
machine; the numbers go in the repo with the next step.

## 8. Export the winner

Pick the run whose hybrid row scores best in `benchmarks/results.json`
and export it (replace `mlm` with its name):

```bash
uv run python -m training.export runs/joint/mlm/model.pt
```

This writes `encoder.onnx` and `encoder.json` into
`src/sentext/assets/models/`, which is where the tool looks. Two versions
are made, one with 32 bit weights and one with 8 bit weights at a quarter
of the size. Both are scored on validation, and the small one is kept
only if it loses at most 1 point on sentiment and emotion and 2 on
similarity. The command prints both sets of scores and which one it kept.

Check that the tool picks it up:

```bash
uv run sentext info
```

```bash
uv run sentext profile src/sentext/assets/sample.csv -o out/
```

The summary should now say `models: encoder (...)`. To compare with the
baseline alone, add `--backend baseline`.

Running the encoder needs onnxruntime, which the training environment
already has. A plain install gets it with `pip install "sentext[encoder]"`.
Without it the tool uses the baseline models and says so.

## 9. Save the results

Checkpoints stay on the machine (`runs/` is not tracked by git). The
logs, the result table and the exported model are small and go in the
repo:

```bash
mkdir -p benchmarks/logs && cp runs/mlm/log.jsonl benchmarks/logs/mlm.jsonl && cp runs/mlm/probe_step*.json benchmarks/logs/
```

The table in the README is generated from `benchmarks/results.json`,
and a test fails if the two disagree. Regenerate it after any run that
adds results:

```bash
uv run python -m benchmarks.table --write
```

```bash
git add benchmarks README.md src/sentext/assets/models && git commit -m "Add training logs, results and the exported encoder" && git push
```

## 10. Rebuild the baseline (only if its data or features change)

The baseline models in the package were trained once and are checked
in. If they are ever retrained, four things have to be redone in this
order, because each reads what the one before wrote:

```bash
uv run python -m training.baselines
```

```bash
uv run python -m training.calibrate
```

```bash
uv run python -m benchmarks.behaviour --write
```

```bash
uv run python -m benchmarks.table --write
```

The first trains and scores the models (about 16 minutes on 4 CPU
cores). The second fits the temperature that makes the confidence
column honest and measures it. The third reruns the behaviour checks.
The last puts all of it into the README. Tests fail if a step is
skipped.
