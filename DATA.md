# Data

Every model in sentext is trained in this repo on public datasets. This
file lists each one, what it is used for, and the licence its source
states. Revisions are pinned in `training/data.py`.

I only train on data whose stated licence allows the trained weights to be
shipped under MIT. Datasets with a share-alike or non-commercial licence,
or no stated licence, are used for evaluation at most: a score is computed
on them and nothing else.

## Used for training

| Dataset | Used for | Licence as stated | Source |
|---|---|---|---|
| Amazon review polarity | Pretraining text, sentiment | Apache 2.0 (tag on the dataset card) | [fancyzhx/amazon_polarity](https://huggingface.co/datasets/fancyzhx/amazon_polarity) |
| GoEmotions | Pretraining text, emotion, sentiment | Apache 2.0 | [google-research-datasets/go_emotions](https://huggingface.co/datasets/google-research-datasets/go_emotions) |

The Apache 2.0 tag on the Amazon set was put there by whoever uploaded the
card, not by Amazon. I am relying on it as stated and will revisit it
before the first release.

## Used for evaluation only

| Dataset | Used for | Licence as stated | Source |
|---|---|---|---|
| SST-2 (validation split) | Sentiment on text from another domain | Not stated on the card | [stanfordnlp/sst2](https://huggingface.co/datasets/stanfordnlp/sst2) |
| STS Benchmark | Sentence similarity | Not stated on the card | [sentence-transformers/stsb](https://huggingface.co/datasets/sentence-transformers/stsb) |
| EmoBank (commit 248ce2a) | Checking positivity against valence and intensity against arousal. Not downloaded by any script here and not in this repository: `benchmarks/tone.py` says how to fetch it | CC BY-SA 4.0 | [JULIELab/EmoBank](https://github.com/JULIELab/EmoBank) |

## Keeping test data out of training

`training/data.py` collects every text that a benchmark number is computed
on (the validation and test splits above, and the Amazon test split) and
drops any matching document from the pretraining corpus, ignoring case and
spacing. The corpus also loses exact repeats. On the pinned revisions this
is 417,081 held out texts and a corpus of 3,642,325 documents.

More datasets get added here as their loaders land.
