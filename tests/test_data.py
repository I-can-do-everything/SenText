import json
from pathlib import Path

import numpy as np

from sentext.bpe import SEP_ID, Tokenizer
from training.bpe_train import count_words, train
from training.data import (
    amazon_text,
    encode_corpus,
    file_sha256,
    filter_corpus,
    fingerprint,
    meta_path,
    offsets_path,
)

LINES = [
    "The battery lasts all day.",
    "Returned it after a week, the screen flickers.",
    "!!!",
    "Works fine. Nothing more to say about it.",
]


def test_amazon_text_joins_title_and_review() -> None:
    assert amazon_text("Great CD", "Lovely voice.") == "Great CD. Lovely voice."
    assert amazon_text("Really?", "No.") == "Really? No."
    assert amazon_text("", "Just the body.") == "Just the body."
    assert amazon_text(" Two\nlines ", "and  spaces") == "Two lines. and spaces"


def test_fingerprint_ignores_case_and_spacing() -> None:
    assert fingerprint("Great  product!\n") == fingerprint("great product!")
    assert fingerprint("great product!") != fingerprint("great products!")


def test_filter_drops_held_out_repeated_and_tiny_texts() -> None:
    blocked = {fingerprint("this one is in a test set")}
    texts = [
        "A perfectly normal review.",
        "This one  is in a TEST set",
        "a perfectly normal review.",
        "ok",
        "Another normal review.",
    ]
    assert list(filter_corpus(texts, blocked)) == [
        "A perfectly normal review.",
        "Another normal review.",
    ]


def test_encoded_corpus_can_be_read_back_document_by_document(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("\n".join(LINES) + "\n", encoding="utf-8")
    tokenizer = train(count_words(LINES), 120)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    out = tmp_path / "corpus.bin"

    encode_corpus(corpus, tokenizer_path, out, workers=2)

    meta = json.loads(meta_path(out).read_text(encoding="utf-8"))
    assert meta["tokenizer_sha256"] == file_sha256(tokenizer_path)
    assert meta["documents"] == len(LINES)

    tokens = np.fromfile(out, dtype=np.uint16)
    offsets = np.load(offsets_path(out))
    assert len(offsets) == len(LINES) + 1
    assert offsets[0] == 0 and offsets[-1] == len(tokens)
    loaded = Tokenizer.load(tokenizer_path)
    for index, line in enumerate(LINES):
        document = tokens[offsets[index] : offsets[index + 1]].tolist()
        assert document[-1] == SEP_ID
        assert document[:-1] == loaded.encode(line, add_special_tokens=False)
