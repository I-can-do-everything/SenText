"""Byte pair encoding: turning text into token ids.

Only the encoding side lives here, because it has to run inside the installed
tool. Learning the merges from a corpus is in ``training/bpe_train.py``, which
imports the text splitting from this module so the two can never disagree
about what a word is.
"""

from __future__ import annotations

import itertools
import json
import re
import unicodedata
from pathlib import Path

PAD, UNK, CLS, SEP, MASK = "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"
SPECIAL_TOKENS = (PAD, UNK, CLS, SEP, MASK)
PAD_ID, UNK_ID, CLS_ID, SEP_ID, MASK_ID = range(5)

# Appended to the last symbol of every word, so "low" at the end of a word and
# "low" inside "lower" stay different tokens.
END_OF_WORD = "</w>"

# A run of letters, digits and underscores is one word. Anything else that is
# not whitespace (punctuation, an emoji) is a word of its own.
_WORD_RE = re.compile(r"\w+|[^\w\s]")

# URLs and base64 blobs would otherwise fill the cache with one-off entries.
MAX_WORD_CHARS = 64

FORMAT_VERSION = 1


# Control characters (stray escape codes, null bytes) turn up in scraped text.
# They carry no meaning, so they become spaces instead of taking vocabulary slots.
_CONTROL_TO_SPACE = {code: " " for code in [*range(0x20), *range(0x7F, 0xA0)]}


def normalize(text: str) -> str:
    """Fold compatibility characters (full width letters and so on) and lowercase."""
    return unicodedata.normalize("NFKC", text).translate(_CONTROL_TO_SPACE).lower()


def split_words(text: str) -> list[str]:
    """Normalise ``text`` and split it into the words that merges are learned within."""
    return [word[:MAX_WORD_CHARS] for word in _WORD_RE.findall(normalize(text))]


def word_to_symbols(word: str) -> list[str]:
    """Split a word into characters, marking the last one as the end of the word."""
    return [*word[:-1], word[-1] + END_OF_WORD]


class Tokenizer:
    """Encodes text with a learned list of merges.

    ``vocab`` is the list of tokens in id order and must start with the five
    special tokens. ``merges`` is in the order the trainer learned them: an
    earlier merge always wins over a later one.
    """

    def __init__(
        self,
        vocab: list[str],
        merges: list[tuple[str, str]],
        cache_size: int = 200_000,
    ) -> None:
        if tuple(vocab[: len(SPECIAL_TOKENS)]) != SPECIAL_TOKENS:
            raise ValueError("vocab must start with the special tokens, in order")
        if len(set(vocab)) != len(vocab):
            raise ValueError("vocab has duplicate tokens")
        self.vocab = vocab
        self.merges = merges
        self._ids = {token: i for i, token in enumerate(vocab)}
        self._ranks = {pair: rank for rank, pair in enumerate(merges)}
        self._cache: dict[str, tuple[int, ...]] = {}
        self._cache_size = cache_size

    def __len__(self) -> int:
        return len(self.vocab)

    def _merge_word(self, word: str) -> list[str]:
        symbols = word_to_symbols(word)
        while len(symbols) > 1:
            # Of all neighbouring pairs, apply the one that was learned first.
            best_rank = len(self.merges)
            for pair in itertools.pairwise(symbols):
                rank = self._ranks.get(pair, best_rank)
                if rank < best_rank:
                    best_rank = rank
            if best_rank == len(self.merges):
                break
            left, right = self.merges[best_rank]
            merged: list[str] = []
            i = 0
            while i < len(symbols):
                if i + 1 < len(symbols) and symbols[i] == left and symbols[i + 1] == right:
                    merged.append(left + right)
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = merged
        return symbols

    def encode_word(self, word: str) -> tuple[int, ...]:
        """Token ids for one word, as produced by ``split_words``."""
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        ids = tuple(self._ids.get(symbol, UNK_ID) for symbol in self._merge_word(word))
        if len(self._cache) >= self._cache_size:
            # Real text is mostly a small set of common words, so starting
            # over is cheap and keeps memory flat on very large files.
            self._cache.clear()
        self._cache[word] = ids
        return ids

    def encode(
        self,
        text: str,
        max_length: int | None = None,
        add_special_tokens: bool = True,
    ) -> list[int]:
        """Encode ``text``. With special tokens the result is ``[CLS] ... [SEP]``.

        ``max_length`` counts the special tokens, so the result never exceeds it.
        """
        budget = None
        if max_length is not None:
            budget = max_length - (2 if add_special_tokens else 0)
            if budget < 0:
                raise ValueError("max_length is too small to hold the special tokens")
        ids: list[int] = []
        for word in split_words(text):
            ids.extend(self.encode_word(word))
            if budget is not None and len(ids) >= budget:
                del ids[budget:]
                break
        if add_special_tokens:
            return [CLS_ID, *ids, SEP_ID]
        return ids

    def decode(self, ids: list[int]) -> str:
        """Turn ids back into text. Lossy: case and original spacing are gone."""
        pieces = [self.vocab[i] for i in ids if self.vocab[i] not in (PAD, CLS, SEP)]
        return "".join(pieces).replace(END_OF_WORD, " ").strip()

    def save(self, path: str | Path) -> None:
        payload = {
            "version": FORMAT_VERSION,
            "vocab": self.vocab,
            "merges": [list(pair) for pair in self.merges],
        }
        Path(path).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Tokenizer:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("version") != FORMAT_VERSION:
            raise ValueError(f"unsupported tokenizer file version: {payload.get('version')!r}")
        merges = [(str(left), str(right)) for left, right in payload["merges"]]
        return cls([str(token) for token in payload["vocab"]], merges)
