"""Learn a byte pair encoding vocabulary from a corpus.

BPE starts with every word split into characters and repeatedly glues together
the most common neighbouring pair, until the vocabulary is the size we want.

The obvious way to do that recounts every pair in the corpus after each merge.
The shipped vocabulary took 15,642 merges over 555,416 distinct words, which
done that way is close to 9 billion word visits in Python. ``train`` instead
keeps the pair counts between merges and only touches the words a merge
actually changes. ``train_naive`` is the obvious way, kept
here because the tests check the fast one against it.

Usage:
    uv run python -m training.bpe_train corpus.txt --out tokenizer.json
"""

from __future__ import annotations

import argparse
import heapq
import itertools
import time
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

from sentext.bpe import SPECIAL_TOKENS, Tokenizer, split_words, word_to_symbols

Pair = tuple[str, str]

# Stands in for any character outside the alphabet. It never takes part in a
# merge, and the tokenizer has no entry for it, so it encodes as [UNK].
UNKNOWN_CHAR = "�"


def count_words(lines: Iterable[str]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for line in lines:
        counts.update(split_words(line))
    return counts


def choose_alphabet(word_counts: Counter[str], size: int) -> set[str]:
    """The ``size`` most common characters. Rare ones would each cost a vocabulary slot."""
    chars: Counter[str] = Counter()
    for word, count in word_counts.items():
        for char in word:
            chars[char] += count
    # Sort by count, then by the character itself, so ties never depend on
    # the order the corpus happened to be read in.
    ranked = sorted(chars.items(), key=lambda item: (-item[1], item[0]))
    return {char for char, _ in ranked[:size]}


def _prepare(
    word_counts: Counter[str], alphabet: set[str]
) -> tuple[list[list[str]], list[int], list[str]]:
    """Split every word into symbols and build the starting vocabulary."""
    words: list[list[str]] = []
    freqs: list[int] = []
    for word, count in sorted(word_counts.items()):
        cleaned = "".join(char if char in alphabet else UNKNOWN_CHAR for char in word)
        words.append(word_to_symbols(cleaned))
        freqs.append(count)
    base = sorted({s for symbols in words for s in symbols if UNKNOWN_CHAR not in s})
    return words, freqs, [*SPECIAL_TOKENS, *base]


def _pairs(symbols: list[str]) -> list[Pair]:
    return [
        (left, right)
        for left, right in itertools.pairwise(symbols)
        if UNKNOWN_CHAR not in left and UNKNOWN_CHAR not in right
    ]


def _apply_merge(symbols: list[str], pair: Pair) -> list[str]:
    left, right = pair
    merged: list[str] = []
    i = 0
    while i < len(symbols):
        if i + 1 < len(symbols) and symbols[i] == left and symbols[i + 1] == right:
            merged.append(left + right)
            i += 2
        else:
            merged.append(symbols[i])
            i += 1
    return merged


def train_naive(
    word_counts: Counter[str],
    vocab_size: int,
    alphabet_size: int = 300,
    min_pair_count: int = 2,
) -> Tokenizer:
    """Reference trainer: recount everything after every merge. Slow, hard to get wrong."""
    words, freqs, vocab = _prepare(word_counts, choose_alphabet(word_counts, alphabet_size))
    merges: list[Pair] = []
    while len(vocab) < vocab_size:
        counts: Counter[Pair] = Counter()
        for symbols, freq in zip(words, freqs, strict=True):
            for pair in _pairs(symbols):
                counts[pair] += freq
        if not counts:
            break
        # Most common pair wins. On a tie, the pair that sorts first.
        best = min(counts, key=lambda pair: (-counts[pair], pair))
        if counts[best] < min_pair_count:
            break
        words = [_apply_merge(symbols, best) for symbols in words]
        merges.append(best)
        vocab.append(best[0] + best[1])
    return Tokenizer(vocab, merges)


def train(
    word_counts: Counter[str],
    vocab_size: int,
    alphabet_size: int = 300,
    min_pair_count: int = 2,
) -> Tokenizer:
    """Fast trainer. Gives exactly the same merges as ``train_naive``."""
    words, freqs, vocab = _prepare(word_counts, choose_alphabet(word_counts, alphabet_size))
    merges: list[Pair] = []

    counts: Counter[Pair] = Counter()
    # Which words might contain a pair. Entries are never removed, so a word
    # listed here may no longer hold the pair; that is checked before merging.
    where: defaultdict[Pair, set[int]] = defaultdict(set)
    for index, symbols in enumerate(words):
        for pair in _pairs(symbols):
            counts[pair] += freqs[index]
            where[pair].add(index)

    # Python's heap pops the smallest item, so counts go in negated. The pair
    # itself is the tie break, which matches train_naive.
    heap: list[tuple[int, Pair]] = [(-count, pair) for pair, count in counts.items()]
    heapq.heapify(heap)

    while len(vocab) < vocab_size and heap:
        negated, best = heapq.heappop(heap)
        current = counts.get(best, 0)
        if current != -negated:
            # A stale entry: the count changed after this was pushed. The
            # up to date entry is already somewhere in the heap.
            continue
        if current < min_pair_count:
            break

        changed: set[Pair] = set()
        for index in where.pop(best, ()):
            symbols = words[index]
            merged = _apply_merge(symbols, best)
            if len(merged) == len(symbols):
                continue
            freq = freqs[index]
            for pair in _pairs(symbols):
                counts[pair] -= freq
                changed.add(pair)
            for pair in _pairs(merged):
                counts[pair] += freq
                where[pair].add(index)
                changed.add(pair)
            words[index] = merged

        for pair in changed:
            count = counts[pair]
            if count > 0:
                heapq.heappush(heap, (-count, pair))
            else:
                del counts[pair]
        merges.append(best)
        vocab.append(best[0] + best[1])

    return Tokenizer(vocab, merges)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("corpus", type=Path, help="text file, one document per line")
    parser.add_argument("--out", type=Path, default=Path("tokenizer.json"))
    parser.add_argument("--vocab-size", type=int, default=16_000)
    parser.add_argument("--alphabet-size", type=int, default=300)
    parser.add_argument("--max-lines", type=int, default=None, help="read only this many lines")
    args = parser.parse_args()

    started = time.perf_counter()
    with args.corpus.open(encoding="utf-8", errors="replace") as handle:
        lines: Iterable[str] = handle
        if args.max_lines is not None:
            lines = (line for _, line in zip(range(args.max_lines), handle, strict=False))
        word_counts = count_words(lines)
    print(f"{len(word_counts):,} distinct words, {sum(word_counts.values()):,} in total")

    tokenizer = train(word_counts, args.vocab_size, args.alphabet_size)
    tokenizer.save(args.out)
    elapsed = time.perf_counter() - started
    print(f"{len(tokenizer):,} tokens, {len(tokenizer.merges):,} merges, {elapsed:.0f}s")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
