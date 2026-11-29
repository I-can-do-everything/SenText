import random
from collections import Counter

import pytest

from sentext.bpe import (
    CLS_ID,
    SEP_ID,
    SPECIAL_TOKENS,
    UNK_ID,
    Tokenizer,
    split_words,
)
from training.bpe_train import choose_alphabet, count_words, train, train_naive

REVIEWS = [
    "The battery lasts all day and the screen is lovely.",
    "Battery died after two weeks. Returned it.",
    "Lovely screen, terrible battery, would not buy again!!",
    "It works. That is all I can say about it.",
    "Shipping was slow but the product itself is great 👍",
    "Not great, not terrible. The lowest setting is the only usable one.",
    "Slower than my old one and the newest update made it worse.",
]


def random_corpus(seed: int, lines: int = 300) -> list[str]:
    """Made up words from a small alphabet, so pairs repeat and counts tie often."""
    rng = random.Random(seed)
    stems = ["".join(rng.choices("abcdest", k=rng.randint(1, 5))) for _ in range(40)]
    endings = ["", "s", "ed", "er", "est", "ing"]
    return [
        " ".join(rng.choice(stems) + rng.choice(endings) for _ in range(rng.randint(3, 12)))
        for _ in range(lines)
    ]


def test_split_words_lowercases_and_separates_punctuation() -> None:
    assert split_words("Great!! Didn't expect THAT.") == [
        "great", "!", "!", "didn", "'", "t", "expect", "that", ".",
    ]  # fmt: skip


def test_split_words_folds_full_width_characters() -> None:
    assert split_words("\uff21\uff22\uff23\u3000\uff11\uff12\uff13") == ["abc", "123"]


def test_split_words_drops_control_characters() -> None:
    assert split_words("good\x02 product\x1b[0m\ttoday") == ["good", "product", "[", "0m", "today"]


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("vocab_size", [40, 90, 400])
def test_fast_trainer_matches_naive_trainer(seed: int, vocab_size: int) -> None:
    word_counts = count_words(random_corpus(seed))
    fast = train(word_counts, vocab_size)
    naive = train_naive(word_counts, vocab_size)
    assert fast.merges == naive.merges
    assert fast.vocab == naive.vocab


def test_fast_trainer_matches_naive_trainer_on_real_text() -> None:
    word_counts = count_words(REVIEWS * 3)
    assert train(word_counts, 200).merges == train_naive(word_counts, 200).merges


def test_training_does_not_depend_on_line_order() -> None:
    lines = random_corpus(7)
    shuffled = lines[:]
    random.Random(1).shuffle(shuffled)
    assert train(count_words(lines), 120).merges == train(count_words(shuffled), 120).merges


def test_vocab_starts_with_special_tokens_and_has_no_duplicates() -> None:
    tokenizer = train(count_words(REVIEWS), 150)
    assert tuple(tokenizer.vocab[:5]) == SPECIAL_TOKENS
    assert len(set(tokenizer.vocab)) == len(tokenizer.vocab)
    assert len(tokenizer) <= 150


def test_stops_early_when_no_pair_repeats() -> None:
    tokenizer = train(Counter({"ab": 1, "cd": 1}), 1000)
    assert tokenizer.merges == []


def test_encode_then_decode_gives_back_the_normalised_text() -> None:
    tokenizer = train(count_words(REVIEWS), 300)
    for text in REVIEWS:
        ids = tokenizer.encode(text)
        assert ids[0] == CLS_ID and ids[-1] == SEP_ID
        assert UNK_ID not in ids
        assert tokenizer.decode(ids) == " ".join(split_words(text))


def test_frequent_words_become_single_tokens() -> None:
    tokenizer = train(count_words(REVIEWS * 5), 300)
    assert len(tokenizer.encode("battery", add_special_tokens=False)) == 1


def test_characters_outside_the_alphabet_become_unk() -> None:
    word_counts = count_words(REVIEWS)
    alphabet = choose_alphabet(word_counts, 20)
    tokenizer = train(word_counts, 200, alphabet_size=20)
    assert "👍" not in alphabet
    assert UNK_ID in tokenizer.encode("great 👍", add_special_tokens=False)
    # A word the tokenizer has never seen still encodes, piece by piece.
    assert UNK_ID not in tokenizer.encode("teat", add_special_tokens=False)


def test_max_length_counts_the_special_tokens() -> None:
    tokenizer = train(count_words(REVIEWS), 300)
    ids = tokenizer.encode(" ".join(REVIEWS), max_length=16)
    assert len(ids) == 16
    assert ids[0] == CLS_ID and ids[-1] == SEP_ID
    assert tokenizer.encode("", max_length=16) == [CLS_ID, SEP_ID]
    with pytest.raises(ValueError):
        tokenizer.encode("anything", max_length=1)


def test_save_and_load_round_trip(tmp_path) -> None:  # type: ignore[no-untyped-def]
    tokenizer = train(count_words(REVIEWS), 300)
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    loaded = Tokenizer.load(path)
    assert loaded.vocab == tokenizer.vocab
    assert loaded.merges == tokenizer.merges
    assert loaded.encode(REVIEWS[0]) == tokenizer.encode(REVIEWS[0])


def test_cache_is_capped_and_does_not_change_results() -> None:
    tokenizer = train(count_words(REVIEWS), 300)
    small = Tokenizer(tokenizer.vocab, tokenizer.merges, cache_size=3)
    for text in REVIEWS:
        assert small.encode(text) == tokenizer.encode(text)
    assert len(small._cache) <= 3


def test_vocab_must_start_with_special_tokens() -> None:
    with pytest.raises(ValueError):
        Tokenizer(["a", "b"], [])
