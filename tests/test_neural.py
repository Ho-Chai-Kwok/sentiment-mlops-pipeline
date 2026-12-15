import pytest

torch = pytest.importorskip("torch")

from sentiment_pipeline.neural import (  # noqa: E402
    UNK,
    BagOfEmbeddings,
    build_vocab,
    encode_batch,
    tokenize,
)


def test_tokenize_lowercases_and_drops_punctuation() -> None:
    assert tokenize("Great film, didn't LOVE it!") == ["great", "film", "didn't", "love", "it"]


def test_build_vocab_orders_by_frequency_and_applies_min_count() -> None:
    vocab = build_vocab(["good good film", "good plot"], min_count=2)
    assert vocab == {"good": 1}
    assert UNK not in vocab.values()


def test_encode_batch_returns_flat_ids_and_offsets() -> None:
    ids, offsets = encode_batch(["good film", "unseen good"], {"good": 1, "film": 2})
    assert ids.tolist() == [1, 2, UNK, 1]
    assert offsets.tolist() == [0, 2]


def test_model_returns_two_logits_per_text() -> None:
    vocab = build_vocab(["good film", "bad plot"])
    model = BagOfEmbeddings(vocab_size=len(vocab) + 1, embed_dim=8)
    logits = model(*encode_batch(["good film", "bad", ""], vocab))
    assert logits.shape == (3, 2)
