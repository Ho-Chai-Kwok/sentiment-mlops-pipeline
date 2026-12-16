import pytest

torch = pytest.importorskip("torch")

from sentiment_pipeline.data import Review  # noqa: E402
from sentiment_pipeline.metrics import evaluate  # noqa: E402
from sentiment_pipeline.neural import (  # noqa: E402
    UNK,
    BagOfEmbeddings,
    NeuralClassifier,
    build_vocab,
    encode_batch,
    tokenize,
    train_neural,
)

TRAIN = [Review("great film, loved it", 1), Review("wonderful and moving", 1)] * 10 + [
    Review("boring and far too long", 0),
    Review("terrible acting, awful plot", 0),
] * 10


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


def test_train_neural_separates_clear_examples() -> None:
    model, vocab = train_neural(TRAIN, epochs=20, embed_dim=16)
    with torch.no_grad():
        logits = model(*encode_batch(["loved it, wonderful", "awful and boring"], vocab))
    assert logits.argmax(dim=1).tolist() == [1, 0]


def test_train_neural_is_reproducible_with_a_seed() -> None:
    first, _ = train_neural(TRAIN, epochs=2, embed_dim=8, seed=7)
    second, _ = train_neural(TRAIN, epochs=2, embed_dim=8, seed=7)
    assert torch.equal(first.classifier.weight, second.classifier.weight)


def test_train_neural_rejects_single_label_data() -> None:
    with pytest.raises(ValueError, match="both labels"):
        train_neural([Review("fine", 1), Review("good", 1)])


def test_neural_classifier_returns_probabilities_that_sum_to_one() -> None:
    classifier = NeuralClassifier(*train_neural(TRAIN, epochs=20, embed_dim=16))
    proba = classifier.predict_proba(["loved it, wonderful", "awful and boring"])
    assert proba.shape == (2, 2)
    assert proba.sum(axis=1) == pytest.approx([1.0, 1.0])
    assert classifier.predict(["loved it, wonderful", "awful and boring"]).tolist() == [1, 0]


def test_neural_classifier_works_with_evaluate() -> None:
    classifier = NeuralClassifier(*train_neural(TRAIN, epochs=20, embed_dim=16))
    assert evaluate(classifier, TRAIN).accuracy == 1.0
