"""Small fastText-style PyTorch classifier: learned word embeddings, averaged per text.

Unlike TF-IDF the embeddings are learned, yet the model still trains on a CPU in seconds.
"""

import re
from collections import Counter

import numpy as np
import numpy.typing as npt
import torch
from torch import nn

from sentiment_pipeline.data import Review

UNK = 0
_TOKEN = re.compile(r"[a-z0-9']+")


def tokenize(text: str) -> list[str]:
    """Lower-case the text and split it into word tokens."""
    return _TOKEN.findall(text.lower())


def build_vocab(texts: list[str], min_count: int = 1, max_size: int = 20_000) -> dict[str, int]:
    """Map the most frequent tokens to ids from 1 upwards; id 0 is kept for unknown words."""
    counts = Counter(token for text in texts for token in tokenize(text))
    kept = [token for token, n in counts.most_common(max_size) if n >= min_count]
    return {token: index for index, token in enumerate(kept, start=1)}


def encode_batch(texts: list[str], vocab: dict[str, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Flatten token ids for `nn.EmbeddingBag`: one id tensor plus each text's start offset."""
    ids: list[int] = []
    offsets: list[int] = []
    for text in texts:
        offsets.append(len(ids))
        ids.extend(vocab.get(token, UNK) for token in tokenize(text))
    return torch.tensor(ids, dtype=torch.long), torch.tensor(offsets, dtype=torch.long)


class BagOfEmbeddings(nn.Module):
    """Average the word embeddings of each text, then map the average to two class logits."""

    def __init__(self, vocab_size: int, embed_dim: int = 64) -> None:
        super().__init__()
        self.embedding = nn.EmbeddingBag(vocab_size, embed_dim, mode="mean")
        self.classifier = nn.Linear(embed_dim, 2)

    def forward(self, ids: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        logits: torch.Tensor = self.classifier(self.embedding(ids, offsets))
        return logits


def train_neural(
    reviews: list[Review],
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 0.01,
    embed_dim: int = 64,
    seed: int = 42,
) -> tuple[BagOfEmbeddings, dict[str, int]]:
    """Fit a BagOfEmbeddings with Adam and cross-entropy; returns the model and its vocabulary.

    Seeding torch fixes both the initial weights and the shuffled batch order, so runs repeat.
    """
    if len({review.label for review in reviews}) < 2:
        raise ValueError("training data must contain both labels")
    torch.manual_seed(seed)
    texts = [review.text for review in reviews]
    labels = torch.tensor([review.label for review in reviews], dtype=torch.long)
    vocab = build_vocab(texts)
    model = BagOfEmbeddings(vocab_size=len(vocab) + 1, embed_dim=embed_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for _ in range(epochs):
        for batch in torch.split(torch.randperm(len(texts)), batch_size):
            ids, offsets = encode_batch([texts[i] for i in batch.tolist()], vocab)
            optimizer.zero_grad()
            loss = loss_fn(model(ids, offsets), labels[batch])
            loss.backward()
            optimizer.step()
    model.eval()
    return model, vocab


class NeuralClassifier:
    """Wrap a trained model and its vocabulary in the scikit-learn style `predict` interface.

    Exposing `predict` and `predict_proba` lets the existing evaluation and serving code use
    the neural model without knowing about tensors.
    """

    def __init__(self, model: BagOfEmbeddings, vocab: dict[str, int]) -> None:
        self.model = model
        self.vocab = vocab

    def predict_proba(self, texts: list[str]) -> npt.NDArray[np.float64]:
        """Return an (n_texts, 2) array of [negative, positive] probabilities."""
        self.model.eval()
        with torch.no_grad():
            logits = self.model(*encode_batch(list(texts), self.vocab))
        return torch.softmax(logits, dim=1).double().numpy()

    def predict(self, texts: list[str]) -> npt.NDArray[np.int64]:
        """Return the more likely label (0 or 1) for each text."""
        return self.predict_proba(texts).argmax(axis=1)
