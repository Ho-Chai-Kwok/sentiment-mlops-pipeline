"""Small fastText-style PyTorch classifier: learned word embeddings, averaged per text.

Unlike TF-IDF the embeddings are learned, yet the model still trains on a CPU in seconds.
"""

import re
from collections import Counter

import torch
from torch import nn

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
