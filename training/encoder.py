"""The transformer encoder, written out module by module.

Shapes used in the comments: B is the batch size, T the number of tokens in
the longest text of the batch, H the hidden size.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True)
class EncoderConfig:
    vocab_size: int = 16_000
    max_length: int = 128
    # Token vectors are narrower than the hidden size and projected up. The
    # embedding table is the biggest single block of weights, so this halves it.
    embedding_size: int = 128
    hidden_size: int = 256
    layers: int = 4
    heads: int = 4
    feed_forward_size: int = 1024
    dropout: float = 0.1

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


class Linear(nn.Linear):
    """A linear layer that goes round a crash in PyTorch's Apple GPU code.

    On an Apple GPU, PyTorch 2.15 runs ``nn.Linear`` through a routine that
    calls a macOS function older versions of macOS do not have, and the
    whole process dies with an NSInvalidArgumentException. Writing the same
    sum as a matrix product and an addition takes a different route. The
    weights and their names are unchanged, so checkpoints load either way.
    On every other device this is plain ``nn.Linear``.
    """

    def forward(self, input: Tensor) -> Tensor:
        if input.device.type == "mps":
            return matmul_linear(input, self.weight, self.bias)
        return super().forward(input)


def matmul_linear(x: Tensor, weight: Tensor, bias: Tensor | None) -> Tensor:
    """What a linear layer computes, spelt out: x times the weights, plus the bias."""
    out = x @ weight.T
    return out if bias is None else out + bias


class Embeddings(nn.Module):
    """Token id plus position, as one vector per token.

    Kept as its own module because the two networks in replaced token
    detection share one copy of it.
    """

    def __init__(self, config: EncoderConfig) -> None:
        super().__init__()
        self.token = nn.Embedding(config.vocab_size, config.embedding_size)
        self.position = nn.Embedding(config.max_length, config.embedding_size)
        self.norm = nn.LayerNorm(config.embedding_size)
        self.dropout = nn.Dropout(config.dropout)
        nn.init.normal_(self.token.weight, std=0.02)
        nn.init.normal_(self.position.weight, std=0.02)

    def forward(self, ids: Tensor) -> Tensor:
        positions = torch.arange(ids.shape[1], device=ids.device)
        x = self.token(ids) + self.position(positions)
        return self.dropout(self.norm(x))


def attention(query: Tensor, key: Tensor, value: Tensor, keep: Tensor, dropout: float) -> Tensor:
    """Scaled dot product attention.

    query, key, value: (B, heads, T, H / heads). keep: (B, 1, 1, T), True where
    the token is real and False where it is padding.

    Every token scores every other token by the dot product of its query with
    their keys, the scores are turned into weights that sum to one, and the
    result is the weighted average of the values.
    """
    scores = query @ key.transpose(-2, -1) / math.sqrt(query.shape[-1])
    # Padding gets the most negative number the dtype can hold, not minus
    # infinity: a row that is all padding would otherwise come out as NaN.
    scores = scores.masked_fill(~keep, torch.finfo(scores.dtype).min)
    weights = F.dropout(scores.softmax(dim=-1), dropout)
    return weights @ value


class SelfAttention(nn.Module):
    def __init__(self, config: EncoderConfig) -> None:
        super().__init__()
        if config.hidden_size % config.heads:
            raise ValueError("hidden_size must be divisible by heads")
        self.heads = config.heads
        self.query = Linear(config.hidden_size, config.hidden_size)
        self.key = Linear(config.hidden_size, config.hidden_size)
        self.value = Linear(config.hidden_size, config.hidden_size)
        self.out = Linear(config.hidden_size, config.hidden_size)
        self.dropout = config.dropout
        # PyTorch ships a fused version of the same maths that is faster on a
        # GPU. Training uses it; export and the tests can turn it off.
        self.use_fused = True

    def _split(self, x: Tensor) -> Tensor:
        batch, length, hidden = x.shape
        return x.view(batch, length, self.heads, hidden // self.heads).transpose(1, 2)

    def forward(self, x: Tensor, keep: Tensor) -> Tensor:
        query, key, value = (
            self._split(self.query(x)),
            self._split(self.key(x)),
            self._split(self.value(x)),
        )
        dropout = self.dropout if self.training else 0.0
        if self.use_fused:
            mixed = F.scaled_dot_product_attention(
                query, key, value, attn_mask=keep, dropout_p=dropout
            )
        else:
            mixed = attention(query, key, value, keep, dropout)
        batch, _, length, _ = mixed.shape
        return self.out(mixed.transpose(1, 2).reshape(batch, length, -1))


class Block(nn.Module):
    """One layer: attention, then a small feed forward network.

    Each half is wrapped the same way: normalise, transform, add the result
    back onto the input. Adding back (the residual) is what lets gradients
    reach the early layers.
    """

    def __init__(self, config: EncoderConfig) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.hidden_size)
        self.attention = SelfAttention(config)
        self.feed_forward_norm = nn.LayerNorm(config.hidden_size)
        self.feed_forward = nn.Sequential(
            Linear(config.hidden_size, config.feed_forward_size),
            nn.GELU(),
            Linear(config.feed_forward_size, config.hidden_size),
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor, keep: Tensor) -> Tensor:
        x = x + self.dropout(self.attention(self.attention_norm(x), keep))
        x = x + self.dropout(self.feed_forward(self.feed_forward_norm(x)))
        return x


class Encoder(nn.Module):
    """Token ids in, one vector per token out."""

    def __init__(self, config: EncoderConfig, embeddings: Embeddings | None = None) -> None:
        super().__init__()
        self.config = config
        self.embeddings = embeddings if embeddings is not None else Embeddings(config)
        self.project = Linear(config.embedding_size, config.hidden_size)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = nn.LayerNorm(config.hidden_size)
        self.apply(_init_linear)

    def forward(self, ids: Tensor, mask: Tensor) -> Tensor:
        """ids: (B, T) token ids. mask: (B, T), 1 for real tokens and 0 for padding.

        Returns (B, T, H).
        """
        keep = mask.bool()[:, None, None, :]
        x = self.project(self.embeddings(ids))
        for block in self.blocks:
            x = block(x, keep)
        return self.norm(x)

    def set_fused_attention(self, enabled: bool) -> None:
        for block in self.blocks:
            block.attention.use_fused = enabled


def _init_linear(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, std=0.02)
        nn.init.zeros_(module.bias)


def mean_pool(hidden: Tensor, mask: Tensor) -> Tensor:
    """Average the token vectors of each text, ignoring padding. (B, T, H) to (B, H)."""
    weights = mask.unsqueeze(-1).to(hidden.dtype)
    # clamp: a text with no tokens at all must give zeros, not divide by zero.
    return (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)


class MaskedTokenHead(nn.Module):
    """Predicts the original token at a position from its hidden vector.

    The output layer reuses the token embedding table instead of learning a
    second vocabulary sized matrix.
    """

    def __init__(self, config: EncoderConfig, embeddings: Embeddings) -> None:
        super().__init__()
        self.transform = nn.Sequential(
            Linear(config.hidden_size, config.embedding_size),
            nn.GELU(),
            nn.LayerNorm(config.embedding_size),
        )
        self.embeddings = embeddings
        self.bias = nn.Parameter(torch.zeros(config.vocab_size))
        self.apply(_init_linear)

    def forward(self, hidden: Tensor) -> Tensor:
        """hidden: (N, H), only the positions being predicted. Returns (N, vocab)."""
        return self.transform(hidden) @ self.embeddings.token.weight.T + self.bias


def count_parameters(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())
