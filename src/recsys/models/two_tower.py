"""Two-tower retrieval model.

A user tower and an item tower each map their inputs into a shared embedding
space; relevance is the dot product of the L2-normalized tower outputs. Training
uses in-batch sampled-softmax (InfoNCE) with a temperature and optional
known-positive masking. The inference bundle uses precomputed vectors.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional


class Tower(nn.Module):
    """MLP encoder on top of an embedding lookup."""

    def __init__(self, num_ids: int, embedding_dim: int, hidden: list[int], dropout: float):
        super().__init__()
        self.embedding = nn.Embedding(num_ids, embedding_dim)
        nn.init.normal_(self.embedding.weight, std=0.05)

        layers: list[nn.Module] = []
        in_dim = embedding_dim
        for h in hidden:
            layers += [nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = h
        layers.append(nn.Linear(in_dim, embedding_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(ids)
        x = self.mlp(x)
        return functional.normalize(x, dim=-1)


class TwoTower(nn.Module):
    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int = 64,
        user_hidden: list[int] | None = None,
        item_hidden: list[int] | None = None,
        dropout: float = 0.1,
        temperature: float = 0.07,
    ) -> None:
        super().__init__()
        self.temperature = temperature
        self.user_tower = Tower(num_users, embedding_dim, user_hidden or [256, 128], dropout)
        self.item_tower = Tower(num_items, embedding_dim, item_hidden or [256, 128], dropout)

    def forward(self, users: torch.Tensor, items: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u = self.user_tower(users)
        i = self.item_tower(items)
        return u, i

    def info_nce_loss(
        self,
        users: torch.Tensor,
        items: torch.Tensor,
        positive_mask=None,
    ) -> torch.Tensor:

        u, i = self.forward(users, items)

        logits = (u @ i.t()) / self.temperature

        labels = torch.arange(
            u.size(0),
            device=u.device,
        )

        if positive_mask is not None:

            if positive_mask.shape != logits.shape:
                raise ValueError("Invalid positive mask shape")

            # Preserve the designated diagonal positives
            off_diagonal = (
                labels[:, None] != labels[None, :]
            )

            false_negative_mask = (
                positive_mask & off_diagonal
            )

            logits = logits.masked_fill(
                false_negative_mask,
                torch.finfo(logits.dtype).min,
            )

        return functional.cross_entropy(logits, labels)


    @torch.no_grad()
    def item_embeddings(self, item_ids: torch.Tensor) -> torch.Tensor:
        return self.item_tower(item_ids)

    @torch.no_grad()
    def user_embedding(self, user_ids: torch.Tensor) -> torch.Tensor:
        return self.user_tower(user_ids)
