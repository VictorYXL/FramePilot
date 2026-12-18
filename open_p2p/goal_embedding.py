"""Field-specific embeddings for v0.2 goal IDs. No observation or action metadata."""

import torch
from torch import nn


class GoalEmbedding(nn.Module):
    def __init__(self, vocab, output_dim, field_dim=32):
        super().__init__()
        self.fields = tuple(vocab["fields"])
        self.tables = nn.ModuleList(
            nn.Embedding(len(vocab["fields"][key]), field_dim, padding_idx=0)
            for key in self.fields
        )
        self.projection = nn.Linear(
            field_dim * len(self.fields), output_dim, bias=False
        )

    def forward(self, ids):
        """[batch, time, fields] -> [batch, time, 1, output_dim]."""
        if ids.ndim != 3 or ids.size(-1) != len(self.fields):
            raise ValueError("Expected [batch, time, fields]")
        features = torch.cat(
            [table(ids[..., i]) for i, table in enumerate(self.tables)], dim=-1
        )
        return self.projection(features).unsqueeze(2)
