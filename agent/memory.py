"""Learned temporal action head. One state per task, no device observations."""

import torch
from torch import nn
from torch.nn import functional as F


def encode(rgb, z):
    cur = rgb[:, -1].permute(0, 3, 1, 2).float() / 255.0
    xy = z[:, 0, 6:]
    a = torch.arange(-4, 5, device=xy.device)
    y, x = torch.meshgrid(a, a * 2, indexing="ij")
    grid = 2 * (xy[:, None, None, :] + torch.stack([x / 256, y / 144], -1)) - 1
    crop = F.grid_sample(cur, grid, align_corners=False)
    local = F.avg_pool2d(crop, 3)
    return torch.cat(
        [
            z[:, :, :6].flatten(1),
            local.flatten(1),
            3 * (local - local.mean(1, keepdim=True)).flatten(1),
            F.avg_pool2d(cur, (36, 64)).flatten(1),
        ],
        1,
    )


class Memory(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(162, 96, batch_first=True)
        self.head = nn.Linear(96, 60)

    def forward(self, x, h=None):
        z, h = self.gru(x, h)
        return self.head(z).reshape(z.size(0), z.size(1), 10, 6), h
