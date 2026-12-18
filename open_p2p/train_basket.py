"""Transfer the frozen v1.1 VA to ordered shop visits. Run from project root."""

import json
from pathlib import Path
import torch
from torch import nn
import numpy as np
from prepare_basket import OUT, read

BASE = Path("models/va_v1.1")
DEST = Path("models/va_v1.2")
GOALS = read(BASE / "goals.json")


def split():
    # Preserve v1.1 held-out sessions. Also reserve all four new matches.
    first = read(Path("others/temp/va_v1/rows.json"))
    test = {r["sid"] for r in first[32:39]}
    test.update(
        r["session"] for r in read(Path("others/temp/pilot20/resume20_audit.json"))[16:]
    )
    val = {r["sid"] for r in first[27:32]}
    assert not (test | val) & {
        r["sid"] for r in first[:27] + read(Path("others/temp/va_more/rows.json"))
    }
    return {
        k: [
            x
            for x in read(OUT / "samples.json")
            if ("test" if x["sid"] in test else "val" if x["sid"] in val else "train")
            == k
        ]
        for k in ["train", "val", "test"]
    }


def frame(row):
    return (
        torch.from_numpy(np.load(OUT / (row["name"] + ".npy")))
        .permute(2, 0, 1)[None, None]
        .cuda()
    )


class Visit(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        # Learn goal-conditioned residuals and separate first/subsequent motion profiles.
        self.delta = nn.Embedding(1 + max(v[1] for v in GOALS.values()), 2)
        nn.init.zeros_(self.delta.weight)
        self.profile = nn.Sequential(nn.Linear(3, 24), nn.Tanh(), nn.Linear(24, 8))

    def progress(self, displacement, first):
        features = torch.cat([displacement / 300, first.float().view(-1, 1)], 1)
        return self.profile(features).softmax(1)

    def forward(self, image, goals):
        n = goals.size(0)
        raw = self.base(image.expand(n, -1, -1, -1, -1).contiguous(), goals)
        idx = torch.arange(n, device=goals.device)
        end = raw[:, :9, 2:].sum(1) + self.delta(goals[:, 1])
        distance = end - torch.cat([torch.zeros_like(end[:1]), end[:-1]])
        motion = self.progress(distance, idx == 0).unsqueeze(2) * distance[:, None]
        moves = torch.cat(
            [
                torch.zeros_like(raw[:, :1, 2:]),
                motion,
                torch.zeros_like(raw[:, 9:, 2:]),
            ],
            1,
        )
        # Retain only the opening and closing B from the outermost chunks.
        step = torch.arange(12, device=goals.device)
        keep = ((idx[:, None] == 0) & (step < 8)) | (
            (idx[:, None] == n - 1) & (step > 8)
        )
        return torch.cat(
            [(raw[:, :, 0] * keep).unsqueeze(-1), raw[:, :, 1:2], moves], 2
        )


def train():
    torch.manual_seed(42)
    torch._C._set_graph_executor_optimize(False)
    base = torch.jit.load(str(BASE / "policy.pt"), map_location="cuda").eval()
    for param in base.parameters():
        param.requires_grad_(False)
    net = Visit(base).cuda()
    rows = split()["train"]
    segments = []
    clicks = []
    for row in rows:
        for j, (item, path) in enumerate(zip(row["items"], row["paths"])):
            path = np.array(path)
            distance = path[-1] - path[0]
            if np.linalg.norm(distance) > 60 and np.all(
                (path >= 0) & (path <= [960, 540])
            ):
                segments.append((distance, j == 0, path[1:] - path[0]))
            if item in GOALS:
                clicks.append((row, GOALS[item], path[-1]))

    def tensor(x):
        return torch.as_tensor(np.array(x), device="cuda", dtype=torch.float32)

    d, is_first, target = map(tensor, zip(*segments))
    codes = tensor([x[1] for x in clicks]).long()
    with torch.no_grad():
        predictions = []
        for i in range(0, len(clicks), 16):
            batch = torch.cat([frame(x[0]) for x in clicks[i : i + 16]])
            predictions.append(base(batch, codes[i : i + 16])[:, :9, 2:].sum(1))
        residual = (
            tensor([x[2] for x in clicks]) - tensor([480, 270]) - torch.cat(predictions)
        )
    print(
        len(rows),
        "visits",
        len(clicks),
        "labelled endpoints",
        len(segments),
        "motions",
        int((1 - is_first).sum()),
        "transitions",
    )
    opt = torch.optim.AdamW(
        [
            dict(params=net.profile.parameters(), lr=0.01),
            dict(params=net.delta.parameters(), lr=0.25),
        ],
        weight_decay=0,
    )
    for i in range(250):
        weights = net.progress(d, is_first)
        path = (d[:, None] * weights.unsqueeze(-1)).cumsum(1)
        loss = (path - target).abs().mean()
        offset = net.delta(codes[:, 1])
        loss = (
            loss
            + nn.functional.smooth_l1_loss(offset, residual, beta=10)
            + 0.008 * offset.square().mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i in [0, 249]:
            print(
                i, loss.item(), net.progress(tensor([[200, 0]]), tensor([0])).detach()
            )
    net.eval()
    torch.save(
        dict(profile=net.profile.state_dict(), delta=net.delta.state_dict()),
        OUT / "adapter.pt",
    )
    with torch.no_grad():
        example = (frame(rows[0]), codes[:2])
        compiled = torch.jit.trace(net, example, check_trace=False)
        for n in (1, 2, 3):
            torch.testing.assert_close(
                compiled(example[0], codes[:n]), net(example[0], codes[:n])
            )
        DEST.mkdir(exist_ok=True)
        compiled.save(str(DEST / "policy.pt"))
    (DEST / "goals.json").write_text(
        json.dumps(GOALS, ensure_ascii=False), encoding="utf8"
    )


if __name__ == "__main__":
    train()
