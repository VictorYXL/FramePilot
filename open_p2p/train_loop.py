"""Windowed OpenP2P imitation. Only RGB history and numeric goal reach the policy."""

import json, cv2
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from prepare_loop import OUT
from train_basket import BASE, GOALS

DEST = Path("models/va_v1.3")
ACTIONS = ["open", "aim", "click", "close", "done", "wait"]
STEPS = 10


def load_data():
    histories = []
    codes = []
    labels = []
    folds = []
    dest = []
    names = []
    cache = []
    for r in json.loads((OUT / "rows.json").read_text()):
        with np.load(OUT / (r["name"] + ".npz")) as z:
            rgb = z["rgb"]
            idx = z["idx"]
            t = z["times"]
            assert (z["frame_us"][idx[:, -1]] <= t).all()
        a, c, b = r["times"]
        horizon = t[:, None] + np.arange(STEPS) * 20000
        # Events are tap intents, widened to tolerate frame and device latency.
        y = np.select(
            [
                horizon <= a,
                horizon < a + 70000,
                horizon < c - 55000,
                horizon <= c + 22000,
                horizon < b - 70000,
                horizon <= b,
                horizon < b + 70000,
                horizon < b + 190000,
            ],
            [0, 5, 1, 2, 5, 3, 5, 4],
            default=-1,
        )
        # Mask the ambiguous tail after the demonstration.
        keep = t < b + 190000
        n = int(keep.sum())
        histories.append(idx[keep] + sum(len(k) for k in cache))
        cache.append(rgb)
        labels.append(y[keep])
        folds.extend([["train", "val", "test"].index(r["fold"])] * n)
        names.extend([r["name"]] * n)
        codes.extend([GOALS[r["items"][0]]] * n)
        dest.extend([np.array(r["paths"][0][-1]) / [960, 540]] * n)
        if r["fold"] == "train":
            # Dwell augmentation: hold a causal view from mid-task until the next
            # command. Never use a post-click image as a click positive.
            extra = []
            for stage, start, stop in [
                (0, a - 160000, a),
                (1, a + 125000, c - 105000),
                (2, c - 40000, c),
                (3, c + 60000, b),
            ]:
                candidates = np.where((t >= start) & (t <= stop))[0]
                if len(candidates) == 0:
                    continue
                for u in candidates[-3:]:
                    for repeat in [1, 2, 3, 4]:
                        history = idx[u].copy()
                        history[-repeat:] = history[-1]
                        extra.append((history, stage))
            if extra:
                histories.append(
                    np.stack([v for v, _ in extra]) + sum(len(k) for k in cache[:-1])
                )
                labels.append(np.array([[stage] * STEPS for _, stage in extra]))
                folds.extend([0] * len(extra))
                names.extend([r["name"]] * len(extra))
                codes.extend([GOALS[r["items"][0]]] * len(extra))
                dest.extend([np.array(r["paths"][0][-1]) / [960, 540]] * len(extra))
    # Additional demonstration: the actual first Shorty visit on Windows.
    # The first open frame is 5. 16-17: highlighted, 19: owned, 20: shop closed.
    cap = cv2.VideoCapture(
        "others/experiments/va/va_v1.1/20261218_202818_208223/screen.mp4"
    )
    demo = []
    for _ in range(24):
        ok, im = cap.read()
        if not ok:
            raise RuntimeError("Windows demonstration unavailable")
        demo.append(
            cv2.cvtColor(
                cv2.resize(im, (256, 144), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2RGB,
            )
        )
    cap.release()
    rng = np.random.default_rng(43)
    for aug in range(10):
        clip = np.clip(
            np.stack(demo) * rng.uniform(0.92, 1.08) + rng.uniform(-6, 6), 0, 255
        ).astype(np.uint8)
        seq = []
        for j in [
            0,
            2,
            3,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            16,
            17,
            19,
            20,
            21,
            22,
        ]:
            seq.append((np.maximum(np.arange(j - 3, j + 1), 0), j))
            if j < 20:
                seq.append(([j] * 4, j))
        for j in (15, 16, 17, 19):
            for depth in [1, 2, 3]:
                seq.append(([j - 1] * (4 - depth) + [j] * depth, j))

        def action(j):
            return 0 if j < 5 else 1 if j < 15 else 2 if j < 19 else 3 if j == 19 else 4

        labels.append(
            np.array(
                [
                    [action(min(22, j + int(h * 0.3))) for h in range(STEPS)]
                    for _, j in seq
                ]
            )
        )
        histories.append(np.array([a for a, _ in seq]) + sum(len(k) for k in cache))
        cache.append(clip)
        names.extend(["windows"] * len(seq))
        codes.extend([GOALS["短炮"]] * len(seq))
        folds.extend([0] * len(seq))
        dest.extend([np.array([0.5, 0.5])] * len(seq))  # ignored for pointer loss
    return (
        torch.tensor(np.concatenate(cache), device="cuda"),
        torch.tensor(np.concatenate(histories), device="cuda"),
        torch.tensor(codes, device="cuda"),
        torch.tensor(np.concatenate(labels), device="cuda"),
        torch.tensor(folds, device="cuda"),
        torch.tensor(np.array(dest), device="cuda", dtype=torch.float32),
        np.array(names),
    )


class Loop(nn.Module):
    def __init__(self):
        super().__init__()
        base = torch.jit.load(str(BASE / "policy.pt"), map_location="cuda").eval()
        for p in base.parameters():
            p.requires_grad_(False)
        self.visual = base.enc.efficientnet_preprocess
        self.project = base.enc.mlp
        self.core = base.core
        self.emb = base.emb
        self.task = base.task
        self.point = nn.Sequential(
            nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 2), nn.Sigmoid()
        )
        self.temporal = nn.Sequential(nn.Linear(1024, 64), nn.LayerNorm(64), nn.GELU())
        self.head = nn.Sequential(
            nn.Linear(4 * 64 + 4 * 12 + 128 + 4 * 16, 192),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(192, STEPS * 6),
        )

    def encode(self, x):
        z = self.visual((x.permute(0, 3, 1, 2).bfloat16() / 255.0).float())
        return self.project(z.reshape(z.size(0), -1))

    def context(self, x, g):
        # Preserve the original 24-slot causal mask; read only four observed frames.
        history = torch.cat([x, x[:, -1:].expand(-1, 20, -1)], 1).unsqueeze(2)
        t = torch.arange(24, device=x.device)
        text = (
            self.emb(g[:, None].expand(-1, 24, -1))
            + self.emb.clock(t)[None, :, None, :]
            + (t == 0)[None, :, None, None] * self.emb.start
        )
        hidden = self.core(
            history, text.contiguous(), x.new_zeros((x.size(0), 24, 8, 1024))
        )
        return F.normalize(
            hidden[:, :4].reshape(x.size(0), 4, -1, 1024).mean(2), dim=-1
        )

    def position(self, g):
        return self.point(self.task(g[:, None])[:, 0, 0])

    def glimpse(self, x, xy):
        # Look around the learned action destination. Never read desktop cursor or labels.
        offsets = torch.tensor(
            [[-0.012, -0.018], [0.012, -0.018], [-0.012, 0.018], [0.012, 0.018]],
            device=x.device,
        )
        grid = 2 * (xy[:, None, :] + offsets) - 1
        z = F.grid_sample(
            x.permute(0, 1, 4, 2, 3).flatten(0, 1).float() / 255.0,
            grid[:, None].expand(-1, 4, -1, -1).flatten(0, 1).unsqueeze(1),
            align_corners=False,
        )
        return z.reshape(x.size(0), 4, 12)

    def decode(self, ctx, patch, g):
        task = self.task(g[:, None])[:, 0, 0]
        # Relative colour and temporal changes in the learned goal region.
        rgb = patch.reshape(-1, 4, 3, 4).mean(-1)
        chroma = rgb - rgb.mean(-1, keepdim=True)
        channels = torch.cat(
            [
                rgb,
                chroma,
                torch.diff(rgb, dim=1, prepend=rgb[:, :1]),
                torch.diff(chroma, dim=1, prepend=chroma[:, :1]),
                rgb.amax(-1, keepdim=True) - rgb.amin(-1, keepdim=True),
                rgb.square(),
            ],
            -1,
        )
        z = torch.cat(
            (
                self.temporal(ctx).flatten(1) * 0.28,
                patch.flatten(1) * 2,
                task * 0.5,
                channels.flatten(1) * 8,
            ),
            1,
        )
        return self.head(z).reshape(-1, STEPS, 6)

    def forward(self, rgb, g):
        x = self.encode(rgb.flatten(0, 1)).reshape(-1, 4, 1024)
        xy = self.position(g)
        logits = self.decode(self.context(x, g), self.glimpse(rgb, xy), g)
        return torch.cat([logits.softmax(-1), xy[:, None, :].expand(-1, STEPS, -1)], 2)


class DenseLoop(Loop):
    """Pool local colour and variation around the predicted endpoint."""

    def __init__(self):
        super().__init__()
        y, x = torch.meshgrid(torch.arange(-5, 6), torch.arange(-8, 9), indexing="ij")
        self.register_buffer("grid", torch.stack([x / 256, y / 144], -1))

    def glimpse(self, x, xy):
        grid = 2 * (xy[:, None, None, :] + self.grid) - 1
        roi = F.grid_sample(
            x.permute(0, 1, 4, 2, 3).flatten(0, 1).float() / 255,
            grid[:, None].expand(-1, 4, -1, -1, -1).flatten(0, 1),
            align_corners=False,
        )
        # Replace isolated pixels with robust spatial summaries.
        center = roi[:, :, 2:-2, 3:-3]
        return torch.stack(
            [
                center.mean((2, 3)),
                roi.mean((2, 3)),
                center.amin((2, 3)),
                center.amax((2, 3)),
            ],
            -1,
        ).reshape(x.size(0), 4, 12)


def train():
    torch.manual_seed(123)
    torch._C._set_graph_executor_optimize(False)
    frames, hist, g, y, fold, dest, names = load_data()
    print("windows", fold.bincount(), flush=True)
    m = DenseLoop().cuda()
    tr = torch.where(fold == 0)[0]
    val = torch.where(fold == 1)[0]
    # Weight each visit equally when fitting pointer destinations.
    first = torch.tensor(np.unique(names, return_index=True)[1], device="cuda")
    first = first[
        (fold[first] == 0) & (first < len(names) - int((names == "windows").sum()))
    ]
    opt = torch.optim.AdamW(m.point.parameters(), lr=0.005)
    for _ in range(600):
        loss = F.smooth_l1_loss(m.position(g[first]), dest[first], beta=0.02)
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(
        "points", m.position(torch.tensor(list(GOALS.values()), device="cuda")).detach()
    )
    with torch.no_grad():
        x = torch.cat([m.encode(a) for a in frames.split(96)])
        print("vision", x.shape)
        all_ids = torch.arange(len(y), device="cuda")
        ctx = torch.cat([m.context(x[hist[i]], g[i]) for i in all_ids.split(48)])
        patches = torch.cat(
            [m.glimpse(frames[hist[i]], m.position(g[i])) for i in all_ids.split(96)]
        )
        # Validation snapshots include cold starts before and after an action.
        # Do not score "done" without history: an identical closed menu can be the start.
        cold = val[(y[val, 0] < 4) & (g[val, 1] == 2)]
        cold_ctx = torch.cat(
            [m.context(x[hist[i, -1:]].expand(-1, 4, -1), g[i]) for i in cold.split(48)]
        )
        cold_patch = patches[cold, -1:].expand(-1, 4, -1)
        print("features", ctx.shape)
    # Oversample the deployed goal only within the training split.
    win = torch.tensor(names == "windows", device="cuda")
    short = (g[:, 1] == 2) & (fold == 0) & ~win
    tr = torch.cat([tr, torch.where(win)[0].repeat(2), torch.where(short)[0].repeat(2)])
    best = 1e6
    weights = torch.tensor([1.0, 1.0, 3.0, 3.0, 1.5, 1.0], device="cuda")

    def objective(z, t):
        loss = F.cross_entropy(
            z.transpose(1, 2), t, ignore_index=-1, weight=weights, reduction="none"
        )
        return (loss * torch.linspace(1, 0.25, STEPS, device="cuda")).mean()

    import copy

    DEST.mkdir(parents=True, exist_ok=True)
    init = copy.deepcopy((m.head.state_dict(), m.temporal.state_dict()))
    best_state = None
    for trial, (dropout, noise) in enumerate([(0.2, 0.0), (0.4, 0.012), (0.5, 0.025)]):
        m.head.load_state_dict(init[0])
        m.temporal.load_state_dict(init[1])
        m.head[2].p = dropout
        torch.manual_seed(456)
        opt = torch.optim.AdamW(
            [*m.head.parameters(), *m.temporal.parameters()], lr=0.001
        )
        trial_best = float("inf")
        for epoch in range(50):
            m.head.train()
            for ids in tr[torch.randperm(len(tr))].split(256):
                patch = patches[ids]
                if noise:
                    shift = torch.randn(len(ids), 1, 1, device="cuda") * noise
                    patch = (
                        patch + shift + torch.randn_like(patch) * noise * 0.25
                    ).clamp(0, 1)
                z = m.decode(ctx[ids], patch, g[ids])
                loss = objective(z, y[ids])
                opt.zero_grad()
                loss.backward()
                opt.step()
            m.eval()
            with torch.no_grad():
                z = m.decode(ctx[val], patches[val], g[val])
                cold_z = m.decode(cold_ctx, cold_patch, g[cold])
                val_loss = objective(z, y[val]).item()
                short_val = g[val, 1] == 2
                short_loss = objective(z[short_val], y[val][short_val]).item()
                cold_loss = F.cross_entropy(
                    cold_z[:, :4].flatten(0, 1),
                    y[cold, 0].repeat_interleave(4),
                    weight=weights,
                ).item()
                score = val_loss + 0.3 * short_loss + 0.25 * cold_loss
                if score < trial_best:
                    trial_best = score
                    last = epoch
                if score < best:
                    best = score
                    chosen = (trial, epoch, val_loss, short_loss, cold_loss)
                    best_state = {
                        n: p.detach().clone()
                        for n, p in m.named_parameters()
                        if p.requires_grad
                    }
                if epoch % 5 == 0:
                    print(
                        "trial", trial, "epoch", epoch, "val", val_loss, "score", score
                    )
                if epoch - last >= 10:
                    break
        print("trial best", trial, last, trial_best)
    print("selected", chosen, best)
    m.load_state_dict(best_state, strict=False)
    with torch.no_grad():
        for k in [1, 2]:
            a = fold == k
            pred = m.decode(ctx[a], patches[a], g[a])[:, 0].argmax(1)
            print("fold", k, (y[a, 0] * 6 + pred).bincount(minlength=36).view(6, 6))
        example = frames[hist[:1]], g[:1]
        mod = torch.jit.trace(m, example, check_trace=False)
        DEST.mkdir(exist_ok=True)
        mod.save(str(DEST / "policy.pt"))
        (DEST / "goals.json").write_text(
            json.dumps({"短炮": GOALS["短炮"]}, ensure_ascii=False), encoding="utf8"
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", type=Path, default=OUT / "candidate")
    DEST = parser.parse_args().dest
    train()
