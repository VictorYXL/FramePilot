"""Supervise remaining action chunks on single-goal demonstrations and feedback delays."""

from pathlib import Path
import json, sys, random, copy, os
import numpy as np
import torch
from torch.nn import functional as F
from train_va12_single import BASE, GOALS, BOX, OUT, clip, features
from va_protocol import pack_feedback

D = Path("others/temp/va12_context")
D.mkdir(exist_ok=True)
WIN = Path("others/experiments/va/va_v0.2")


def win_frames(session):
    folder = WIN / session
    for task in json.loads((folder / "result.json").read_text())["tasks"]:
        yield task, np.load(folder / task["input_trace"])[:, 72:, 128:]


def data():
    rng = random.Random(42)
    for r in json.loads((OUT / "rows.json").read_text()):
        if len(r["items"]) != 1 or r["fold"] == "test":
            continue
        a, c, b = r["times"]
        if c - a < 190000:
            continue
        f = clip(r)
        for _ in range(3 if r["fold"] == "train" else 1):
            first = f(a - rng.randint(0, 140000))
            openview = f(rng.randint(a + 145000, c - 15000))
            after = f(rng.randint(c, min(c + 160000, b - 1)))
            end = f(b + 220000)
            yield r["fold"], first, openview, after, end
    # First Windows recording only. Use observed states, never its failed actions as targets.
    for i, (task, views) in enumerate(win_frames("20261219_150422_004494")):
        if i == 1:
            continue
        for j in range(6):
            yield "train", views[0], views[2 if i != 3 else 1], views[
                3 if i != 3 else 2
            ], views[-1]


@torch.no_grad()
def examples():
    imgs = []
    labels = []
    folds = []
    rng = random.Random(73)
    for fold, first, opened, after, end in data():
        # Annotated event suffixes, including delayed visual response and mid-episode starts.
        for hist, prev, cur, ops in [
            ([], first, first, "bcb"),
            (["B"], first, first, "-cb"),
            (["B"], first, opened, "cb"),
            (["B"], opened, opened, "cb"),
            (["B", "click"], opened, after, "b"),
            (["B", "click", "B"], after, end, ""),
            (["B", "click", "B"], after, after, ""),
            ([], opened, opened, "cb"),
            (["click"], opened, after, "b"),
            (["click", "B"], after, end, ""),
            (["B"], first, end, "-cb"),
            (["B", "click", "B"], end, end, ""),
            (["click", "B"], after, after, ""),
            (["click", "B"], end, end, ""),
            (["B", "click"], opened, opened, "b"),
            (["click"], opened, opened, "b"),
            (["B", "click"], opened, end, ""),
            (["click"], opened, end, ""),
            (["B"], end, opened, "cb"),
            ([], first, opened, "cb"),
        ]:
            imgs.append(pack_feedback(hist, prev, cur))
            labels.append(ops)
            folds.append(fold)
    return imgs, labels, folds


@torch.no_grad()
def build(m):
    imgs, labels, folds = examples()
    g = torch.tensor(list(GOALS.values()), device="cuda")
    boxes = np.array([BOX[k] for k in GOALS])
    centers = ((boxes[:, :2] + boxes[:, 2:]) / 2 - [480, 270]) / 100
    xs = []
    ys = []
    for n in range(0, len(imgs), 8):
        batch = imgs[n : n + 8]
        ims = torch.tensor(np.stack(batch), device="cuda").repeat_interleave(len(g), 0)
        xs.append(features(m, ims, g.repeat(len(batch), 1)))
        z = np.zeros((len(batch), len(g), 12, 4), dtype=np.float32)
        for j, seq in enumerate(labels[n : n + 8]):
            for k, event in enumerate(seq):
                if event == "b":
                    z[j, :, k, 0] = 1
                elif event == "c":
                    z[j, :, k, 1] = 1
                    z[j, :, k, 2:] = centers
        ys.append(torch.tensor(z, device="cuda").flatten(0, 1))
    return torch.cat(xs), torch.cat(ys), np.repeat(folds, len(g)).tolist()


def main():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch._C._set_graph_executor_optimize(False)
    m = torch.jit.load(str(BASE / "policy.pt"), map_location="cuda").eval()
    cache = D / "wide.pt"
    if not cache.exists() or "--refresh" in sys.argv:
        torch.save(build(m), cache)
    x, y, s = torch.load(cache, weights_only=True)
    # Six steps. Two button logits per step, two more for movement and termination.
    # Cursor targets supervise every phase; only the learned movement bit dispatches them.
    boxes = np.array([BOX[k] for k in GOALS])
    targets = torch.tensor(
        ((boxes[:, :2] + boxes[:, 2:]) / 2 - [480, 270]) / 100,
        device=x.device,
        dtype=x.dtype,
    )
    y[:, 6:, 0] = y[:, :6, 2:].norm(dim=-1) > 0
    y[:, 6:, 1] = (y[:, :6, :2].sum(-1).flip(1).cumsum(1).flip(1) == 0).float()
    y[:, :6, 2:] = targets.repeat(len(y) // len(GOALS), 1)[:, None]
    idx = {
        k: torch.tensor(np.flatnonzero(np.array(s) == k), device="cuda") for k in set(s)
    }
    print({k: len(i) for k, i in idx.items()})
    head = m.head
    for p in head.parameters():
        p.requires_grad_(True)
    E = int(os.getenv("EPOCHS", 240))
    opt = torch.optim.AdamW(head.parameters(), lr=float(os.getenv("LR", 0.0015)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, E, eta_min=1e-5)
    w = torch.tensor([6.0, 2.0, 1.0] + [0.3] * 9, device="cuda")[None, :, None]

    def loss(i):
        z = head(x[i]).reshape(-1, 12, 4)
        d = z[:, :6, 2:] - y[i, :6, 2:]
        key = F.binary_cross_entropy_with_logits(
            z[:, :, :2], y[i, :, :2], reduction="none"
        )
        return (
            w[:, :6] * (key[:, :6] + key[:, 6:] + 2 * d.square() + 0.3 * d.abs())
        ).mean()

    best = float("inf")
    for ep in range(E):
        for i in idx["train"][torch.randperm(len(idx["train"]))].split(256):
            opt.zero_grad()
            loss(i).backward()
            opt.step()
        sched.step()
        with torch.no_grad():
            v = loss(idx["val"]).item()
            if v < best:
                best = v
                state = copy.deepcopy(head.state_dict())
                chosen = ep
            if ep % 25 == 0:
                print(ep, v)
    head.load_state_dict(state)
    out = D / os.getenv("RUN", "wide")
    out.mkdir(exist_ok=True)
    print(chosen, best)
    m.save(str(out / "policy.pt"))


if __name__ == "__main__":
    main()
