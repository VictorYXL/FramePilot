"""Train the v1.3 recurrent action head from varied demonstrations of display delay."""

import sys, random, copy, json, cv2
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.memory import encode, Memory
from train_loop import GOALS, OUT, DEST


def features(base, rows, rng):
    X = []
    Y = []
    splits = []
    clips = []
    # v1.1 Windows calibration clip, already used to fit the frozen base.
    for r in rows + [dict(items=["短炮"], fold="train", name="windows")]:
        if r["fold"] == "test" or r["items"] != ["短炮"]:
            continue
        windows = r["name"] == "windows"
        if windows:
            cap = cv2.VideoCapture(
                "others/experiments/va/va_v1.1/20261218_202818_208223/screen.mp4"
            )
            try:
                rgb = np.stack(
                    [
                        cv2.resize(
                            cap.read()[1], (256, 144), interpolation=cv2.INTER_AREA
                        )[:, :, ::-1]
                        for _ in range(23)
                    ]
                )
            finally:
                cap.release()
            t = np.arange(len(rgb)) * 50000
            idx = np.arange(len(rgb))
            a, c, b = 150000, 850000, 950000
        else:
            f = np.load(OUT / (r["name"] + ".npz"))
            a, c, b = r["times"]
            rgb = f["rgb"]
            t = f["times"]
            idx = f["idx"][:, -1]
        clips.append(rgb)
        for _ in range(450 if windows else 200):
            dt = rng.choice([12, 15, 18, 22, 25, 30, 35])
            init = rng.randrange(4)
            seq = []
            act = []
            for k in range(init, 5):
                j = int(rng.choice([0, 10000, 20000]))
                if k == 1:
                    n = rng.randint(4, 13)
                    times = np.linspace(
                        a + 110000, c - (150000 if windows else 95000), n
                    )
                    acts = [1] * n
                else:
                    v = [a - 150000, 0, c - j, b - j, b + 130000][k]
                    if windows and k == 2:
                        v = rng.choice([800000, 850000])
                    waits = rng.randrange(4) if k < 4 else 0
                    times = [v] * (1 + waits)
                    acts = [k] + [5] * waits
                seq.extend([int(idx[abs(t - v).argmin()]) for v in times])
                act.extend(acts)
            y = np.full(28, -1)
            y[: len(act)] = act
            hist = [
                tuple(seq[max(i - (h + dt - 1) // dt, 0)] for h in (180, 120, 60, 0))
                for i in range(len(seq))
            ]
            hist.extend([hist[-1]] * (28 - len(hist)))
            X.append(np.array(hist) + sum(map(len, clips[:-1])))
            Y.append(
                np.stack(
                    [
                        np.pad(y, (0, 20), constant_values=-1)[j : j + 28]
                        for j in [max(0, (h * 20 - dt) // dt) for h in range(10)]
                    ],
                    axis=1,
                )
            )
            splits.append(r["fold"] == "val")
    X = np.stack(X)
    u, inv = np.unique(X.reshape(-1, 4), axis=0, return_inverse=True)
    print("unique", len(u))
    fr = torch.tensor(np.concatenate(clips), device="cuda")
    with torch.no_grad():
        seq = torch.cat(
            [
                encode(
                    fr[i],
                    base(fr[i], torch.tensor([GOALS["短炮"]] * len(i), device="cuda")),
                )
                for i in torch.tensor(u, device="cuda").split(48)
            ]
        )
        x = seq[inv.reshape(X.shape[:2])]
    return (
        x,
        torch.tensor(np.stack(Y), device="cuda"),
        torch.tensor(splits, device="cuda"),
    )


def train():
    D = OUT / "recurrent"
    D.mkdir(exist_ok=True)
    torch.manual_seed(82)
    torch._C._set_graph_executor_optimize(False)
    base = torch.jit.load(str(DEST / "policy.pt"), map_location="cuda").eval()
    x, y, valid = features(
        base, json.loads((OUT / "rows.json").read_text()), random.Random(82)
    )
    m = Memory().cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=0.003)
    train = torch.where(~valid)[0]
    best = float("inf")
    for ep in range(65):
        for i in train[torch.randperm(len(train))].split(128):
            z, _ = m(x[i] + torch.randn_like(x[i]) * 0.03)
            loss = F.cross_entropy(
                z[:, :, :3].reshape(-1, 6), y[i, :, :3].flatten(), ignore_index=-1
            ) + 0.2 * F.cross_entropy(z.reshape(-1, 6), y[i].flatten(), ignore_index=-1)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            z, _ = m(x[valid])
            t = y[valid]
            l = F.cross_entropy(
                z[:, :, :3].reshape(-1, 6), t[:, :, :3].flatten(), ignore_index=-1
            ).item()
            if l < best:
                best = l
                state = copy.deepcopy(m.state_dict())
                epoch = ep
            if ep % 10 == 0:
                print(ep, loss.item(), l)
            if ep - epoch >= 10:
                break
    print("selected", epoch, best)
    torch.save(state, D / "memory.pt")


if __name__ == "__main__":
    train()
