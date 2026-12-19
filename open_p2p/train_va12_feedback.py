"""Single-goal VA rollout distillation. Runs in isolation with the stock single-task rollout."""

import os, sys, copy, random
from pathlib import Path

sys.path.insert(0, str(Path("repo/open_p2p").resolve()))
import train_va12_single as base
from train_va12_single import *
import torch
from torch.nn import functional as F

torch.manual_seed(42)
torch._C._set_graph_executor_optimize(False)
torch.set_num_threads(4)
out = Path("others/temp/va12_feedback")
result = out / os.environ.get("RUN", "delayed")
result.mkdir(exist_ok=True, parents=True)
base.D = result
m = torch.jit.load(str(BASE / "policy.pt"), map_location="cuda").eval()
rows = [
    r
    for r in json.loads((OUT / "rows.json").read_text())
    if len(r["items"]) == 1 and r["fold"] in ("train", "val")
]
assert not any(r["fold"] == "test" for r in rows)


@torch.no_grad()
def generate():
    rng = random.Random(42)
    episodes = []
    for r in rows:
        f = clip(r)
        a, c, b = r["times"]
        blank = np.zeros_like(f(a))
        for start in [-80000, -20000, 0]:
            u = a + start
            ts = [
                u,
                u + rng.choice([100000, 120000, 150000]),
                min(b - 10000, u + rng.choice([230000, 270000, 330000])),
            ]
            ts[2] = max(ts[1] + 40000, ts[2])
            ts.extend(
                [ts[2] + rng.choice([100000, 150000]), ts[2] + 230000, ts[2] + 330000]
            )
            if r["fold"] == "val":
                ts = [a + i * 100000 for i in range(6)]
            seq = [f(q) for q in ts]
            history = [blank] * 3
            first = f(u)
            # Model predicts the full sequence suffix. History comes only from the
            # teacher's keyboard and pointer events, as in the deployed image packer.
            views = []
            for j, frame in enumerate(seq):
                views.append(pack(history + [seq[max(0, j - 1)], frame]))
                if j in (0, 1, 2):
                    history = history[1:] + [frame]
            # Add an unchanged post-action view with a no-op before the next chunk.
            views.append(pack([blank, blank, first, first, first]))
            episodes.append((r["fold"], first, views))
            if r["fold"] == "val":
                break
    g = torch.tensor(list(GOALS.values()), device="cuda")
    X = []
    Y = []
    S = []
    for i in range(0, len(episodes), 2):
        eps = episodes[i : i + 2]
        first = torch.tensor(
            np.stack([e[1] for e in eps]), device="cuda"
        ).repeat_interleave(len(g), 0)
        teacher = m(
            first.permute(0, 3, 1, 2)[:, None].contiguous(), g.repeat(len(eps), 1)
        )
        # Time-warp the teacher's first 12 actions into the intervals separated by its button events.
        traces = []
        for d in teacher:
            events = torch.where((d[:, :2] > 0.5).any(-1))[0].tolist()
            assert len(events) == 3
            q = torch.zeros((17, 4), device="cuda")
            begin = 0
            for j, end in enumerate(events):
                q[j, :2] = (d[end, :2] > 0.5).float()
                q[j, 2:] = d[begin : end + 1, 2:].sum(0) / 100
                begin = end + 1
            traces.append(
                torch.stack(
                    [q[j : j + 12] for j in range(6)] + [torch.cat([q[-1:], q[1:12]])]
                )
            )
        y = (
            torch.stack(traces)
            .view(len(eps), len(g), 7, 12, 4)
            .transpose(1, 2)
            .reshape(-1, 12, 4)
        )
        im = torch.tensor(
            np.stack([v for e in eps for v in e[2]]), device="cuda"
        ).repeat_interleave(len(g), 0)
        goals = g.repeat(7 * len(eps), 1)
        X.extend(
            features(m, z, h).detach() for z, h in zip(im.split(48), goals.split(48))
        )
        Y.append(y)
        S.extend(e[0] for e in eps for _ in range(7 * len(g)))
        if i % 40 == 0:
            print("generated", i, len(episodes))
    return torch.cat(X), torch.cat(Y), S


cache = out / "features.pt"
if not cache.exists() or "--refresh" in sys.argv:
    torch.save(generate(), cache)
x, y, s = torch.load(cache, weights_only=True)
print("features", x.shape)
idx = {k: torch.tensor(np.flatnonzero(np.array(s) == k), device="cuda") for k in set(s)}
head = m.head
for p in head.parameters():
    p.requires_grad_(True)
epochs = int(os.environ.get("EPOCHS", "120"))
motion_weight = float(os.environ.get("MOTION_WEIGHT", "1"))
optimizer = torch.optim.AdamW(head.parameters(), lr=0.0008)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=1e-5)
w = torch.tensor([6.0, 2.0, 1.0] + [0.3] * 9, device="cuda")[None, :, None]


def loss(i):
    z = head(x[i]).reshape(-1, 12, 4)
    d = z[:, :, 2:] - y[i, :, 2:]
    return (
        w
        * (
            F.binary_cross_entropy_with_logits(
                z[:, :, :2], y[i, :, :2], reduction="none"
            )
            + (2 * d.square() + 0.5 * d.abs())
            * torch.where(
                y[i, :, 2:].norm(dim=-1, keepdim=True) > 0.25, motion_weight, 1.0
            )
        )
    ).mean()


best = float("inf")
for ep in range(epochs):
    ids = idx["train"]
    for i in ids[torch.randperm(len(ids))].split(128):
        optimizer.zero_grad()
        l = loss(i)
        l.backward()
        optimizer.step()
    sched.step()
    with torch.no_grad():
        v = loss(idx["val"]).item()
        if v < best:
            best = v
            state = copy.deepcopy(head.state_dict())
            chosen = ep
    if ep % 20 == 0:
        print(ep, v)
head.load_state_dict(state)
results = {"epoch": chosen, "loss": best, "threshold": [0.5, 0.5]}
for fold in ("val", "test"):
    results[fold] = rollout(m, np.array(results["threshold"]), fold)
    print(fold, results[fold])
original = base.clip


def frozen(r):
    frame = original(r)(r["times"][0])
    return lambda _: frame


base.clip = frozen
base.D = result / "frozen"
base.D.mkdir(exist_ok=True)
results["frozen"] = rollout(m, np.array(results["threshold"]), "test")
tr = json.loads((base.D / "test_trace.json").read_text())
results["frozen"]["any_click"] = sum(
    any(k == 1 for _, k in actions) for actions in tr.values()
)
print("frozen", results["frozen"])
(result / "metrics.json").write_text(json.dumps(results, indent=2))
m.save(str(result / "policy.pt"))
