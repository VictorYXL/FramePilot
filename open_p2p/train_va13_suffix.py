"""Experimental causal action chunks. No device access or release writes."""

import json, copy, torch, numpy as np
from torch.nn import functional as F
from train_va13 import features, pack, OUT, GOALS
from train_basket import BASE

D = OUT.parent / "suffix"
D.mkdir(exist_ok=True)
dt = 100000


def windows(r):
    a, c, b = r["times"]
    path = np.array(r["paths"][0])
    if not a < c < b or np.max(np.abs(np.diff(path, axis=0))) > 600:
        return
    with np.load(OUT / (r["name"] + ".npz")) as f:
        t = f["times"]
        rgb = f["rgb"][f["idx"][:, -1]]

    def frame(u):
        return rgb[max(0, np.searchsorted(t, u, side="right") - 1)]

    blank = np.zeros_like(rgb[0])

    def pos(q):
        return np.stack([np.interp(q, np.linspace(a, c, 9), p) for p in path.T], 1)

    for phase in ([0, 25000, 50000, 75000] if r["fold"] == "train" else [0]):
        start = a - phase
        history = [blank] * 3
        for u in range(start, b + dt * 3, dt):
            x = pack(history + [frame(max(start, u - dt)), frame(u)])
            q = u + np.arange(13) * dt

            def event(v):
                return (q[:-1] <= v) & (v < q[1:])

            target = np.column_stack(
                [event(a) | event(b), event(c), np.diff(pos(q), axis=0) / 100]
            )
            yield x, target, u
            for v in [a, c, b]:
                if u <= v < u + dt:
                    history = history[1:] + [frame(u)]


@torch.no_grad()
def data(m):
    rows = json.loads((OUT / "rows.json").read_text())
    samples = [
        (im, GOALS[r["items"][0]], target, r["fold"], r["name"], u)
        for r in rows
        if len(r["items"]) == 1
        for im, target, u in windows(r)
    ]
    im, g, y, s, names, t = zip(*samples)
    x = torch.cat(
        [
            features(m, i, j)
            for i, j in zip(
                torch.tensor(np.stack(im), device="cuda").split(64),
                torch.tensor(g, device="cuda").split(64),
            )
        ]
    )
    return (
        x,
        torch.tensor(np.stack(y), device="cuda", dtype=torch.float32),
        np.array(s),
        np.array(names),
        np.array(t),
    )


def main():
    torch.manual_seed(42)
    torch._C._set_graph_executor_optimize(False)
    m = torch.jit.load(str(BASE / "policy.pt"), map_location="cuda").eval()
    x, y, s, names, t = data(m)
    idx = {k: torch.tensor(np.flatnonzero(s == k), device="cuda") for k in set(s)}
    print({k: len(i) for k, i in idx.items()})
    head = m.head
    for p in head.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(head.parameters(), lr=0.00025)

    def pred(i):
        return head(x[i]).reshape(-1, 12, 4)

    def loss(i):
        z = pred(i)
        keys = F.binary_cross_entropy_with_logits(
            z[:, :, :2],
            y[i, :, :2],
            reduction="none",
        )
        xy = (z[:, :, 2:] - y[i, :, 2:]).abs()
        return (
            (keys + xy) * torch.linspace(2, 0.25, 12, device="cuda")[None, :, None]
        ).mean() + 0.15 * xy[:, 0].mean()

    @torch.no_grad()
    def report(k, threshold=0):
        i = idx[k]
        z = pred(i)[:, 0]
        p = z[:, :2] > threshold
        v = y[i, 0, :2] > 0
        ok = (p == v).all(1).cpu().numpy()
        ids = names[s == k]
        disp = (z[:, 2:] - y[i, 0, 2:]).cpu().numpy() * 100
        return dict(
            cumulative_error_px=float(
                np.mean([np.linalg.norm(disp[ids == r].sum(0)) for r in set(ids)])
            ),
            episodes=len(set(ids)),
            exact_keys=sum(int(ok[ids == r].all()) for r in set(ids)),
            tp=(p & v).sum(0).tolist(),
            fp=(p & ~v).sum(0).tolist(),
            fn=(~p & v).sum(0).tolist(),
            step_mae=float((z[:, 2:] - y[i, 0, 2:]).abs().mean() * 100),
        )

    results = {"before": report("test")}
    train = idx["train"]
    _, group = np.unique(
        [(r, int(u) % dt) for r, u in zip(names, t)], axis=0, return_inverse=True
    )
    group = torch.as_tensor(group.ravel(), device="cuda", dtype=torch.long)
    best = float("inf")
    for ep in range(80):
        for i in idx["train"][torch.randperm(len(idx["train"]))].split(64):
            opt.zero_grad()
            l = loss(i)
            l.backward()
            opt.step()
        opt.zero_grad()
        diff = pred(train)[:, 0, 2:] - y[train, 0, 2:]
        totals = diff.new_zeros((len(names), 2)).index_add(0, group[train], diff)
        aux = totals[group[train].unique()].square().mean()
        (0.15 * aux).backward()
        opt.step()
        with torch.no_grad():
            score = loss(idx["val"]).item()
            if score < best:
                best = score
                state = copy.deepcopy(head.state_dict())
                chosen = ep
    head.load_state_dict(state)
    results.update(epoch=chosen, val=report("val"), test=report("test"))
    with torch.no_grad():
        i = idx["val"]
        grid = torch.linspace(-5, 5, 201, device=x.device)
        err = ((pred(i)[:, 0, :2, None] > grid) != (y[i, 0, :2, None] > 0)).sum(0)
        threshold = grid[(err + grid.abs() * 0.001).argmin(1)]
        results.update(
            threshold=threshold.sigmoid().tolist(),
            calibrated_val=report("val", threshold),
            calibrated_test=report("test", threshold),
        )
    print(results)
    (D / "metrics.json").write_text(json.dumps(results, indent=2))
    m.save(str(D / "policy.pt"))


if __name__ == "__main__":
    main()
