"""VA v1.2 single-goal rolling action chunks. No device access or release writes."""

from pathlib import Path
import json, copy, torch, numpy as np
from torch.nn import functional as F
from train_va13 import features, pack, OUT, GOALS
from train_basket import BASE

D = Path("others/temp/va12_single")
D.mkdir(exist_ok=True)
dt = 100000


from functools import lru_cache
from evaluate_basket import BOX


@lru_cache(maxsize=2)
def cursor(sid):
    root = Path("data/20261215_annotation") / sid
    size = json.loads((root / "session.json").read_text())["capture"][
        "stored_resolution"
    ]
    with (root / "source/frames.jsonl").open("rb") as f:
        raw = np.array(
            [
                (r["cursor_t_us"], r["cursor_x"], r["cursor_y"])
                for r in map(json.loads, f)
            ],
            dtype=float,
        )
    raw = raw[np.isfinite(raw).all(1)]
    raw = raw[raw[:, 0].argsort()]
    return raw[:, 0], raw[:, 1:] * [960 / size["width"], 540 / size["height"]]


def clip(r):
    with np.load(OUT / (r["name"] + ".npz")) as f:
        stamps, rgb = f["frame_us"], f["rgb"]

    def frame(u):
        j = np.searchsorted(stamps, u, side="right") - 1
        assert j >= 0
        return rgb[j]

    return frame


def windows(r):
    a, c, b = r["times"]
    ts, coords = cursor(r["sid"])
    j = np.searchsorted(ts, c, side="right") - 1
    l, top, right, bottom = BOX[r["items"][0]]
    x, y = coords[j]
    if not (l < x < right and top < y < bottom):
        print("cursor mismatch", r["fold"], r["name"], x, y)
        if r["fold"] == "train":
            return
    frame = clip(r)
    blank = np.zeros_like(frame(a))

    def pos(q):
        out = coords[np.searchsorted(ts, np.minimum(q, c), side="right") - 1].copy()
        out[q <= a] = [480, 270]
        if r["fold"] == "train":
            # Smooth path augmentation with the demonstrated endpoint.
            fraction = np.clip((q - start - dt) / max(dt, c - start - dt), 0.0, 1.0)
            out = np.array([480.0, 270.0]) + (coords[j] - [480.0, 270.0]) * (
                1 - (1 - fraction[:, None]) ** 2
            )
        return out

    for phase in ([0, 25000, 50000, 75000] if r["fold"] == "train" else [0]):
        # Keep the first observation free of displacement in augmented targets.
        start = a - phase
        if r["fold"] == "train" and c < start + dt:
            continue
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


@torch.no_grad()
def rollout(m, threshold, fold="test"):
    # Recorded views stay fixed. Only the action history is predicted.
    rows = [
        r
        for r in json.loads((OUT / "rows.json").read_text())
        if r["fold"] == fold and len(r["items"]) == 1
    ]
    views = [clip(r) for r in rows]
    starts = np.array([r["times"][0] for r in rows])
    stops = np.array([r["times"][2] + 3 * dt for r in rows])
    goals = torch.tensor([GOALS[r["items"][0]] for r in rows], device="cuda")
    hist = [[np.zeros_like(f(a))] * 3 for f, a in zip(views, starts)]
    xy = np.tile([480.0, 270.0], (len(rows), 1))
    errors = []
    initial = np.zeros_like(xy)
    reset_hits = np.zeros(len(rows), bool)
    hits = np.zeros(len(rows), bool)
    traces = [[] for r in rows]
    for offset in range(0, int(max(stops - starts)), dt):
        ids = np.flatnonzero(starts + offset < stops)
        frames = [views[i](starts[i] + offset) for i in ids]
        packed = np.stack(
            [
                pack(hist[i] + [views[i](starts[i] + max(0, offset - dt)), im])
                for i, im in zip(ids, frames)
            ]
        )
        actions = (
            m(
                torch.tensor(packed, device="cuda")
                .permute(0, 3, 1, 2)[:, None]
                .contiguous(),
                goals[ids],
            )[:, 0]
            .cpu()
            .numpy()
        )
        for i, im, z in zip(ids, frames, actions):
            xy[i] += z[2:]
            if offset == 0:
                initial[i] = z[2:]
            for key in np.flatnonzero(z[:2] > threshold):
                if key == 1:
                    l, t, r, b = BOX[rows[i]["items"][0]]
                    errors.append(
                        dict(
                            name=rows[i]["name"],
                            offset_ms=(offset + starts[i] - rows[i]["times"][1]).item()
                            / 1000,
                            point=xy[i].tolist(),
                            outside_px=float(
                                np.linalg.norm(xy[i] - np.clip(xy[i], [l, t], [r, b]))
                            ),
                        )
                    )
                    rx, ry = xy[i] - initial[i]
                    reset_hits[i] = l < rx < r and t < ry < b
                    hits[i] = l < xy[i, 0] < r and t < xy[i, 1] < b
                hist[i] = hist[i][1:] + [im]
                traces[i].append([offset, int(key)])
    (D / (fold + "_clicks.json")).write_text(json.dumps(errors, indent=2))
    (D / (fold + "_trace.json")).write_text(
        json.dumps(dict(zip([r["name"] for r in rows], traces)))
    )
    return dict(
        episodes=len(rows),
        first_motion_px=float(np.mean(np.linalg.norm(initial, axis=1))),
        ordered_hit_without_initial=sum(
            int(h)
            for h, tr in zip(reset_hits, traces)
            if [k for _, k in tr] == [0, 1, 0]
        ),
        ordered_and_hit=sum(
            int(hit) for hit, tr in zip(hits, traces) if [k for _, k in tr] == [0, 1, 0]
        ),
        ordered_events=sum([k for _, k in tr] == [0, 1, 0] for tr in traces),
        exact_events=sum(
            tr
            == [
                [int((v - r["times"][0]) // dt * dt), k]
                for v, k in zip(r["times"], [0, 1, 0])
            ]
            for tr, r in zip(traces, rows)
        ),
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
    opt = torch.optim.AdamW(head.parameters(), lr=0.0004)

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
    # Accumulate each trajectory only through its demonstrated click.
    upto = torch.zeros_like(group, dtype=torch.bool)
    for g in group.unique():
        ids = torch.where(group == g)[0]
        clicks = ids[y[ids, 0, 1] > 0]
        if len(clicks):
            upto[ids[ids <= clicks[0]]] = True

    first = torch.zeros_like(upto)
    first[1:] = group[1:] != group[:-1]
    first[0] = True

    def endpoint(i):
        i = i[upto[i]]
        diff = pred(i)[:, 0, 2:] - y[i, 0, 2:]
        totals = diff.new_zeros((len(names), 2)).index_add(0, group[i], diff)
        a = totals[group[i].unique()]
        start_err = diff[first[i]]
        return a.square().mean() + 2 * start_err.square().mean()

    best = float("inf")
    for ep in range(140):
        for i in idx["train"][torch.randperm(len(idx["train"]))].split(64):
            opt.zero_grad()
            l = loss(i)
            l.backward()
            opt.step()
        opt.zero_grad()
        (0.65 * endpoint(train)).backward()
        opt.step()
        with torch.no_grad():
            score = (loss(idx["val"]) + 0.15 * endpoint(idx["val"])).item()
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
    results["validation_rollout"] = rollout(m, threshold.sigmoid().cpu().numpy(), "val")
    results["rollout"] = rollout(m, threshold.sigmoid().cpu().numpy())
    print(results)
    (D / "metrics.json").write_text(json.dumps(results, indent=2))
    m.save(str(D / "policy.pt"))


if __name__ == "__main__":
    main()
