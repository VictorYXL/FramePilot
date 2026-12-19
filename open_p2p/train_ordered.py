"""Train ordered goals on frozen v0.2 features. Run from the workspace root."""

import itertools, random, json, copy, hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from train_va12_single import features, OUT, BOX, clip
from evaluate_basket import SLOTS
from va_protocol import pack_feedback

base = Path("models/va_v0.2")
dest = Path("others/temp/ordered")
dest.mkdir(exist_ok=True, parents=True)
goals = json.loads((base / "goals.json").read_text())
groups = {}
for n in range(1, 4):
    for names in itertools.permutations(goals, n):
        if any(len(set(names).intersection(s)) > 1 for s in SLOTS):
            continue
        row = goals[names[0]].copy()
        for i, name in zip((3, 6), names[1:]):
            row[i] = goals[name][1]
        groups[names] = row


def feedback_views():
    from train_va12_context import WIN

    views = []
    for root in sorted(WIN.glob("20261219_171*")):
        for task in json.loads((root / "result.json").read_text())["tasks"]:
            frames = np.load(root / task["input_trace"])[:, 72:, 128:]
            click = next(
                i
                for i, p in enumerate(task["plans"])
                if any(a["op"] == "click" for a in p["parts"])
            )
            if click:
                views.append((frames[0], [frames[click], frames[click + 1]], frames[0]))
            elif views:
                views.append((views[0][0], [frames[0], frames[1]], views[0][0]))
    return views


def samples(windows=False):
    rng = random.Random(91)
    rows = sum(
        [json.loads((OUT / f).read_text()) for f in ("rows.json", "extra.json")], []
    )
    assert not {r["sid"] for r in rows if r["fold"] == "train"} & {
        r["sid"] for r in rows if r["fold"] != "train"
    }
    for fold in ["train", "val"]:
        views = []
        for r in rows:
            if r["fold"] != fold:
                continue
            a, c, b = r["times"]
            if c - a < 170000:
                continue
            f = clip(r)
            views.append(
                (
                    f(a - 50000),
                    [f(c - 10000)] + [f(min(t + 65000, b - 1)) for t in r["clicks"]],
                    f(b + 220000),
                )
            )
        if windows == "feedback":
            if fold != "train":
                continue
            views = feedback_views()
        elif windows:
            from check_va12_latency import load

            views = [
                (r[4], [r[3]], r[4]) for r in load()[: 11 if fold == "train" else 0]
            ]
            if not views:
                continue
        for names, g in groups.items():
            for _ in range(
                (
                    (8 if len(names) == 1 else 4)
                    if windows
                    else (18 if len(names) == 1 else 8)
                )
                if fold == "train"
                else 2
            ):
                start, frames, end = rng.choice(views)
                if windows == "feedback":
                    frames = frames + [frames[-1]]
                opened = frames[0]
                events = ["B"] + ["click"] * len(names) + ["B"]

                def emit(hist, prev, cur, i, wait=False):
                    y = np.zeros((12, 4), np.float32)
                    for j, op in enumerate(events[i:], int(wait)):
                        y[j, int(op == "click")] = 1
                        if op == "click":
                            box = np.array(BOX[names[i + j - int(wait) - 1]])
                            y[j, 2:] = (box[:2] + box[2:] - [960, 540]) / 200
                            y[j + 6, 0] = 1
                    y[6 + len(events) - i + int(wait), 1] = 1
                    return pack_feedback(hist, prev, cur), g, y, fold == "train"

                yield emit([], start, start, 0)
                yield emit(["B"], start, start, 1, True)
                for offset in (0, 1):
                    prev = opened if offset else start
                    for i in range(1, len(events)):
                        cur = frames[min(i - 1, len(frames) - 1)]
                        yield emit(events[offset:i], prev, cur, i)
                        yield emit(events[offset:i], cur, cur, i)
                        prev = cur
                    for cur in (prev, end):
                        yield emit(events[offset:], prev, cur, len(events))


def main():
    import sys

    augment = "--mix" in sys.argv
    output = dest / "mix" if augment else dest
    feedback = "--feedback" in sys.argv
    if feedback:
        assert augment
        output = dest / "feedback"
    output.mkdir(exist_ok=True)
    torch.manual_seed(73)
    torch.set_num_threads(4)
    torch._C._set_graph_executor_optimize(False)
    m = torch.jit.load(str(base / "policy.pt"), map_location="cuda").eval()
    cache = dest / "features.pt"
    if not cache.exists():
        images, g, y, train = zip(*samples())
        print("samples", len(g))
        x = []
        for i in range(0, len(g), 64):
            a = torch.tensor(np.stack(images[i : i + 64]), device="cuda")
            b = torch.tensor(g[i : i + 64], device="cuda")
            x.append(features(m, a, b))
            if i % 2048 == 0:
                print(i)
        torch.save(
            (
                torch.cat(x),
                torch.tensor(np.stack(y), device="cuda"),
                torch.tensor(train, device="cuda"),
            ),
            cache,
        )
    x, y, train = torch.load(cache, weights_only=True)
    wc = dest / "windows.pt"
    if not wc.exists():
        images, g, labels, _ = zip(*samples(True))
        xx = []
        for i in range(0, len(g), 64):
            a = torch.tensor(np.stack(images[i : i + 64]), device="cuda")
            b = torch.tensor(g[i : i + 64], device="cuda")
            xx.append(features(m, a, b))
            if i % 4096 == 0:
                print("windows", i)
        torch.save(
            (
                torch.cat(xx),
                torch.tensor(np.stack(labels), device="cuda"),
                torch.tensor(g, device="cuda"),
            ),
            wc,
        )
    xx, yy, gg = torch.load(wc, weights_only=True)
    gs = torch.tensor([g for _, g, _, _ in samples()], device="cuda")
    gs = torch.cat([gs, gg])
    x = torch.cat([x, xx])
    y = torch.cat([y, yy])
    train = torch.cat([train, torch.ones(len(xx), device="cuda", dtype=torch.bool)])
    if feedback:
        extra = dest / "feedback.pt"
        if not extra.exists():
            images, g, labels, _ = zip(*samples("feedback"))
            rows = []
            for i in range(0, len(g), 64):
                a = torch.tensor(np.stack(images[i : i + 64]), device="cuda")
                b = torch.tensor(g[i : i + 64], device="cuda")
                rows.append(features(m, a, b))
                if i % 4096 == 0:
                    print("feedback", i)
            torch.save(
                (
                    torch.cat(rows),
                    torch.tensor(np.stack(labels), device="cuda"),
                    torch.tensor(g, device="cuda"),
                ),
                extra,
            )
        fx, fy, fg = torch.load(extra, weights_only=True)
        x = torch.cat([x, fx])
        y = torch.cat([y, fy])
        gs = torch.cat([gs, fg])
        train = torch.cat([train, torch.ones(len(fx), device="cuda", dtype=torch.bool)])
    ids = train.nonzero().flatten()
    params = list(m.head.parameters()) + list(m.task.parameters())
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=0.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 520)

    # Mix visual features within equivalent demonstrated histories across
    # different goals. This discourages memorizing the background for a target.
    if augment:
        from itertools import chain
        from collections import defaultdict

        buckets = defaultdict(list)
        for j, (im, _, target, training) in enumerate(
            chain(samples(), samples(True), samples("feedback") if feedback else [])
        ):
            if training:
                key = (
                    im[0, ::85].tobytes(),
                    target[0, :2].tobytes(),
                    target[6, :2].tobytes(),
                )
                buckets[key].append(j)
        swap = torch.arange(len(x), device="cuda")
        bucket_ids = [torch.tensor(b, device="cuda") for b in buckets.values()]

    def loss(i, mix=False):
        visual = x[i, :1024]
        if mix:
            visual = x[swap[i], :1024]
        z = m.head(torch.cat([visual, m.task(gs[i, None])[:, 0, 0]], 1)).reshape(
            -1, 12, 4
        )
        t = y[i]
        key = F.binary_cross_entropy_with_logits(
            z[:, :, :2], t[:, :, :2], reduction="none"
        )
        d = z[:, :6, 2:] - t[:, :6, 2:]
        return (
            (
                key[:, :6]
                + key[:, 6:]
                + (15 * d.square() + 50 * F.relu(d.abs() - 0.10).square())
                * t[:, 6:, 0:1]
            )
            * weights
        ).mean()

    weights = torch.tensor([10, 0.003, 0.002, 0.001, 0.001, 0.001], device="cuda")[
        None, :, None
    ]
    ids = torch.cat([ids, torch.arange(len(x) - len(xx), len(x), device="cuda")])
    best = float("inf")
    for epoch in range(520):
        if augment:
            for bucket in bucket_ids:
                swap[bucket] = bucket[torch.randperm(len(bucket), device="cuda")]
        for i in ids[torch.randperm(len(ids))].split(1024):
            opt.zero_grad()
            loss(i, augment).backward()
            opt.step()
        sched.step()
        with torch.no_grad():
            v = loss(~train).item()
            if v < best:
                best, state = v, copy.deepcopy(
                    (m.head.state_dict(), m.task.state_dict())
                )
            if epoch % 10 == 0:
                print(epoch, v)
    m.head.load_state_dict(state[0])
    m.task.load_state_dict(state[1])
    m.save(str(output / "policy.pt"))
    (output / "goals.json").write_bytes((base / "goals.json").read_bytes())
    meta = dict(
        protocol="waypoints",
        sha256=hashlib.file_digest(
            (output / "policy.pt").open("rb"), "sha256"
        ).hexdigest(),
        sequences=[dict(names=k, ids=v) for k, v in groups.items() if len(k) > 1],
    )
    (output / "model.json").write_text(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
