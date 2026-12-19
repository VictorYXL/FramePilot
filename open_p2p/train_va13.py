"""Fine tune the existing v1.2 TorchScript head, preserving its serialized graph."""

import sys, random, json, copy, cv2
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path("tools/test_va").resolve()))
from va_protocol import pack, channels
from prepare_va13 import OUT
from train_basket import DEST, GOALS


def clips():
    for r in json.loads((OUT / "rows.json").read_text()) + json.loads(
        (OUT / "extra.json").read_text()
    ):
        with np.load(OUT / (r["name"] + ".npz")) as f:
            yield r["fold"], r["items"], f["rgb"][f["idx"][:, -1]], f["times"], [
                r["times"][0],
                *r["clicks"],
                r["times"][-1],
            ]
    for session in (
        "20261218_230256_154642",
        "20261218_231300_753765",
        "20261219_123627_195766",
    ):
        path = Path("others/experiments/va/va_e1") / session / "result.json"
        d = json.loads(path.read_text())
        cap = cv2.VideoCapture(str(path.parent / "screen.mp4"))
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(
                cv2.resize(frame, (256, 144), interpolation=cv2.INTER_AREA)[:, :, ::-1]
            )
        cap.release()
        # Exclude the second task from calibration.
        for task in (d["tasks"][:1] if session.startswith("20261219") else d["tasks"]):
            events = [
                int(1e6 * (task["start_s"] + e["elapsed"]))
                for e in task["events"]
                if e["op"] in ("B", "click")
            ]
            items = [g["params"]["item_id"] for g in task["goal"]]
            yield "train", items, np.stack(frames), np.arange(len(frames)) * 1e6 / d[
                "fps"
            ], events


@torch.no_grad()
def features(m, im, g):
    # Same operators and order as v1.2 base.forward, stopping before head.
    x = m.enc.efficientnet_preprocess(
        (im.permute(0, 3, 1, 2).contiguous().bfloat16() / 255.0).float()
    )
    x = m.enc.mlp(x.reshape(len(im), -1))[:, None, None].expand(-1, 24, -1, -1)
    t = torch.arange(24, device="cuda")
    text = (
        m.emb(g[:, None].expand(-1, 24, -1))
        + m.emb.clock(t)[None, :, None]
        + (t == 0)[None, :, None, None] * m.emb.start
    )
    z = m.core(x, text.contiguous(), x.new_zeros(len(im), 24, 8, 1024))
    f = F.normalize(z[:, 0].reshape(len(im), -1, 1024).float().mean(1), dim=1)
    return torch.cat([2 * f, m.task(g[:, None])[:, 0, 0]], 1)


def visits():
    source = list(clips())
    yield from source
    # Compose compatible ordered visits from distinct training-only clips.
    from observer_policy import SLOTS

    singles = [r for r in source if r[0] == "train" and len(r[1]) == 1]
    for _ in range(70):
        group = random.sample(SLOTS, random.choice([2, 3, 3]))
        parts = [
            random.choice([r for r in singles if r[1][0] in slot]) for slot in group
        ]
        items = []
        frames = []
        times = []
        events = [0]
        offset = 0
        for j, (_, names, rgb, t, (a, c, b)) in enumerate(parts):
            items += names
            start = a if not j else min(c - 10000, a + 100000)
            mask = (t >= start - 250000 if not j else t >= start) & (
                t < c if j < len(parts) - 1 else t <= b + 300000
            )
            if not mask.any():
                break
            frames.append(rgb[mask])
            times.append(t[mask] - start + offset)
            events.append(int(c - start + offset))
            offset = events[-1] + 90000
        if len(frames) == len(parts):
            events.append(events[-1] + b - c)
            yield "train", items, np.concatenate(frames), np.concatenate(times), events


@torch.no_grad()
def dataset(net):
    X = []
    Y = []
    N = []
    S = []
    P = []
    ids = []
    profiles = json.loads((OUT / "progress.json").read_text())
    random.shuffle(profiles)
    used = 0
    for ix, (fold, items, rgb, t, ev) in enumerate(visits()):
        n = len(items)
        goals = torch.tensor([GOALS[k] for k in items], device="cuda")
        im = torch.tensor(rgb[max(0, np.searchsorted(t, ev[0]) - 1)], device="cuda")
        teacher = net.base(
            im.permute(2, 0, 1)[None, None].expand(n, -1, -1, -1, -1).contiguous(),
            goals,
        )[:, :9, 2:].sum(1)
        batch = []
        labels = []
        a, *clicks, b = ev
        blank = np.zeros_like(rgb[0])

        def get(u):
            return rgb[max(0, int(np.searchsorted(t, u, side="right")) - 1)]

        # Each historic tile is an actual pre-input image. No button identity
        # or target status is given to the policy.
        for trial in range((7 if n > 1 else 4) if fold == "train" else 1):
            hist = [blank] * 3

            def sample(frame, label, prior=None):
                batch.append(pack(hist + [frame if prior is None else prior, frame]))
                labels.append(label)

            def press(frame, label, prior=None):
                sample(frame, label, prior)
                hist.pop(0)
                hist.append(frame)
                if fold == "train" and random.random() < 0.65:
                    sample(frame, 2)

            if trial == 0 or (trial <= 3 and n > 1):
                # Sample contiguous trajectories at several observer cadences.
                dt = [40000, 60000, 80000, 50000][trial]

                def nearest(u):
                    return rgb[np.argmin(abs(t - u))]

                prev = nearest(a - 150000)
                press(prev, 0)
                for j, c in enumerate(clicks):
                    end = c - 10000
                    begin = min(end, ev[j] + (120000 if j == 0 else 75000))
                    for u in range(int(begin), int(end), dt):
                        frame = nearest(u)
                        sample(frame, 4 + j, prev)
                        prev = frame
                    frame = nearest(end)
                    sample(frame, 4 + j, prev)
                    press(frame, 1)
                    prev = frame
                frame = nearest(b - 5000)
                press(frame, 0, prev)
                sample(nearest(b + 180000), 3, frame)
                continue
            first = get(a - (random.randint(70000, 215000) if trial else 150000))
            press(first, 0)
            for j, c in enumerate(clicks):
                begin = min(c - 10000, ev[j] + (120000 if j == 0 else 75000))
                end = c - (random.choice([5000, 10000, 15000]) if trial else 10000)
                if fold == "train" and trial:
                    # Include visits that start after the user already opened a menu.
                    if trial == 1 and j == 0:
                        hist = [blank] * 3
                    if trial == 2 and j == 0:
                        for u in [a + 15000, a + 35000]:
                            if u < begin:
                                sample(get(u), 2)
                ticks = np.linspace(
                    begin, end, random.randint(4, 8) if trial else 6, endpoint=False
                )
                if j and fold == "train" and trial:
                    # Time-warp a compatible visual trajectory. Unsupported item IDs
                    # never become action labels, only normalized path progress is used.
                    progress = np.maximum.accumulate(
                        profiles[used % len(profiles)]["progress"]
                    )
                    used += 1
                    ticks = np.unique(begin + np.asarray(progress[:-1]) * (end - begin))
                for u in ticks:
                    if u < end - 15000:
                        sample(
                            get(u),
                            4 + j,
                            get(
                                max(
                                    ev[j] - 5000,
                                    u - random.choice([25000, 40000, 60000]),
                                )
                            ),
                        )
                press(
                    get(end),
                    1,
                    (
                        get(end - random.choice([15000, 40000]))
                        if trial and trial % 3 == 0
                        else None
                    ),
                )
            press(
                get(b - (random.randint(0, 12000) if trial else 5000)),
                0,
                get(clicks[-1] - 10000) if trial % 2 == 0 else None,
            )
            sample(
                get(b + (random.randint(100000, 250000) if trial else 180000)),
                3,
                get(b - 5000) if trial % 2 == 0 else None,
            )
        if len(t) > 1 and t[1] - t[0] > 60000 and fold == "train":
            # Real Windows clips. The recorder clock starts after the initial capture;
            # elapsed includes that capture for the first queue entry.
            offset = max(0, ev[-1] - int(t[-1])) if ev[-1] > t[-1] else 0
            if ev[0] < 1000000:
                offset = round((0.11 if ev[0] < 600000 else 0.09) * 1e6)
            for j in range(32):
                lag = random.randint(10000, 65000)
                delta = offset + lag

                def record_frame(ts):
                    return get(ts - delta)

                hist = [blank] * 3
                start = record_frame(a - random.randint(20000, 100000))
                press(start, 0)
                for k, c in enumerate(clicks):
                    for u in np.linspace(ev[k] + 115000, c - 135000, 5):
                        sample(
                            record_frame(u),
                            4 + k,
                            record_frame(u - random.choice([65000, 130000])),
                        )
                    tip = record_frame(c)
                    sample(tip, 1, record_frame(c - 65000))
                    press(tip, 1)
                press(record_frame(b), 0, record_frame(b - 65000))
                sample(record_frame(b + 180000), 3, record_frame(b + 110000))
        frames = torch.tensor(np.stack(batch), device="cuda").repeat_interleave(n, 0)
        g = goals.repeat(len(batch), 1)
        x = torch.cat(
            [features(net.base, i, j) for i, j in zip(frames.split(64), g.split(64))]
        )
        if ix == 0:
            raw = net.base(frames[:4].permute(0, 3, 1, 2)[:, None].contiguous(), g[:4])
            pred = net.base.head(x[:4]).reshape(-1, 12, 4)
            torch.testing.assert_close(
                pred[:, :, :2].sigmoid(), raw[:, :, :2], atol=0.002, rtol=0.002
            )
        X.append(F.pad(x.reshape(len(batch), n, -1), (0, 0, 0, 3 - n)))
        P.append(F.pad(teacher, (0, 0, 0, 3 - n)).expand(len(batch), -1, -1))
        Y.extend(labels)
        N.extend([n] * len(batch))
        S.extend([fold] * len(batch))
        ids.extend([ix] * len(batch))
    print(
        "training motion samples", used, "distinct profiles", min(used, len(profiles))
    )
    return (
        torch.cat(X),
        torch.cat(P),
        torch.tensor(Y, device="cuda"),
        torch.tensor(N, device="cuda"),
        np.array(S),
        ids,
    )


def train():
    random.seed(42)
    torch.manual_seed(42)
    torch._C._set_graph_executor_optimize(False)
    net = torch.jit.load(str(DEST / "policy.pt"), map_location="cuda").eval()
    cache = OUT.parent / "async/sequence.pt"
    cache.parent.mkdir(exist_ok=True)
    if "--reuse-cache" not in sys.argv or not cache.exists():
        data = dataset(net)
        torch.save((*data[:4], data[4].tolist(), data[5]), cache)
    x, p, y, n, s, ids = torch.load(cache, weights_only=True)
    s = np.array(s)
    # First three additional sessions are development data for this run.
    start = len(json.loads((OUT / "rows.json").read_text()))
    s[np.isin(ids, np.arange(start, start + 3))] = "val"
    print(
        "windows", len(s), [(k, int((s == k).sum())) for k in ("train", "val", "test")]
    )
    # Resume the previously published v1.3 head after deriving position
    # supervision from v1.2. The backbone and all tensor shapes are unchanged.
    previous = torch.jit.load(
        str(OUT.parent / "async/calibration/policy.pt"), map_location="cpu"
    )
    head = net.base.head
    head.load_state_dict(previous.base.head.state_dict())
    for par in head.parameters():
        par.requires_grad_(True)
    opt = torch.optim.AdamW(head.parameters(), lr=0.00007, weight_decay=0.001)
    idx = {k: torch.tensor(np.flatnonzero(s == k), device="cuda") for k in set(s)}
    mask = torch.arange(3, device="cuda")[None, :] < n[:, None]
    table = torch.tensor(
        [channels(i) + [0] * (3 - i) for i in (1, 2, 3)], device="cuda"
    )

    def predict(i):
        z = head(x[i].flatten(0, 1)).reshape(-1, 3, 12, 4)
        avg = (z[:, :, :, 1] * mask[i, :, None]).sum(1) / n[i, None]
        logits = avg.gather(1, table[n[i] - 1]).masked_fill(
            torch.arange(7, device="cuda")[None, :] >= n[i, None] + 4, -1e5
        )
        return logits, z[:, :, :9, 2:].sum(2) * 100

    def loss(i):
        z, xy = predict(i)
        return (
            F.cross_entropy(
                z,
                y[i],
                weight=x.new_tensor([1.0, 0.55, 0.45, 1.0, 1.0, 1.0, 1.0]),
                reduction="none",
            )
            .mul(n[i].float().clamp(max=2))
            .mean()
            + 0.07 * ((xy - p[i])[mask[i]] / 15).square().mean()
        )

    # Give real trajectories more influence than stitched examples.
    real = idx["train"][
        torch.as_tensor(np.array(ids), device="cuda")[idx["train"]] < start + 9
    ]
    training = torch.cat([idx["train"], real, real])
    best = 1e9
    for ep in range(24):
        for i in training[torch.randperm(len(training))].split(128):
            l = loss(i)
            opt.zero_grad()
            l.backward()
            opt.step()
        with torch.no_grad():
            score = loss(idx["val"]).item()
            if score < best:
                best = score
                state = copy.deepcopy(head.state_dict())
                chosen = ep
            if ep % 5 == 0:
                print(ep, score, l.item())
    head.load_state_dict(state)
    with torch.no_grad():
        print("selected", chosen)
        for k, i in idx.items():
            z, xy = predict(i)
            print(
                k,
                "accuracy",
                float((z.argmax(1) == y[i]).float().mean()),
                "mae",
                float((xy - p[i])[mask[i]].abs().mean()),
            )
    # Distill v1.2 coordinates on all visual states, with the classification
    # features frozen. Only the existing linear readout is optimized.
    readout = getattr(head, "2")
    opt = torch.optim.AdamW(readout.parameters(), lr=0.00008, weight_decay=0.0)
    for par in getattr(head, "0").parameters():
        par.requires_grad_(False)
    for ep in range(35):
        for i in training[torch.randperm(len(training))].split(256):
            _, xy = predict(i)
            error = ((xy - p[i])[mask[i]] / 10).square().mean()
            opt.zero_grad()
            error.backward()
            opt.step()
    with torch.no_grad():
        for k, i in idx.items():
            z, xy = predict(i)
            print(
                "distilled",
                k,
                "accuracy",
                float((z.argmax(1) == y[i]).float().mean()),
                "mae",
                float((xy - p[i])[mask[i]].abs().mean()),
            )
    net.save(str(OUT.parent / "async/policy.pt"))


if __name__ == "__main__":
    train()
