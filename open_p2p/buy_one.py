"""Offline single-item shop imitation, recorded observations only."""

from pathlib import Path
import json, bisect, collections, sys
import numpy as np

out = Path("others/temp/buy_one")
out.mkdir(exist_ok=True, parents=True)
data = Path("data/20261215_annotation")


def read(p):
    return json.loads(p.read_text())


def collect():
    records = []
    for sid, _ in read(Path("others/temp/pilot20/manifest15.json"))[:10]:
        d = data / sid
        items = [
            x
            for x in read(d / "extracted/tasks.json")["tasks"]
            if x["goal"]["task_id"] == "buy"
        ]
        counts = collections.Counter(x["location"]["episode_id"] for x in items)
        clicks = {}
        buttons = []
        for line in open(d / "source/input_events.jsonl"):
            if "mouse_down" in line or ("key_down" in line and '"b"' in line):
                e = json.loads(line)
                if e.get("key") == "b" and not e.get("repeat"):
                    buttons.append(e["t_us"])
                elif e.get("button") in ["left", "right"]:
                    clicks[e["seq"]] = e
        for x in items:
            l = x["location"]
            p = x["goal"]["params"]
            q = x["quality"]
            if (
                counts[l["episode_id"]] != 1
                or q["outcome"] != "success"
                or p["recipient"] != "self"
                or q["actor"] != "self"
                or "conflict" in q["checks"].values()
            ):
                continue
            c = clicks.get(l["seq"][0])
            if not c or c["button"] != "left":
                continue
            t = c["t_us"]
            i = bisect.bisect_left(buttons, t)
            if i == 0 or i == len(buttons):
                continue
            a, b = buttons[i - 1 : i + 1]
            if b - a > 5000000 or sum(a < e["t_us"] < b for e in clicks.values()) != 1:
                continue
            records.append(
                dict(
                    sid=sid,
                    item=p["item_id"],
                    part=l["part"],
                    start=a,
                    click=t,
                    end=b,
                    pts=l["click_t"],
                    id=l["id"],
                    cost=(q["credits_before"] or 0) - (q["credits_after"] or 0),
                )
            )
    (out / "candidates.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2)
    )
    print(collections.Counter(x["item"] for x in records))
    for x in records:
        if x["item"] in ("狂徒", "幻影"):
            print(
                x["sid"][-8:],
                x["item"],
                x["pts"],
                x["cost"],
                (x["end"] - x["start"]) / 1e6,
            )


if __name__ == "__main__" and "collect" in sys.argv:
    collect()


def build():
    import av, cv2

    rows = []
    previews = []
    for r in read(out / "candidates.json"):
        if r["item"] != "短炮" or r["cost"] != 300:
            continue
        src = data / r["sid"] / "source"
        start = r["start"]
        end = r["end"]
        frames = []
        for line in open(src / "frames.jsonl"):
            f = json.loads(line)
            if f["part"] == r["part"] and start - 300000 <= f["t_us"] <= end + 400000:
                frames.append(f)
            if f["t_us"] > end + 400000:
                break
        if len(frames) < 6:
            continue
        ts = [x["t_us"] for x in frames]
        if max(np.diff(ts)) > 60000:
            print("gap", r["pts"])
            continue
        idx = bisect.bisect_right(ts, r["click"]) - 1
        if abs(frames[idx]["pts_us"] / 1e6 - r["pts"]) > 0.05:
            continue
        events = []
        for line in open(src / "input_events.jsonl"):
            x = json.loads(line)
            if x["t_us"] > ts[-1]:
                break
            if x["t_us"] >= ts[0] and x["part"] == r["part"]:
                events.append(x)
        images = {}
        with av.open(str(src / "gameplay.mp4")) as stream:
            v = stream.streams.video[0]
            v.thread_count = 3
            stream.seek(int(frames[0]["pts_us"] / 1e6 / v.time_base), stream=v)
            for frame in stream.decode(v):
                pt = round(frame.pts * frame.time_base * 1e6)
                if pt > frames[-1]["pts_us"]:
                    break
                if pt >= frames[0]["pts_us"]:
                    images[pt] = frame.reformat(
                        width=192, height=144, format="rgb24"
                    ).to_ndarray()
            w, h = v.width, v.height
        seq = []
        xy = []
        ys = []
        for i, f in enumerate(frames[:-1]):
            if f["pts_us"] not in images:
                continue
            seq.append(images[f["pts_us"]])
            xy.append([f["cursor_x"] / w, f["cursor_y"] / h])
            y = np.zeros(4, np.float32)
            for x in events:
                if ts[i] <= x["t_us"] < ts[i + 1]:
                    if x["type"] == "mouse_move":
                        y[2:] += [x["dx"], x["dy"]]
                    if x["t_us"] in (start, end) and x.get("key") == "b":
                        y[0] = 1
                    if x["t_us"] == r["click"] and x.get("button") == "left":
                        y[1] = 1
            ys.append(y)
        y = np.array(ys)
        if len(seq) != len(frames) - 1 or list(y[:, :2].sum(0)) != [2, 1]:
            continue
        print(
            r["sid"][-8:],
            r["pts"],
            len(seq),
            xy[idx],
            np.abs(y[:, 2:]).sum(),
            flush=True,
        )
        previews.append(
            np.hstack([seq[0], seq[idx], seq[min(idx + 3, len(seq) - 1)], seq[-1]])
        )
        r["file"] = str(len(rows)) + ".npz"
        np.savez_compressed(
            out / r["file"], rgb=seq, xy=np.array(xy, np.float32), actions=y
        )
        rows.append(r)
    (out / "windows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    cv2.imwrite(str(out / "check.jpg"), np.vstack(previews)[:, :, ::-1])


if __name__ == "__main__" and "build" in sys.argv:
    build()


def fit():
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.manual_seed(71)
    torch.backends.cudnn.allow_tf32 = True

    class Policy(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Conv2d(3, 16, 5, 3, 2),
                nn.ReLU(),
                nn.Conv2d(16, 32, 3, 2, 1),
                nn.ReLU(),
                nn.Conv2d(32, 32, 3, 2, 1),
                nn.ReLU(),
                nn.Flatten(),
                nn.Linear(32 * 3 * 4, 64),
                nn.ReLU(),
            )
            self.history = nn.GRU(66, 96, batch_first=True)
            self.head = nn.Linear(96, 4)

        def forward(self, frames, cursor):
            z = self.encoder(frames.flatten(0, 1)).reshape(*cursor.shape[:2], 64)
            return self.head(self.history(torch.cat([z, cursor], -1))[0])

    windows = read(out / "windows.json")
    ids = [0, 1, 2, 4, 5, 6, 7, 8, 9, 10]
    samples = {}
    for i in ids:
        npz = np.load(out / windows[i]["file"])
        x, c, y = [
            torch.tensor(npz[k], device="cuda").float()
            for k in ["rgb", "xy", "actions"]
        ]
        x = F.avg_pool2d(x.permute(0, 3, 1, 2), 4) / 127.5 - 1
        a, b = y[:, 0].nonzero().flatten().tolist()
        click = int(y[:, 1].argmax())
        assert a < click < b
        y[:, 2:] = torch.asinh(y[:, 2:] / 10)
        samples[i] = (x, c, y, a, b, click)

    def batch(keys, randomize=False):
        rows = []
        for k in keys:
            x, c, y, a, b, click = samples[k]
            start = max(0, a - (np.random.randint(2, 16) if randomize else 9))
            end = b + 5
            t = torch.arange(start, end, device="cuda")
            rows.append(
                torch.cat(
                    [
                        x[start:end].flatten(1),
                        c[start:end],
                        y[start:end],
                        torch.ones_like(t[:, None]),
                        ((t > a) & (t <= click))[:, None],
                    ],
                    1,
                )
            )
        z = nn.utils.rnn.pad_sequence(rows, batch_first=True)
        return (
            z[:, :, :-8].reshape(*z.shape[:2], 3, 36, 48),
            z[:, :, -8:-6],
            z[:, :, -6:-2],
            z[:, :, -2:],
        )

    def loss(p, y, m):
        cls = F.binary_cross_entropy_with_logits(
            p[:, :, :2],
            y[:, :, :2],
            pos_weight=p.new_tensor([10.0, 20.0]),
            reduction="none",
        )
        motion = F.smooth_l1_loss(p[:, :, 2:], y[:, :, 2:], reduction="none")
        return (
            (cls * m[:, :, :1]).sum() / m[:, :, 0].sum()
            + (motion * m[:, :, 1:]).sum() / m[:, :, 1].sum()
        ) / 2

    @torch.no_grad()
    def evaluate(keys):
        x, c, y, m = batch(keys)
        p = model(x, c)
        result = []
        for i, k in enumerate(keys):
            actual = y[i, :, :2].nonzero().tolist()
            pred = []
            for t in range(int(m[i, :, 0].sum())):
                for j in range(2):
                    if p[i, t, j] > 0 and (not t or p[i, t - 1, j] <= 0):
                        pred.append([t, j])
            mask = m[i, :, 1].bool()
            err = float(
                ((p[i, mask, 2:].sinh() - y[i, mask, 2:].sinh()) * 10).abs().mean()
            )
            result.append(
                dict(
                    window=k,
                    truth=actual,
                    pred=pred,
                    order=[j for t, j in pred] == [0, 1, 0],
                    mouse_mae=err,
                    zero_mae=float((y[i, mask, 2:].sinh() * 10).abs().mean()),
                )
            )
        return dict(loss=loss(p, y, m).item(), rows=result)

    np.random.seed(71)
    for name, keys, steps in [("one", [0], 350), ("multi", ids[:-2], 700)]:
        model = Policy().cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=0.002)
        stats = dict(initial=evaluate(keys), train_ids=keys, val_ids=[9], test_ids=[10])
        best = float("inf")
        for step in range(steps):
            x, c, y, m = batch(keys, randomize=name == "multi")
            err = loss(model(x, c), y, m)
            opt.zero_grad()
            err.backward()
            opt.step()
            if (step + 1) % 25 == 0:
                val = evaluate([9] if name == "multi" else keys)["loss"]
                if val < best:
                    best = val
                    torch.save(
                        dict(model=model.state_dict(), step=step + 1, item="短炮"),
                        out / (name + ".pt"),
                    )
        ck = torch.load(out / (name + ".pt"), weights_only=True)
        model.load_state_dict(ck["model"])
        stats.update(
            step=ck["step"],
            train=evaluate(keys),
            val=evaluate([9]),
            test=evaluate([10]),
        )
        (out / (name + ".json")).write_text(json.dumps(stats, indent=2))
        print(
            name,
            stats["initial"]["loss"],
            stats["train"]["loss"],
            sum(r["order"] for r in stats["train"]["rows"]),
            stats["val"],
            stats["test"],
        )


if __name__ == "__main__" and "fit" in sys.argv:
    fit()
