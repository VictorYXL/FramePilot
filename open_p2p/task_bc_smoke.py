"""Small offline task-conditioned BC check on the first 90 seconds per session."""

from pathlib import Path
import json, bisect, av, numpy as np, torch
from torch import nn
from concurrent.futures import ThreadPoolExecutor
from prepare_match_bc import CHANNELS

output = Path("others/temp/bc_smoke10")
output.mkdir(exist_ok=True)


def read(p):
    return json.loads(p.read_text())


def examples(sid):
    d = Path("data/20261215_annotation") / sid
    src = d / "source"
    labels = read(d / "extracted/tasks.json")["tasks"]
    segments = read(d / "extracted/segments.json")["segments"]
    frames = []
    for line in open(src / "frames.jsonl"):
        x = json.loads(line)
        if x["pts_us"] > 92000000:
            break
        frames.append(x)
    pts = [x["pts_us"] for x in frames]
    events = []
    for line in open(src / "input_events.jsonl"):
        x = json.loads(line)
        if x["t_us"] > frames[-1]["t_us"]:
            break
        events.append(x)
    times = [x["t_us"] for x in events]
    assert times == sorted(times)
    samples = []
    need = set()
    for t in range(500000, min(90000000, pts[-1] - 125000), 125000):
        u = t / 1e6
        v = u + 0.125
        rows = [
            x
            for x in labels
            if x["location"]["start_t"] < v and x["location"]["end_t"] > u
        ]
        if len(rows) != 1:
            continue
        x = rows[0]
        l = x["location"]
        q = x["quality"]
        g = x["goal"]
        if (
            l["start_t"] > u
            or l["end_t"] < v
            or q["actor"] != "self"
            or q["outcome"] != "success"
            or q["checks"]["alignment"] == "conflict"
        ):
            continue
        if any(val is None for k, val in g["params"].items() if k != "target_id"):
            continue
        ss = [y for y in segments if y["start_t"] < v and y["end_t"] > u]
        if not ss or any(
            y["alive"] != True
            or y["view"] != "self"
            or y["control"] not in ("world", "ui")
            for y in ss
        ):
            continue
        ids = [bisect.bisect_right(pts, t - z) - 1 for z in (250000, 125000, 0)]
        end = bisect.bisect_left(pts, t + 125000)
        if (
            ids[0] < 0
            or any(f["part"] != l["part"] for f in frames[ids[0] : end + 1])
            or max(np.diff(pts[ids[0] : end + 1])) > 60000
        ):
            continue
        a = frames[ids[-1]]["t_us"] + t - pts[ids[-1]]
        target = np.zeros(len(CHANNELS) + 2, np.float32)
        for e in events[
            bisect.bisect_left(times, a) : bisect.bisect_left(times, a + 125000)
        ]:
            if e["type"] == "mouse_move":
                target[-2:] += [e["dx"], e["dy"]]
            elif e["type"] in ("key_down", "mouse_down") and not e.get("repeat"):
                k = e.get("key", "mouse:" + str(e.get("button")))
                if k in CHANNELS:
                    target[CHANNELS.index(k)] = 1
        target[-2:] = np.arcsinh(target[-2:] / 10)
        p = tuple(pts[i] for i in ids)
        need.update(p)
        samples.append((p, json.dumps(g, sort_keys=True, ensure_ascii=False), target))
    images = {}
    with av.open(str(src / "gameplay.mp4")) as stream:
        stream.streams.video[0].thread_count = 3
        for f in stream.decode(video=0):
            ts = round(f.pts * f.time_base * 1000000)
            if ts > 90000000:
                break
            if ts in need:
                images[ts] = f.reformat(
                    width=96, height=72, format="rgb24"
                ).to_ndarray()
    rows = [
        (np.concatenate([images[i] for i in p], axis=2), g, y)
        for p, g, y in samples
        if all(i in images for i in p)
    ]
    print(sid, len(rows), len(samples), flush=True)
    return rows


class Net(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.embed = nn.Embedding(n, 32)
        self.encoder = nn.Sequential(
            nn.Conv2d(9, 32, 5, 3, 2),
            nn.ReLU(),
            nn.Conv2d(32, 48, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(48, 64, 3, 2, 1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 4)),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(800, 192), nn.ReLU(), nn.Linear(192, len(CHANNELS) + 2)
        )

    def forward(self, x, g):
        return self.head(torch.cat([self.encoder(x), self.embed(g)], 1))


if __name__ == "__main__":
    torch.manual_seed(7)
    ids = [s for s, _ in read(Path("others/temp/pilot20/manifest15.json"))[:10]]
    with ThreadPoolExecutor(5) as pool:
        sets = list(pool.map(examples, ids))
    assert all(sets)
    vocab = {
        g: i
        for i, g in enumerate(sorted({g for rows in sets[:8] for _, g, _ in rows}), 1)
    }

    def pack(rows):
        x, g, y = zip(*rows)
        return (
            torch.from_numpy(np.stack(x)).cuda().permute(0, 3, 1, 2).float() / 127.5
            - 1,
            torch.tensor([vocab.get(k, 0) for k in g], device="cuda"),
            torch.from_numpy(np.stack(y)).cuda(),
        )

    train = pack(sum(sets[:8], []))
    dev = pack(sets[8])
    test = pack(sets[9])
    model = Net(len(vocab) + 1).cuda()
    model.embed.weight.data[0].zero_()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)

    def loss(batch):
        x, g, y = batch
        z = model(x, g)
        return nn.functional.binary_cross_entropy_with_logits(
            z[:, :-2], y[:, :-2]
        ) + nn.functional.smooth_l1_loss(z[:, -2:], y[:, -2:])

    @torch.no_grad()
    def score(batch):
        return loss(batch).item()

    stats = dict(
        sessions=ids,
        counts=list(map(len, sets)),
        train_initial=score(train),
        val_initial=score(dev),
    )
    for step in range(300):
        idx = torch.randint(len(train[0]), (64,), device="cuda")
        err = loss([a[idx] for a in train])
        opt.zero_grad()
        err.backward()
        opt.step()
        if step % 100 == 0:
            print(step, err.item(), flush=True)
    stats.update(train_final=score(train), val_final=score(dev), test_final=score(test))
    torch.save(
        dict(weights=model.state_dict(), vocab=vocab, channels=CHANNELS),
        output / "smoke.pt",
    )
    check = Net(len(vocab) + 1).cuda()
    check.load_state_dict(torch.load(output / "smoke.pt", weights_only=True)["weights"])
    with torch.no_grad():
        torch.testing.assert_close(check(*test[:2]), model(*test[:2]))
    assert stats["train_final"] < stats["train_initial"]
    (output / "metrics.json").write_text(json.dumps(stats, indent=2))
    print(stats)
