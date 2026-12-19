"""Correct reviewed visual feedback with goal relabeling and replay."""

from train_ordered import dest, groups, BOX, features, torch, np, json, hashlib, F
from pathlib import Path

torch.manual_seed(22)
torch.set_num_threads(4)
torch._C._set_graph_executor_optimize(False)
source = dest / "feedback/dynamic/refine"
out = dest / "keep"
out.mkdir(exist_ok=True)
m = torch.jit.load(str(source / "policy.pt"), map_location="cuda").eval()
data = []
for stamp in ["20261219_182550_358870", "20261219_182612_857248"]:
    root = Path("others/experiments/va/va_v0.3") / stamp
    for task in json.loads((root / "result.json").read_text())["tasks"]:
        if task["queue_index"] == 6:
            continue
        names = tuple(g["params"]["item_id"] for g in task["goal"])
        for j, (im, p) in enumerate(
            zip(np.load(root / task["input_trace"]), task["plans"], strict=True)
        ):
            h = p["executed"]
            op = p["parts"][-1]["op"] if p["parts"] else p["op"]
            if (
                stamp.startswith("20261219_182550")
                and task["queue_index"] == 1
                and j == 1
            ):
                op = "wait"
            data.append((im, names, h.count("click"), op))
ims, g, y = [], [], []


def add(im, k, i, op):
    target = [
        float(op == "B"),
        float(op == "click"),
        float(op == "click"),
        float(op == "done"),
        0.0,
        0.0,
    ]
    if op == "click":
        b = np.array(BOX[k[i]])
        target[-2:] = (b[:2] + b[2:] - [960, 540]) / 200
    ims.append(im)
    g.append(groups[k])
    y.append(target)


for row in data:
    add(*row)
for im, names, i, op in data:
    if op not in ("wait", "click"):
        continue
    for k in groups:
        if len(k) > i:
            add(im, k, i, op)
a = torch.cat(
    [
        features(
            m,
            torch.tensor(np.stack(ims[j : j + 64]), device="cuda"),
            torch.tensor(g[j : j + 64], device="cuda"),
        )
        for j in range(0, len(g), 64)
    ]
)
t = torch.tensor(y, device="cuda", dtype=torch.float32)
x, pool, goal, targets, tr = torch.load(source / "x.pt", weights_only=True)
with torch.no_grad():
    replay = torch.cat(
        [
            x[pool[tr, :6].flatten()],
            m.task(goal[tr, None])[:, 0, 0].repeat_interleave(6, 0),
        ],
        1,
    )
    from align_ordered import collect
    import random

    rng = random.Random(8)
    records = [im for im, (_, _, training) in collect().items() if training]
    anchor = []
    for j in range(0, len(records), 64):
        batch = records[j : j + 64]
        frames = np.stack(
            [np.frombuffer(im, np.uint8).reshape(144, 256, 3) for im in batch]
        )
        anchor.append(
            features(
                m,
                torch.tensor(frames, device="cuda"),
                torch.tensor(
                    rng.choices(list(groups.values()), k=len(batch)), device="cuda"
                ),
            )
        )
    replay = torch.cat([replay, torch.cat(anchor).repeat(6, 1)])
    teacher = m.head(replay)


def loss(z, t):
    z = z.view(-1, 12, 4)
    keys = z[:, [0, 6], :2].flatten(1)
    margin = keys * (2 * t[:, :4] - 1)
    d = (z[:, 0, 2:] - t[:, 4:]).abs() * t[:, 1:2]
    return F.relu(3 - margin).square().mean() + 10 * F.relu(
        d - 0.115
    ).square().mean(), (margin.min(1).values > 0) & (d.max(1).values < 0.19)


for p in m.head.parameters():
    p.requires_grad_(True)
opt = torch.optim.AdamW(m.head.parameters(), lr=0.00009)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 400)
for step in range(401):
    z = m.head(a)
    l, ok = loss(z, t)
    exact, passed = loss(z[: len(data)], t[: len(data)])
    if step % 100 == 0:
        print(step, passed.sum().item(), len(data), ok.float().mean().item())
    if step == 400:
        break
    idx = torch.randint(len(replay), (2048,), device="cuda")
    delta = (m.head(replay[idx]) - teacher[idx]).view(-1, 12, 4)
    total = (
        l
        + exact * 0.6
        + 0.15 * delta.square().mean()
        + 140 * delta[:, 0, 2:].square().mean()
    )
    opt.zero_grad()
    total.backward()
    opt.step()
    sched.step()
m.save(str(out / "policy.pt"))
meta = json.loads((source / "model.json").read_text())
with (out / "policy.pt").open("rb") as f:
    meta["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
(out / "model.json").write_text(json.dumps(meta, ensure_ascii=False))
(out / "goals.json").write_bytes((source / "goals.json").read_bytes())
