"""Resample goals independently of background after visual alignment."""

from align_ordered import collect
from train_ordered import (
    dest,
    samples,
    torch,
    np,
    json,
    hashlib,
    features,
    F,
    copy,
    groups,
)
from collections import defaultdict
import random
import sys

torch.manual_seed(42)
torch.set_num_threads(4)
torch._C._set_graph_executor_optimize(False)
source = dest / "feedback/dynamic"
out = source / "refine"
out.mkdir(exist_ok=True)
m = torch.jit.load(str(source / "policy.pt"), map_location="cuda").eval()
cache = out / "x.pt"
if not cache.exists():
    images = collect()
    rng = random.Random(33)
    targets = defaultdict(dict)
    for im, g, y, tr in samples(True):
        h, s, _ = images[im.tobytes()]
        targets[h, s][tuple(g)] = y
    keys = list(images)
    ids = defaultdict(list)
    for j, key in enumerate(keys):
        h, s, tr = images[key]
        ids[h, s, tr].append(j)
    vectors = []
    for i in range(0, len(keys), 64):
        a = torch.tensor(
            np.stack(
                [
                    np.frombuffer(k, np.uint8).reshape(144, 256, 3)
                    for k in keys[i : i + 64]
                ]
            ),
            device="cuda",
        )
        for _ in range(5):
            b = torch.tensor(
                rng.choices(list(groups.values()), k=len(a)), device="cuda"
            )
            vectors.append(features(m, a, b)[:, :1024])
    x = torch.cat(
        [torch.stack(vectors[i : i + 5], 1) for i in range(0, len(vectors), 5)]
    ).flatten(0, 1)
    data = []
    for (h, s), mapping in targets.items():
        for tr in [True, False]:
            pool = [5 * j + i for j in ids[h, s, tr] for i in range(5)]
            if not pool:
                continue
            print(s, tr, len(pool), len(mapping))
            for g, y in mapping.items():
                data.append((rng.choices(pool, k=128), g, y, tr))
    pool, goals, labels, tr = zip(*data)
    torch.save(
        (
            x,
            torch.tensor(pool, device="cuda"),
            torch.tensor(goals, device="cuda"),
            torch.tensor(np.stack(labels), device="cuda"),
            torch.tensor(tr, device="cuda"),
        ),
        cache,
    )
x, pool, g, y, tr = torch.load(cache, weights_only=True)
params = list(m.head.parameters()) + list(m.task.parameters())
for p in params:
    p.requires_grad_(True)
opt = torch.optim.AdamW(params, lr=0.001)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 850)


def loss(i, j):
    a = x[pool[i, j]]
    z = m.head(torch.cat([a, m.task(g[i, None])[:, 0, 0]], 1)).view(-1, 12, 4)
    key = F.binary_cross_entropy_with_logits(z[:, [0, 6], :2], y[i][:, [0, 6], :2])
    d = (z[:, 0, 2:] - y[i, 0, 2:]).abs()
    return (
        key + ((d.square() + 4 * F.relu(d - 0.08).square()) * y[i, 6, 0:1]).mean() * 8
    )


idx = tr.nonzero().flatten().repeat(12)
val = (~tr).nonzero().flatten().repeat(4)
vj = torch.arange(len(val), device="cuda") % 128
best = float("inf")
for ep in range(850):
    for i in idx[torch.randperm(len(idx))].split(1024):
        opt.zero_grad()
        loss(i, torch.randint(128, (len(i),), device="cuda")).backward()
        opt.step()
    sched.step()
    with torch.no_grad():
        v = loss(val, vj).item()
        if v < best:
            best = v
            state = copy.deepcopy((m.head.state_dict(), m.task.state_dict()))
        if ep % 25 == 0:
            print(ep, v)
m.head.load_state_dict(state[0])
m.task.load_state_dict(state[1])
m.save(str(out / "policy.pt"))
meta = json.loads((source / "model.json").read_text())
with (out / "policy.pt").open("rb") as f:
    meta["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
(out / "model.json").write_text(json.dumps(meta, ensure_ascii=False))
(out / "goals.json").write_bytes((source / "goals.json").read_bytes())
