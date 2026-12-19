"""Adapt the existing visual projection with supervised sequence gradients."""

from train_va12_context import D, examples, GOALS, BOX
import torch, numpy as np, os, copy
from torch.nn import functional as F

torch.manual_seed(42)
torch.set_num_threads(4)
torch._C._set_graph_executor_optimize(False)
m = torch.jit.load(
    str(D / os.getenv("FROM", "wide") / "policy.pt"), map_location="cuda"
).eval()
for p in m.parameters():
    p.requires_grad_(False)
for p in m.enc.mlp.parameters():
    p.requires_grad_(True)
for p in m.head.parameters():
    p.requires_grad_(True)
imgs, labels, folds = examples()
if os.getenv("LATENCY") == "1":
    from va12_latency import extend

    extend(imgs, labels, folds)
g = torch.tensor(list(GOALS.values()), device="cuda")
boxes = np.array([BOX[k] for k in GOALS])
points = torch.tensor(
    ((boxes[:, :2] + boxes[:, 2:]) / 2 - [480, 270]) / 100,
    device="cuda",
    dtype=torch.float32,
)
with torch.no_grad():
    raw = torch.tensor(np.stack(imgs), device="cuda").permute(0, 3, 1, 2).contiguous()
    x = torch.cat(
        [
            m.enc.efficientnet_preprocess((z.bfloat16() / 255.0).float()).flatten(1)
            for z in raw.split(64)
        ]
    )
    y = torch.tensor(
        [
            [[op == "b", op == "c", op == "c", op == " "] for op in seq.ljust(6)]
            for seq in labels
        ],
        device="cuda",
        dtype=torch.float32,
    )
ids = {
    k: torch.tensor(np.flatnonzero(np.array(folds) == k), device="cuda")
    for k in set(folds)
}
t = torch.arange(24, device="cuda")
text = (
    m.emb(g[:, None].expand(-1, 24, -1))
    + m.emb.clock(t)[None, :, None]
    + (t == 0)[None, :, None, None] * m.emb.start
)
task = m.task(g[:, None])[:, 0, 0]


def loss(i, j):
    z = m.enc.mlp(x[i])[:, None, None].expand(-1, 24, -1, -1)
    feat = m.core(z, text[j].contiguous(), z.new_zeros(len(i), 24, 8, 1024))
    f = F.normalize(feat[:, 0].reshape(len(i), -1, 1024).float().mean(1), dim=1)
    out = m.head(torch.cat([2 * f, task[j]], 1)).reshape(-1, 12, 4)
    logits = torch.cat([out[:, :6, :2], out[:, 6:, :2]], 2)
    key = F.binary_cross_entropy_with_logits(logits, y[i], reduction="none")
    d = out[:, :6, 2:] - points[j, None]
    return (
        (key.mean(2) + d.square().mean(2) + 0.1 * d.abs().mean(2))
        * x.new_tensor([6, 2, 1, 0.3, 0.3, 0.3])
    ).mean()


opt = torch.optim.AdamW(
    [
        dict(params=m.enc.mlp.parameters(), lr=float(os.getenv("LR", "0.000003"))),
        dict(params=m.head.parameters(), lr=0.00008),
    ]
)
best = 1e10
out = D / os.getenv("RUN", "vision")
out.mkdir(exist_ok=True)
for ep in range(int(os.getenv("STEPS", 9))):
    if ep:
        for i in ids["train"][torch.randperm(len(ids["train"]))].split(64):
            opt.zero_grad()
            l = loss(i, torch.randint(len(g), (len(i),), device="cuda"))
            l.backward()
            torch.nn.utils.clip_grad_norm_(m.enc.mlp.parameters(), 5)
            opt.step()
    with torch.no_grad():
        v = (
            torch.stack([loss(i, i % len(g)) for i in ids["val"].split(48)])
            .mean()
            .item()
        )
        print(ep, v)
        if v < best:
            best = v
            chosen = ep
            state = copy.deepcopy([m.head.state_dict(), m.enc.mlp.state_dict()])
m.head.load_state_dict(state[0])
m.enc.mlp.load_state_dict(state[1])
print("selected", chosen)
m.save(str(out / "policy.pt"))
