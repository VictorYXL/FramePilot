import goal_more as a
from goal_more import torch, nn, np, json, m, encoder, forward, Path

d = Path("models/va_v0.1")
m.load_state_dict(
    torch.load(a.out / "best.pt", weights_only=True)["delta"], strict=False
)
m.eval().requires_grad_(False)
encoder.eval().requires_grad_(False)


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.core = m.bc_transformer
        self.emb = m.goal
        self.enc = encoder
        self.task = a.GoalEmbedding(a.VOCAB, 128)
        self.head = nn.Sequential(
            nn.Linear(128 + 1024, 256), nn.GELU(), nn.Linear(256, 48)
        )

    def features(self, x, g):
        x = x.expand(-1, 24, -1, -1)
        t = torch.arange(24, device=x.device)
        text = (
            m.goal(g[:, None, :].expand(-1, 24, -1))
            + m.goal.clock(t)[None, :, None, :]
            + (t == 0)[None, :, None, None] * m.goal.start
        )
        empty = x.new_zeros(
            (x.size(0), 24, m.bc_transformer.config.n_action_tokens, 1024)
        )
        z = m.bc_transformer(x, empty, text.contiguous())[0]
        return nn.functional.normalize(
            z[:, 0].reshape(x.size(0), -1, 1024).float().mean(1), dim=-1
        )

    def decode(self, f, g):
        h = self.task(g[:, None])[:, 0, 0]
        z = self.head(torch.cat([f * 2, h], 1)).view(-1, 12, 4)
        return torch.cat([z[:, :, :2].sigmoid(), z[:, :, 2:] * 100], 2)

    def forward(self, rgb, g):
        x = self.enc(m._normalize_frames(rgb).float())
        return self.decode(self.features(x, g), g)


p = Policy().cuda()
X, G, Y, V, ix, off, s = a.load()
print(X.shape)
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    f = torch.cat(
        [p.features(X[j : j + 8, :1], G[j : j + 8]) for j in range(0, len(X), 8)]
    )
targets = []
for y in Y.cpu().numpy():
    c = np.where(y[:, 1])[0][0]
    end = np.where(y[:, 0])[0][-1]
    t = np.interp(np.arange(12), [0, 8, 11], [0, c, end])
    r = y[np.rint(t).astype(int)].copy()
    r[:, :2] = 0
    r[[0, 11], 0] = 1
    r[8, 1] = 1
    for k in [2, 3]:
        r[:, k] = (
            np.diff(
                np.interp(
                    np.arange(8),
                    np.linspace(0, 7, c + 1),
                    np.r_[0, y[1 : c + 1, k].cumsum()],
                ),
                prepend=0,
            ).tolist()
            + [0] * 4
        )
    targets.append(r)
T = torch.tensor(np.array(targets), device="cuda")
opt = torch.optim.AdamW(p.parameters(), lr=0.002)
best = 100
for i in range(1001):
    z = p.decode(f, G)
    loss = nn.functional.binary_cross_entropy(
        z[:, :, :2], T[:, :, :2], reduction="none"
    ).mean((1, 2))
    e = z[:, :, 2:] - T[:, :, 2:]
    loss = (
        loss
        + e.abs().mean((1, 2)) / 100
        + e[:, 1:8].sum(1).abs().mean(1) / 100
        + e.cumsum(1).abs().mean((1, 2)) / 100
    )
    if i % 25 == 0:
        v = loss[s == "val"].mean().item()
        if v < best:
            best = v
            state = {
                k: w.detach().clone()
                for k, w in p.named_parameters()
                if w.requires_grad
            }
            step = i
    opt.zero_grad()
    loss[s == "train"].mean().backward()
    opt.step()
print("best", step, best)
p.load_state_dict(state, strict=False)
torch.save(state, Path("others/temp/va_more/chunk.pt"))
goals = {a.rows[k]["item"]: g.tolist() for k, g in zip(ix, G) if k < 27}
(d / "goals.json").write_text(json.dumps(goals, ensure_ascii=False), encoding="utf8")
p.eval().float().requires_grad_(False)
sample = (
    torch.from_numpy(np.load(a.out / "7e791709_236_25000.npz")["rgb"][:1])
    .permute(0, 3, 1, 2)[None]
    .cuda()
)
g = G[np.where(ix == 33)[0][:1]]
print(p(sample, g))
tr = torch.jit.trace(p, (sample, g), check_trace=False)
tr.save(str(d / "policy.pt"))
