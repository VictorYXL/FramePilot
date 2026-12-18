"""Offline OpenP2P single-goal replay. Inputs: image history and seven goal IDs."""

import google.protobuf.descriptor_pb2
from pathlib import Path
import sys, json, numpy as np, torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/annotation"))
from task_codec import VOCAB, encode
from goal_embedding import GoalEmbedding

sys.path.append(
    str(Path(__file__).resolve().parents[2] / "tools/open_p2p/runtime/python-deps")
)
import types, importlib.machinery

sys.modules["wandb"] = types.ModuleType("wandb")
sys.modules["wandb"].__spec__ = importlib.machinery.ModuleSpec("wandb", None)
sys.modules["kornia_rs"] = types.ModuleType("kornia_rs")
import train_bc
from elefant.data.action_mapping import UniversalAutogressiveKeyboardEncodingMap as keys

out = Path("others/temp/va_v1")
src = out
torch.manual_seed(27)
train_bc.bc_data.WINDOW_SIZE = 24
m = train_bc.prepare_model()
print("loaded", m.keyboard_out_logits, m._get_text_embedding_dim())
old = m.keyboard_out_logits
b = old.out_features
keys["b"] = b
m.n_keyboard_choices = b + 1
m.action_mapping.keyboard_reverse_map[b] = "b"
m.keyboard_out_logits = nn.Linear(old.in_features, b + 1, device="cuda")
with torch.no_grad():
    m.keyboard_out_logits.weight[:b].copy_(old.weight)
    m.keyboard_out_logits.bias[:b].copy_(old.bias)
    m.key_action_embedding = nn.Embedding.from_pretrained(
        torch.cat(
            [
                m.key_action_embedding.weight,
                torch.zeros_like(m.key_action_embedding.weight[:1]),
            ]
        )
    )
m.goal = GoalEmbedding(VOCAB, m._get_text_embedding_dim()).cuda()
hist = train_bc.bc_data.WINDOW_SIZE
from elefant.data.action_mapping import MOUSE_X_BIN_CENTERS, MOUSE_Y_BIN_CENTERS
import torch.nn.attention.flex_attention as flex

m.goal.start = nn.Parameter(torch.zeros(768, device="cuda"))
m.goal.clock = nn.Embedding(hist, 768, device="cuda")
nn.init.normal_(m.goal.clock.weight, std=0.04)
# Precompute the exact native causal mask, use SDPA for training and TorchScript.
masks = {}
for layer in m.bc_transformer._transformer.transformer_layers:
    mask = layer.self_attention.block_mask
    idx = torch.arange(m.bc_transformer.max_seq_len, device="cuda")
    masks[id(mask)] = mask.mask_mod(0, 0, idx[:, None], idx[None, :])


def dense(q, k, v, block_mask, enable_gqa=False, **kwargs):
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=masks[id(block_mask)], enable_gqa=enable_gqa
    )


flex.flex_attention = dense


class Cached(nn.Module):
    def get_n_img_tokens(self):
        return 1

    def forward(self, x):
        return x


encoder = m.image_tokenizer
m.bc_transformer.image_tokenizer = Cached()
layers = m.bc_transformer._transformer.transformer_layers
for module in [
    layers[-1],
    layers[-2],
    m.bc_transformer.action_decoder.transformer_layers[-1],
]:
    module.float().requires_grad_(True)
centers = [
    torch.tensor(x, device="cuda", dtype=torch.float32)
    for x in (MOUSE_X_BIN_CENTERS, MOUSE_Y_BIN_CENTERS)
]


def forward(net, x, ids):
    n = x.size(0)
    t = torch.arange(hist, device=x.device)
    text = net.goal(ids[:, None, :].expand(-1, hist, -1))
    text = (
        text
        + net.goal.clock(t)[None, :, None, :]
        + (t == 0)[None, :, None, None] * net.goal.start
    )
    empty = x.new_zeros((n, hist, net.bc_transformer.config.n_action_tokens, 1024))
    feat = net.bc_transformer(x, empty, text.contiguous())[0]
    z = net.action_out_tokens_to_logits(feat.float())
    return [a[:, :, 0].float() for a in z]


def batch(x, g):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return forward(m, x, g)


rows = json.loads((src / "rows.json").read_text())
rows += json.loads(Path("others/temp/va_more/rows.json").read_text())


def load():
    payload = []
    for i, r in enumerate(rows):
        # Exclude transition windows with an earlier shop, tracking artifacts or truncation.
        if i in [7, 12, 13] or r["end"] - r["start"] > 980000:
            continue
        split = "val" if i in range(27, 32) else "test" if 32 <= i < 39 else "train"
        g = encode(
            dict(task_id="buy", params=dict(item_id=r["item"], recipient="self"))
        )
        for off in r["offsets"]:
            f = (src if i<39 else Path("others/temp/va_more")) / f"{r['name']}_{off}.npz"
            y = np.load(f.with_suffix(".npy"))
            x = np.load(f)["rgb"]
            if len(y) > hist:
                continue
            mask = np.arange(hist) < len(y)
            payload.append(
                (
                    np.pad(
                        x, ((0, hist - len(y)), (0, 0), (0, 0), (0, 0)), mode="edge"
                    ),
                    g,
                    np.pad(y, ((0, hist - len(y)), (0, 0))),
                    mask,
                    i,
                    off,
                    split,
                )
            )
    x, g, y, valid, ix, off, split = map(np.array, zip(*payload))
    rgb = torch.as_tensor(x, device="cuda").permute(0, 1, 4, 2, 3)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        X = torch.cat([encoder(m._normalize_frames(a)) for a in rgb.split(4)])
    G = torch.as_tensor(g, device="cuda")
    Y = torch.as_tensor(y, device="cuda").float()
    V = torch.as_tensor(valid, device="cuda")
    return X, G, Y, V, ix, off, split


def movement(z):
    return torch.stack(
        [(a.softmax(-1) * c).sum(-1) for a, c in zip(z[2:], centers)], -1
    )


def objective(z, y, v):
    def avg(t):
        return (t * v).sum() / v.sum()

    cat = 0
    for a, t in zip(z[:2], [y[:, :, 0].long() * b, y[:, :, 1].long()]):
        cat += avg(
            F.cross_entropy(a.transpose(1, 2), t, reduction="none") * (1 + 4 * (t > 0))
        )
    for k, c in enumerate(centers):
        t = (y[:, :, 2 + k, None] - c).abs().argmin(-1)
        cat += 0.18 * avg(
            F.cross_entropy(z[k + 2].transpose(1, 2), t, reduction="none")
        )
    err = movement(z) - y[:, :, 2:]
    return cat + avg(err.abs().sum(-1)) / 60 + avg(err.cumsum(1).abs().sum(-1)) / 32


@torch.no_grad()
def evaluate(indices, override=None):
    x, g, y, v = [a[indices] for a in (X, G, Y, V)]
    if override is not None:
        g = override.expand_as(g)
    z = batch(x, g)
    delta = movement(z)
    res = []
    for j, k in enumerate(indices):
        n = int(v[j].sum())
        truth = y[j, :n, :2].nonzero().tolist()
        pred = torch.stack(
            [z[0][j, :n].argmax(-1) == b, z[1][j, :n].argmax(-1) == 1], 1
        )
        starts = (pred & ~F.pad(pred[:-1], (0, 0, 1, 0))).nonzero().tolist()
        target = y[j, :n, 2:].sum(0)
        click = next((t for t, h in starts if h == 1), n)
        end = delta[j, 1:click].sum(0)
        res.append(
            dict(
                i=int(ix[k]),
                offset=int(off[k]),
                truth=truth,
                pred=starts,
                order=[h for t, h in starts] == [0, 1, 0],
                target=target.tolist(),
                predicted=end.tolist(),
                error=(end - target).abs().tolist(),
                motion_mae=(delta[j, :n] - y[j, :n, 2:]).abs().mean().item(),
            )
        )
    return objective(z, y, v).item(), res


if __name__ == "__main__":
    X, G, Y, V, ix, off, split = load()
    tr = np.flatnonzero(split == "train")
    va = np.flatnonzero(split == "val")
    te = np.flatnonzero(split == "test")
    print("splits", len(tr), len(va), len(te))
    params = {k: p for k, p in m.named_parameters() if p.requires_grad}
    groups = [
        dict(
            params=[
                p for k, p in params.items() if ("transformer_layers" in k) == flag
            ],
            lr=lr,
        )
        for flag, lr in [(True, 1.5e-5), (False, 3e-4)]
    ]
    opt = torch.optim.AdamW(groups)
    rng = np.random.default_rng(73)
    best = 1e9
    for step in range(1201):
        if step % 50 == 0:
            loss, results = evaluate(va)
            print(
                step,
                "val",
                round(loss, 3),
                "order",
                sum(x["order"] for x in results),
                "error",
                np.mean([x["error"] for x in results], axis=0),
                flush=True,
            )
            if loss < best:
                best = loss
                best_step = step
                torch.save(
                    dict(
                        delta={k: p.detach().cpu() for k, p in params.items()},
                        vocab=VOCAB,
                        step=step,
                        base=train_bc.runtime.CHECKPOINT_SHA256,
                    ),
                    out / "best.pt",
                )
        if step == 1200:
            break
        idx = rng.choice(tr, 12)
        z = batch(X[idx], G[idx])
        cost = objective(z, Y[idx], V[idx])
        opt.zero_grad()
        cost.backward()
        torch.nn.utils.clip_grad_norm_(
            list(params.values()), 1, error_if_nonfinite=True
        )
        opt.step()
        if step - best_step > 400:
            break
    ck = torch.load(out / "best.pt", weights_only=True)
    m.load_state_dict(ck["delta"], strict=False)
    report = {"step": ck["step"]}
    for k, a in [("train", tr), ("val", va), ("test", te)]:
        report[k] = evaluate(a[off[a] == 25000])[1]
        print(k, len(report[k]), sum(x["order"] for x in report[k]))
    report["counterfactual"] = evaluate(te[off[te] == 25000], G[tr[0]])[1]
    (out / "report.json").write_text(json.dumps(report, indent=2))
