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

out = Path("others/temp/p2p_shop")
src = Path("others/temp/buy_one")
torch.manual_seed(27)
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
goal = encode(dict(task_id="buy", params=dict(item_id="短炮", recipient="self")))


class Cached(nn.Module):
    def __init__(self, t):
        super().__init__()
        self.n = t.get_n_img_tokens()

    def get_n_img_tokens(self):
        return self.n

    def forward(self, x):
        return x


windows = json.loads((src / "windows.json").read_text())
data = {}
for i in [0, 1, 2, 4, 5, 6, 7, 8, 9, 10]:
    a = np.load(src / windows[i]["file"])
    rgb = torch.as_tensor(a["rgb"], device="cuda").permute(0, 3, 1, 2)
    y = torch.tensor(a["actions"], device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        frames = F.interpolate(rgb.float(), size=(192, 192), mode="bilinear").byte()
        tokens = m.image_tokenizer(m._normalize_frames(frames[None]))[0]
    idx = torch.arange(len(y), device="cuda")[:, None] + torch.arange(
        1 - hist, 1, device="cuda"
    )
    data[i] = (tokens[idx.clamp_min(0)], y)
m.bc_transformer.image_tokenizer = Cached(m.image_tokenizer)
print("tokens", tokens.shape)


def forward(x):
    n = len(x)
    ids = torch.tensor(goal, device="cuda").expand(n, hist, 7)
    text = m.goal(ids).contiguous()
    empty = x.new_zeros(
        n,
        hist,
        m.bc_transformer.config.n_action_tokens,
        m.bc_transformer.config.embed_dim,
    )
    with torch.autocast("cuda", dtype=torch.bfloat16):
        feat = m.bc_transformer(x, empty, text)[0]
    logits = m.action_out_tokens_to_logits(feat[:, -1:].float())
    return [a[:, 0, 0].float() for a in logits]


def labels(y):
    return [y[:, 0].long() * b, y[:, 1].long()] + [
        torch.bucketize(
            y[:, k + 2].contiguous(),
            getattr(m.action_mapping, "_mouse_delta_" + axis + "_edges").cuda(),
        )
        for k, axis in enumerate("xy")
    ]


def loss(z, y):
    return sum(F.cross_entropy(a, t) for a, t in zip(z, labels(y)))


print([z.shape for z in forward(data[0][0][:4])])
from elefant.data.action_mapping import MOUSE_X_BIN_CENTERS, MOUSE_Y_BIN_CENTERS


@torch.no_grad()
def evaluate(i):
    x, y = data[i]
    z = [torch.cat(t) for t in zip(*(forward(sub) for sub in x.split(24)))]
    vals = [p.argmax(-1) for p in z]

    def events(a, c):
        return [
            [t, "B" if j == 0 else "L"]
            for t, j in torch.stack([a, c], 1).nonzero().tolist()
        ]

    pred = events(vals[0] == b, vals[1] == 1)
    truth = events(y[:, 0] > 0, y[:, 1] > 0)
    lo, hi = truth[0][0], truth[1][0] + 1
    delta = torch.stack(
        [
            torch.tensor(arr, device="cuda")[v]
            for arr, v in zip([MOUSE_X_BIN_CENTERS, MOUSE_Y_BIN_CENTERS], vals[2:])
        ],
        1,
    )
    return dict(
        window=i,
        loss=loss(z, y).item(),
        truth=truth,
        pred=pred,
        onset_order=[v for t,v in pred if [t-1,v] not in pred]==["B","L","B"],
        order=[v for _, v in pred] == ["B", "L", "B"],
        mae=(delta - y[:, 2:]).abs()[lo:hi].mean().item(),
        zero=y[lo:hi, 2:].abs().mean().item(),
        other_keys=int(((vals[0] != 0) & (vals[0] != b)).sum()),
    )


train = [0, 1, 2, 4, 5, 6, 7, 8]
X, Y = [torch.cat(t) for t in zip(*(data[i] for i in train))]
params = {k: p for k, p in m.named_parameters() if p.requires_grad}
print("training", list(params))
opt = torch.optim.AdamW(list(params.values()), lr=0.001)
best = 1e10
for step in range(301):
    if step % 50 == 0:
        val = evaluate(9)
        print(step, val, flush=True)
        if val["loss"] < best:
            best = val["loss"]
            torch.save(
                dict(
                    delta={k: p.detach() for k, p in params.items()},
                    step=step,
                    vocab=VOCAB,
                    keys=keys,
                    base=train_bc.runtime.CHECKPOINT_SHA256,
                ),
                out / "best.pt",
            )
    if step == 300:
        break
    idx = torch.randint(len(Y), (24,), device="cuda")
    idx[:8] = torch.where(Y[:, :2].sum(1) > 0)[0][
        torch.randint(24, (8,), device="cuda")
    ]
    err = loss(forward(X[idx]), Y[idx])
    opt.zero_grad()
    err.backward()
    if step == 0:
        print("task gradient", m.goal.projection.weight.grad.norm())
    torch.nn.utils.clip_grad_norm_(list(params.values()), 1)
    opt.step()
ck = torch.load(out / "best.pt", weights_only=True)
m.load_state_dict(ck["delta"], strict=False)
scores = dict(
    step=ck["step"],
    train=[evaluate(i) for i in train],
    validation=evaluate(9),
    test=evaluate(10),
)
(out / "scores.json").write_text(json.dumps(scores, indent=2))
print(scores["test"])
