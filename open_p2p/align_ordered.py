"""Reduce intra-state visual variance by self-distilling the existing projection."""

from train_ordered import samples, dest, base, torch, np, json, hashlib, F
from itertools import chain
from train_va12_context import WIN
import sys
import copy


def collect():
    # Group inputs by visible feedback and execution history, independently of target.
    images = {}
    for im, g, y, tr in chain(samples(), samples(True), samples("feedback")):
        hist = im[0, ::85].tobytes()
        stage = "active"
        if not im[:72].any():
            stage = "start" if y[0, 0] else "active"
        elif not im[0, :85].any() and not im[0, 85:170].any() and im[0, 170, 0] == 255:
            stage = "waiting" if not y[0, 1] else "active"
        images[im.tobytes()] = (hist, stage, tr)
    # Include actual high-resolution temporal differences for the training recordings.
    for root in sorted(WIN.glob("20261219_171*")):
        for task in json.loads((root / "result.json").read_text())["tasks"]:
            frames = np.load(root / task["input_trace"])
            ci = next(
                i
                for i, p in enumerate(task["plans"])
                if any(a["op"] == "click" for a in p["parts"])
            )
            for j, frame in enumerate(frames[: ci + 2]):
                if ci and not j:
                    stage = "start"
                elif j < ci:
                    if j != 1:
                        continue
                    stage = "waiting"
                else:
                    stage = "active"
                images[frame.tobytes()] = (frame[0, ::85].tobytes(), stage, True)
                if j == ci + 1:
                    from va_protocol import pack_feedback

                    # Replay measured post-action differences at different history depths.
                    for start in ([], ["B"]):
                        for n in (1, 2, 3):
                            augmented = frame.copy()
                            current = frame[72:, 128:]
                            augmented[:72] = pack_feedback(
                                start + ["click"] * n, current, current
                            )[:72]
                            images[augmented.tobytes()] = (
                                augmented[0, ::85].tobytes(),
                                "active",
                                True,
                            )
    return images


def main():
    torch.manual_seed(82)
    torch.set_num_threads(4)
    torch._C._set_graph_executor_optimize(False)
    source = dest / sys.argv[1]
    output = source / "dynamic"
    output.mkdir(exist_ok=True)
    m = torch.jit.load(str(source / "policy.pt"), map_location="cuda").eval()
    images = collect()
    with torch.no_grad():
        raw = (
            torch.tensor(
                np.stack(
                    [np.frombuffer(b, np.uint8).reshape(144, 256, 3) for b in images]
                ),
                device="cuda",
            )
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        x = torch.cat(
            [
                m.enc.efficientnet_preprocess((a.bfloat16() / 255.0).float()).flatten(1)
                for a in raw.split(64)
            ]
        )
        teacher = m.enc.mlp(x)
        groups = {}
        labels = torch.tensor(
            [groups.setdefault((h, s), len(groups)) for h, s, _ in images.values()],
            device="cuda",
        )
        tr = torch.tensor([t for _, _, t in images.values()], device="cuda")
        centers = torch.stack(
            [teacher[(labels == i) & tr].mean(0) for i in range(len(groups))]
        )
        assert torch.isfinite(centers).all()
        target = centers[labels]
    for p in m.enc.mlp.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(m.enc.mlp.parameters(), lr=0.00005)
    ids = tr.nonzero().flatten()
    best = float("inf")
    for ep in range(35):
        for i in ids[torch.randperm(len(ids))].split(128):
            opt.zero_grad()
            z = m.enc.mlp(x[i])
            loss = F.mse_loss(z, target[i])
            loss.backward()
            opt.step()
        with torch.no_grad():
            v = F.mse_loss(m.enc.mlp(x[~tr]), target[~tr]).item()
            if v < best:
                state = copy.deepcopy(m.enc.mlp.state_dict())
                best = v
            if ep % 5 == 0:
                print(ep, v)
    m.enc.mlp.load_state_dict(state)
    m.save(str(output / "policy.pt"))
    meta = json.loads((source / "model.json").read_text())
    with (output / "policy.pt").open("rb") as f:
        meta["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    (output / "model.json").write_text(json.dumps(meta, ensure_ascii=False))
    (output / "goals.json").write_bytes((source / "goals.json").read_bytes())


if __name__ == "__main__":
    main()
