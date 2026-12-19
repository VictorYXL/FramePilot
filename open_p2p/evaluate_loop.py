"""Deterministic offline evaluation on unmodified held-out demonstrations."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.loop_policy import LABELS
from train_loop import OUT, DEST, load_data
import torch, numpy as np, json


def score(z, y, ids, names):
    pred = z[:, 0, :6].argmax(1)
    index = np.where(ids)[0]
    cm = np.bincount(y[index, 0] * 6 + pred[index], minlength=36).reshape(6, 6)
    visits = []
    for name in np.unique(names[index]):
        ii = np.where(names == name)[0]
        expected = y[ii, 0]

        has = {
            LABELS[v]: bool(np.any(pred[ii][expected == v] == v))
            for v in [0, 1, 2, 3, 4]
        }
        visits.append(
            dict(name=name, coverage=has, trace="".join("OMCXDW"[v] for v in pred[ii]))
        )
    return dict(
        matrix=cm.tolist(),
        accuracy=float(cm.trace() / cm.sum()),
        windows=len(index),
        visits=visits,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path)
    candidate = parser.parse_args().candidate
    report = candidate or OUT
    DEST = candidate or DEST
    torch._C._set_graph_executor_optimize(False)
    m = torch.jit.load(str(DEST / "policy.pt"), map_location="cuda").eval()
    frames, hist, g, y, fold, dest, names = load_data()
    keep = fold == 2
    hist, g, y, names = (
        hist[keep],
        g[keep],
        y[keep].cpu().numpy(),
        names[keep.cpu().numpy()],
    )
    with torch.inference_mode():
        z = (
            torch.cat(
                [
                    m(frames[hist[i]], g[i])
                    for i in torch.arange(len(g), device="cuda").split(32)
                ]
            )
            .cpu()
            .numpy()
        )
        cold = (
            torch.cat(
                [
                    m(frames[hist[i, -1:]].expand(-1, 4, -1, -1, -1), g[i])
                    for i in torch.arange(len(g), device="cuda").split(32)
                ]
            )
            .cpu()
            .numpy()
        )
    short = (g[:, 1] == 2).cpu().numpy()
    res = dict(
        all=score(z, y, np.ones(len(y), bool), names),
        shorty=score(z, y, short, names),
        cold=score(cold, y, short, names),
    )
    if (DEST / "memory.pt").is_file():
        from agent.memory import Memory, encode

        memory = Memory()
        memory.load_state_dict(
            torch.load(DEST / "memory.pt", weights_only=True, map_location="cpu")
        )
        memory.cuda().eval()
        recurrent = z.copy()
        with torch.inference_mode():
            for name in np.unique(names[short]):
                ii = np.flatnonzero(names == name)
                # Preserve chronological order; initialize the hidden state per visit.
                features = encode(
                    frames[hist[ii]], torch.as_tensor(z[ii], device="cuda")
                )
                logits, _ = memory(features[None])
                recurrent[ii, :, :6] = logits[0].softmax(-1).cpu().numpy()
        res["shorty_recurrent"] = score(recurrent, y, short, names)
    for k, v in res.items():
        print(
            k,
            v["accuracy"],
            v["windows"],
            len(v["visits"]),
            np.array(v["matrix"]),
            sep="\n",
        )
        if k != "all":
            for x in v["visits"]:
                print(x)
    (report / "evaluation.json").write_text(json.dumps(res, indent=2))
