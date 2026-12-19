"""Replay actual first-step decoding against static recordings, never device I/O."""

import sys, json, torch, numpy as np
from pathlib import Path
from train_va12_single import OUT, GOALS, BOX, clip, pack
from va_protocol import decode_chunk


@torch.no_grad()
def run(m, fold):
    rows = [
        r
        for r in json.loads((OUT / "rows.json").read_text())
        if r["fold"] == fold and len(r["items"]) == 1
    ]
    frames = [clip(r) for r in rows]
    goals = torch.tensor([GOALS[r["items"][0]] for r in rows], device="cuda")
    results = {}
    for lag in [0, 200000, None]:
        hist = [[np.zeros((144, 256, 3), np.uint8)] * 3 for _ in rows]
        prev = None
        traces = [
            dict(name=r["name"], keys=[], done=False, hit=False, points=[])
            for r in rows
        ]
        xy = np.tile([480.0, 270.0], (len(rows), 1))
        for i in range(12):
            cur = [
                f(r["times"][0] + (0 if lag is None else max(0, i * 100000 - lag)))
                for r, f in zip(rows, frames)
            ]
            im = np.stack([pack(h + [p, c]) for h, p, c in zip(hist, prev or cur, cur)])
            prev = cur
            z = (
                m(
                    torch.tensor(im, device="cuda")
                    .permute(0, 3, 1, 2)[:, None]
                    .contiguous(),
                    goals,
                )
                .cpu()
                .numpy()
            )
            for j, (h, x, c, tr) in enumerate(zip(hist, z, cur, traces)):
                if tr["done"]:
                    continue
                action = decode_chunk(x)
                tr["done"] = action["op"] == "done"
                for part in action["parts"]:
                    k = part["op"]
                    if k == "move":
                        xy[j] += part["delta"]
                        continue
                    tr["keys"].append(k)
                    h.pop(0)
                    h.append(c)
                    if k == "click":
                        l, t, r, b = BOX[rows[j]["items"][0]]
                        tr["hit"] = bool(l < xy[j, 0] < r and t < xy[j, 1] < b)
                        tr["points"].append([i, *xy[j].tolist()])
        ordered = [tr for tr in traces if tr["keys"] == ["B", "click", "B"]]
        results[str(lag)] = dict(
            n=len(rows),
            clicks=sum(bool(tr["points"]) for tr in traces),
            ordered=len(ordered),
            hit_done=sum(tr["done"] and tr["hit"] for tr in ordered),
            traces=traces,
        )
        print(fold, lag, {k: v for k, v in results[str(lag)].items() if k != "traces"})
    return results


if __name__ == "__main__":
    torch._C._set_graph_executor_optimize(False)
    for folder in map(Path, sys.argv[1:]):
        print(folder)
        m = torch.jit.load(str(folder / "policy.pt"), map_location="cuda").eval()
        (folder / "decoded.json").write_text(
            json.dumps({f: run(m, f) for f in ["val", "test"]}, indent=2)
        )
