"""Fixed-view replay and counterfactual delay controls. No hardware calls."""

import sys, json
from pathlib import Path
import torch, numpy as np
from train_va12_context import OUT, GOALS, BOX, clip, pack_feedback, win_frames
from va_protocol import decode_waypoints


def cases(fold):
    if fold == "windows":
        for t, views in win_frames("20261219_150613_397653"):
            yield str(t["queue_index"]), t["goal"]["params"]["item_id"], list(views)
    else:
        for r in json.loads((OUT / "rows.json").read_text()):
            if r["fold"] == fold and len(r["items"]) == 1:
                f = clip(r)
                a, c, b = r["times"]
                yield r["name"], r["items"][0], [
                    f(min(a + i * 100000, b + 300000)) for i in range(12)
                ]


@torch.no_grad()
def run(m, fold):
    rows = list(cases(fold))
    g = torch.tensor([GOALS[k] for _, k, _ in rows], device="cuda")
    tests = {}
    modes = ["regular", "delay", "frozen", "open"]
    if fold == "windows":
        modes += ["feedback", "feedback_open", "feedback_slow"]
    for mode in modes:
        records = [
            dict(name=n, item=k, keys=[], hits=[], done=False, ops=[])
            for n, k, _ in rows
        ]
        xy = np.tile([480.0, 270.0], (len(rows), 1))
        prev = None
        for i in range(12):
            cur = []
            for tr, (_, _, views) in zip(records, rows):
                seq = views
                if mode == "open":
                    seq = views[2:]
                if mode == "delay":
                    seq = [views[0]] * 2 + views
                if mode == "frozen":
                    seq = views[:1]
                if mode.startswith("feedback"):
                    # Offline UI simulator only. An issued toggle changes the displayed view.
                    active = mode.endswith("open")
                    for op in tr["keys"]:
                        if op == "B":
                            active = not active
                    if mode == "feedback_slow" and i < 4:
                        active = False
                    cur.append(views[2 if active else 0])
                else:
                    cur.append(seq[min(i, len(seq) - 1)])
            x = np.stack(
                [
                    pack_feedback(t["keys"], p, c)
                    for t, p, c in zip(records, prev or cur, cur)
                ]
            )
            prev = cur
            raw = (
                m(
                    torch.tensor(x, device="cuda")
                    .permute(0, 3, 1, 2)[:, None]
                    .contiguous(),
                    g,
                )
                .cpu()
                .numpy()
            )
            for j, (t, z) in enumerate(zip(records, raw)):
                if t["done"]:
                    continue
                a = decode_waypoints(z)
                if (
                    mode.startswith("feedback")
                    and any(p["op"] == "click" for p in a["parts"])
                    and cur[j] is rows[j][2][0]
                ):
                    t["clicked_outside"] = True
                t["done"] = a["op"] == "done"
                t["ops"].append(a["op"])
                for part in a["parts"]:
                    if part["op"] == "move":
                        xy[j] = part["point"]
                        continue
                    t["keys"].append(part["op"])
                    if part["op"] == "click":
                        l, top, r, b = BOX[t["item"]]
                        t["hits"].append(
                            [
                                i,
                                *xy[j].round(1).tolist(),
                                bool(l < xy[j, 0] < r and top < xy[j, 1] < b),
                            ]
                        )
        expected = ["click", "B"] if mode.endswith("open") else ["B", "click", "B"]
        ok = [
            t
            for t in records
            if t["done"] and t["keys"] == expected and not t.get("clicked_outside")
        ]
        report = dict(
            total=len(rows),
            ordered=len(ok),
            hit=sum(t["hits"][0][-1] for t in ok),
            any_click=sum(bool(t["hits"]) for t in records),
        )
        print(fold, mode, report)
        tests[mode] = dict(**report, records=records)
    return tests


if __name__ == "__main__":
    torch._C._set_graph_executor_optimize(False)
    for path in map(Path, sys.argv[1:]):
        m = torch.jit.load(str(path / "policy.pt"), map_location="cuda").eval()
        (path / "report.json").write_text(
            json.dumps(
                {k: run(m, k) for k in ["val", "test", "windows"]},
                ensure_ascii=False,
                indent=2,
            )
        )
