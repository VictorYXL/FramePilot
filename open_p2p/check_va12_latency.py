"""Recorded first-response probes plus separate simulated, action-dependent replays."""

from train_va12_context import D, WIN, BOX, pack_feedback
from va_protocol import decode_waypoints
import sys, torch, json, numpy as np

sessions = [
    "20261219_154554_483823",
    "20261219_154755_324556",
    "20261219_155733_153078",
    "20261219_155906_120694",
]
# Index of a visible open and closed frame within each clip. For missed clicks
# borrow the next task's open view (or the previous open view in the final session).
indices = [
    [(2, 0)] * 3,
    [(2, 0), (2, 0), (3, 0), (2, 0)],
    [(2, 0), (None, 0), (0, 2), (None, 0), (0, 5), (2, 0), (2, 0), (2, 0)],
    [(0, 2), (None, 0), (6, 0), (2, 0)],
]


def load():
    rows = []
    for idx, session in enumerate(sessions):
        root = WIN / session
        tasks = json.loads((root / "result.json").read_text())["tasks"]
        xs = [np.load(root / t["input_trace"]) for t in tasks]
        for i, (task, (o, c)) in enumerate(zip(tasks, indices[idx])):
            x = xs[i]
            opened = x[o] if o is not None else xs[i + 1 if idx == 2 else 0][0]
            rows.append((session, task, x, opened[72:, 128:], x[c, 72:, 128:], o == 0))
    return rows


@torch.no_grad()
def check(path):
    rows = load()
    m = torch.jit.load(str(path / "policy.pt"), map_location="cuda").eval()
    g = torch.tensor([r[1]["goal_ids"] for r in rows], device="cuda")

    def infer(batch):
        im = (
            torch.tensor(np.stack(batch), device="cuda")
            .permute(0, 3, 1, 2)[:, None]
            .contiguous()
        )
        return [decode_waypoints(z) for z in m(im, g).cpu().numpy()]

    responses = infer([x[1] for _, _, x, *_ in rows])
    print(
        path.name,
        "first delayed response",
        [
            (j + 1, a["op"])
            for j, a in enumerate(responses)
            if not rows[j][-1] and a["op"] != "wait"
        ],
    )
    report = {"responses": [a["op"] for a in responses]}
    for delay in (1, 3, 6, None):
        rec = [
            dict(
                keys=[], hits=[], done=False, wait=0, session=s, index=t["queue_index"]
            )
            for s, t, *_ in rows
        ]
        prev = None
        xy = np.tile([480.0, 270.0], (len(rows), 1))
        for tick in range(12):
            cur = []
            visible = []
            for r, (_, t, x, opened, closed, initial) in zip(rec, rows):
                on = initial
                for k, when in r["keys"]:
                    if k == "B" and delay is not None and tick - when >= delay:
                        on = not on
                visible.append(on)
                cur.append(
                    opened
                    if on
                    else (x[1, 72:, 128:] if not initial and tick % 2 else closed)
                )
            actions = infer(
                [
                    pack_feedback([k for k, _ in r["keys"]], p, c)
                    for r, p, c in zip(rec, prev or cur, cur)
                ]
            )
            prev = cur
            if not tick:
                # First recorded frame is unmodified, including its original RGB difference.
                actions = infer([r[2][0] for r in rows])
            elif tick == 1 and delay != 1:
                # Difference of downsampled RGB is not the saved difference image.
                # Use the exact recording while action and visual histories agree.
                for j, row in enumerate(rows):
                    if not row[-1] and rec[j]["keys"] == [["B", 0]]:
                        actions[j] = responses[j]
            for j, (r, a) in enumerate(zip(rec, actions)):
                if r["done"]:
                    continue
                r["done"] = a["op"] == "done"
                r["wait"] += int(a["op"] == "wait")
                for part in a["parts"]:
                    k = part["op"]
                    if k == "move":
                        xy[j] = part["point"]
                        continue
                    r["keys"].append([k, tick])
                    if k == "click":
                        l, t, rr, b = BOX[rows[j][1]["goal"]["params"]["item_id"]]
                        r["hits"].append(
                            bool(visible[j] and l < xy[j, 0] < rr and t < xy[j, 1] < b)
                        )
        for r, row in zip(rec, rows):
            r["ok"] = (
                r["done"]
                and r["hits"] == [True]
                and [k for k, _ in r["keys"]]
                == (["click", "B"] if row[-1] else ["B", "click", "B"])
            )
        if delay is None:
            print(
                "waited throughout",
                sum(
                    not r["done"] and r["keys"] == [["B", 0]]
                    for r, row in zip(rec, rows)
                    if not row[-1]
                ),
            )
        report[str(delay)] = rec
        print(
            delay,
            [sum(r["ok"] for r in rec if r["session"] == s) for s in sessions],
            "closed-start clicks",
            sum(bool(r["hits"]) for r, row in zip(rec, rows) if not row[-1]),
        )
    (path / "latency_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    torch._C._set_graph_executor_optimize(False)
    for name in sys.argv[1:]:
        check(D / name)
