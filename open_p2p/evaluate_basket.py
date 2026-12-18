"""Offline only. Approximate UI rectangles from Windows replay 20261218_202818_208223.
These are evaluation labels only, never imported by the policy or executor.
"""

from train_basket import split, GOALS, DEST, BASE, OUT, frame
import torch
import numpy as np
import json
from itertools import permutations

BOX = {
    "短炮": (212, 123, 283, 168),
    "正义": (212, 324, 283, 368),
    "追猎": (212, 273, 283, 318),
    "幻影": (416, 253, 542, 308),
    "狂徒": (416, 313, 542, 368),
    "轻型护甲": (677, 74, 748, 168),
    "重型护甲": (677, 274, 748, 368),
    "莽侠": (547, 124, 659, 170),
}
SLOTS = [("短炮", "正义", "追猎"), ("幻影", "狂徒", "莽侠"), ("轻型护甲", "重型护甲")]


@torch.no_grad()
def evaluate():
    torch._C._set_graph_executor_optimize(False)
    net, old = [
        torch.jit.load(str(d / "policy.pt"), map_location="cuda").eval()
        for d in (DEST, BASE)
    ]
    rows = split()
    print({k: len(v) for k, v in rows.items()})
    results = []

    def visit(row, items, actual):
        n = len(items)
        x = frame(row)
        g = torch.tensor([GOALS[k] for k in items], device="cuda")
        z = net(x, g).cpu().numpy().reshape(-1, 4)
        clicks = np.flatnonzero(z[:, 1] > 0.5)
        buttons = np.flatnonzero(z[:, 0] > 0.5)
        valid = buttons.tolist() == [0, 12 * n - 1] and clicks.tolist() == list(
            range(8, 12 * n, 12)
        )
        new = np.cumsum(z[:, 2:], axis=0)[clicks] + [480, 270]
        ref = old(x.expand(n, -1, -1, -1, -1).contiguous(), g)[:, :9, 2:].sum(
            1
        ).cpu().numpy() + [480, 270]

        def margin(points):
            return float(
                min(
                    min(x - l, r - x, y - t, b - y)
                    for k, (x, y) in zip(items, points)
                    for l, t, r, b in [BOX[k]]
                )
            )

        result = dict(
            name=row["name"],
            items=items,
            valid=bool(valid),
            actual=actual,
            points=new.tolist(),
            margin=margin(new) if valid else -999,
            base_margin=margin(ref),
        )
        if actual and valid:
            labels = np.array(row["paths"])[:, -1]
            result.update(
                mae=float(np.abs(new - labels).mean()),
                base_mae=float(np.abs(ref - labels).mean()),
            )
        results.append(result)

    for row in rows["test"]:
        if set(row["items"]) <= GOALS.keys() and len(row["items"]) <= 3:
            visit(row, row["items"], True)
    # Additional ordered commands, one frame from every held-out session.
    unique = {x["sid"]: x for x in rows["test"]}
    for n in (2, 3):
        for i, items in enumerate(permutations(GOALS, n)):
            if sum(bool(set(items) & set(slot)) for slot in SLOTS) == n:
                visit(list(unique.values())[i % len(unique)], items, False)
    for actual, n in [(True, 1), (True, 2), (True, 3), (False, 2), (False, 3)]:
        a = [x for x in results if x["actual"] == actual and len(x["items"]) == n]
        if not a:
            continue
        print(
            actual,
            n,
            len(a),
            sum(x["valid"] for x in a),
            sum(x["margin"] >= 0 for x in a),
            "min edge",
            min(x["margin"] for x in a),
            "old inside",
            sum(x["base_margin"] >= 0 for x in a),
        )
        if actual:
            print(
                "MAE, old MAE",
                *[np.mean([x[k] for x in a if k in x]) for k in ["mae", "base_mae"]],
            )
    (OUT / "metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    evaluate()
