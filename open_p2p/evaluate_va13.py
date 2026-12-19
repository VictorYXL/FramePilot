"""Offline evaluation only. No hardware I/O. Discrete replay cannot verify a purchase."""

from pathlib import Path
import json, sys, numpy as np, torch
from prepare_va13 import OUT
from evaluate_basket import BOX, GOALS

sys.path.insert(0, str(Path("tools/test_va").resolve()))
from va_protocol import pack
from observer_policy import load_policy


def replay(row, policy, step_us=40000):
    with np.load(OUT / (row["name"] + ".npz")) as f:
        t = f["times"]
        rgb = f["rgb"][f["idx"][:, -1]]
    items = row["items"]
    goals = [GOALS[k] for k in items]
    a, _, b = row["times"]
    ev = [a, *row["clicks"], b]
    state = -1
    u = a - 150000
    history = []
    ops = []
    result = dict(name=row["name"], n=len(items), ops=ops, passed=False)
    previous = None
    for i in range(max(64, int((b - a) // step_us) + 12)):
        current = rgb[np.argmin(abs(t - u))]
        pred = policy(
            pack(
                ([np.zeros_like(current)] * 3 + history)[-3:]
                + [current if previous is None else previous, current]
            ),
            goals,
        )
        previous = current
        op = pred["op"]
        if op in ("B", "click"):
            history.append(current)
        ops.append(op)
        if op == "wait":
            continue
        if op == "done":
            result["passed"] = state == len(items) + 1
            result["reason"] = "done" if result["passed"] else "early done"
            return result
        if state == -1 and op == "B":
            state = 0
            u = min(a + 120000, ev[1] - 10000)
        elif state == len(items) and op == "B":
            state += 1
            u = b + 180000
        elif 0 <= state < len(items) and op == "move":
            l, top, r, bot = BOX[items[state]]
            x, y = pred["point"]
            if not l < x < r or not top < y < bot:
                result["reason"] = "wrong target"
                result.update(
                    state=state,
                    slot=int(pred["slot"]),
                    point=[float(x), float(y)],
                    box=list(BOX[items[state]]),
                )
                return result
            u = min(u + step_us, ev[state + 1] - 10000)
        elif 0 <= state < len(items) and op == "click" and u >= ev[state + 1] - 10000:
            state += 1
            u = (
                b - 5000
                if state == len(items)
                else min(ev[state] + 75000, ev[state + 1] - 10000)
            )
        else:
            result["reason"] = f"unexpected {op} in {state}"
            return result
    result["reason"] = "timeout"
    return result


if __name__ == "__main__":
    from collections import Counter

    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path, nargs="?", default=OUT.parent / "async" / "va_v1.3")
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--step-ms", type=int, choices=[40, 50, 60, 80], default=40)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    policy = load_policy(args.model)
    rows = json.loads((OUT / "rows.json").read_text())
    fold = "val" if args.dev else "test"
    rows = [row for row in rows if row["fold"] == fold]
    if args.dev:
        rows.extend(json.loads((OUT / "extra.json").read_text())[:3])
    runs = [replay(row, policy, args.step_ms * 1000) for row in rows]
    for n in sorted(set(r["n"] for r in runs)):
        print(n, Counter(r["reason"] for r in runs if r["n"] == n))
    path = args.output or OUT.parent / "async" / f"{fold}_{args.step_ms}ms.json"
    path.write_text(json.dumps(runs))
