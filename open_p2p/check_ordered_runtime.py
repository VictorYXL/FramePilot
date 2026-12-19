"""Exercise the real single-stream loader on recorded and synthetic feedback."""

from train_va12_context import WIN, BOX
from observer_policy import load_policy
from va_protocol import pack_feedback
from model_catalog import read_package
from collections import Counter
import sys, json
from pathlib import Path
import numpy as np


def probe(path):
    package = read_package(path)
    predict = load_policy(path)
    runs = []
    for stamp in ("173847", "173659"):
        (root,) = WIN.glob("20261219_" + stamp + "_*")
        for task in json.loads((root / "result.json").read_text())["tasks"]:
            frames = np.load(root / task["input_trace"])
            click = next(
                i
                for i, p in enumerate(task["plans"])
                if any(a["op"] == "click" for a in p["parts"])
            )
            # The last recording waited eight extra observations after the UI became visible.
            if stamp == "173847" and task["queue_index"] == 8:
                frames = np.concatenate([frames[:3], frames[click + 1 :]])
                click = 2
            runs.append((frames, click))
    for n in [1, 2, 3]:
        record = Counter()
        goals = []
        if n == 1:
            goals = [[name] for name in package.goals]
        else:
            lists = Path("tools/test_va/lists")
            (f,) = lists.glob(f"0{n+2}_*.json")
            goals = [
                [g["params"]["item_id"] for g in row]
                for row in json.loads(f.read_text())["tasks"]
            ]
        for i, names in enumerate(goals):
            for r in [i % 8, 8 + i % 4]:
                frames, c = runs[r]
                group = [package.goals[k] for k in names]
                if n == 1:
                    group = group[0]
                h = []
                hits = 0
                result = "timeout"
                for t in range(18):
                    # Keep the recorded initial response; subsequent transitions
                    # use the original post-click observation and updated history.
                    if t <= c:
                        im = frames[t].copy()
                    elif hits == 0:
                        current = frames[c, 72:, 128:]
                        im = pack_feedback(h, current, current)
                    else:
                        im = frames[c + 1].copy()
                    im[:72] = pack_feedback(h, im[72:, 128:], im[72:, 128:])[:72]
                    action = predict(im, group)
                    if action["op"] == "done":
                        result = (
                            "pass"
                            if h == (["B"] if c else []) + ["click"] * n + ["B"]
                            else "stop"
                        )
                        break
                    point = None
                    for part in action["parts"]:
                        k = part["op"]
                        if k == "move":
                            point = part["point"]
                            continue
                        h.append(k)
                        if k == "click":
                            if hits >= n or t < c or (c and h[0] != "B"):
                                result = "unexpected click"
                                break
                            l, u, w, b = BOX[names[hits]]
                            if point is None or not (
                                l < point[0] < w and u < point[1] < b
                            ):
                                result = "position" + str(hits + 1)
                                break
                            hits += 1
                        elif h != ["B"] and hits != n:
                            result = "unexpected key"
                            break
                    if result != "timeout":
                        break
                record[result] += 1
                if result != "pass":
                    print(names, r, result, h)
        print(n, record)


if __name__ == "__main__":
    probe(Path(sys.argv[1]))
