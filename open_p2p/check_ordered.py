"""Replay delayed visual feedback with model-generated actions and fixed environment views."""

from train_ordered import dest, OUT, BOX, clip, pack_feedback, groups, torch, np, json
from va_protocol import decode_waypoints
from check_va12_latency import load
from model_catalog import read_package
from pathlib import Path
import sys
from collections import Counter


@torch.no_grad()
def check(path, final=False):
    package = read_package(path)
    m = torch.jit.load(str(path / "policy.pt"), map_location="cuda").eval()

    def run(label, cases, delay):
        names, views, opened = zip(*cases)
        g = torch.tensor(
            [package.encode_group([package.goals[n] for n in k]) for k in names],
            device="cuda",
        )
        hist = [[] for _ in cases]
        prev = [v[int(o)] for v, o in zip(views, opened)]
        done = set()
        fail = {}
        for t in range(14):
            cur = []
            for i, h in enumerate(hist):
                visible = opened[i]
                for op, stamp in h:
                    if op == "B" and t - stamp >= delay:
                        visible = not visible
                cur.append(
                    views[i][
                        (
                            min(1 + sum(k == "click" for k, _ in h), len(views[i]) - 1)
                            if visible
                            else 0
                        )
                    ]
                )
            ims = np.stack(
                [
                    pack_feedback([k for k, _ in h], a, b)
                    for h, a, b in zip(hist, prev, cur)
                ]
            )
            prev = cur
            x = (
                torch.tensor(ims, device="cuda")
                .permute(0, 3, 1, 2)[:, None]
                .contiguous()
            )
            z = (
                torch.cat([m(a, b) for a, b in zip(x.split(64), g.split(64))])
                .cpu()
                .numpy()
            )
            for i, (h, row) in enumerate(zip(hist, z)):
                if i in done or i in fail:
                    continue
                act = decode_waypoints(row)
                target = (
                    ([] if opened[i] else ["B"]) + ["click"] * len(names[i]) + ["B"]
                )
                if act["op"] == "done":
                    if len(h) != len(target):
                        fail[i] = "early stop"
                    done.add(i)
                xy = None
                for p in act["parts"]:
                    k = p["op"]
                    if k == "move":
                        xy = p["point"]
                        continue
                    if len(h) >= len(target) or k != target[len(h)]:
                        fail[i] = "unexpected " + k
                        break
                    if k == "click":
                        j = sum(op == "click" for op, _ in h)
                        l, u, r, b = BOX[names[i][j]]
                        if cur[i] is views[i][0]:
                            fail[i] = "premature"
                        elif xy is None or not (l < xy[0] < r and u < xy[1] < b):
                            fail[i] = "position" + str(j + 1)
                    h.append((k, t))
            if len(done.union(fail)) == len(cases):
                break
        for i in range(len(cases)):
            if i not in done:
                fail.setdefault(i, "timeout")
        for n in range(1, 4):
            indices = [i for i, k in enumerate(names) if len(k) == n]
            if indices:
                print(
                    label,
                    delay,
                    n,
                    len(set(indices) - fail.keys()),
                    len(indices),
                    Counter(fail[i] for i in indices if i in fail),
                )

    windows = load()
    for delay in [1, 3, 6]:
        cases = []
        for i, k in enumerate(groups):
            for o in [False, True]:
                w = windows[(i + delay + int(o)) % len(windows)]
                cases.append((k, [w[4], w[3]], o))
        run("simulation", cases, delay)
    # Independent environment views from later single-goal Windows runs.
    from train_va12_context import WIN

    later = []
    for stamp in ("173659", "173847"):
        (root,) = WIN.glob("20261219_" + stamp + "_*")
        for task in json.loads((root / "result.json").read_text())["tasks"]:
            frames = np.load(root / task["input_trace"])[:, 72:, 128:]
            click = next(
                i
                for i, p in enumerate(task["plans"])
                if any(a["op"] == "click" for a in p["parts"])
            )
            later.append(
                (frames[0] if click else frames[-1], frames[click], frames[click + 1])
            )
    run(
        "later views",
        [(k, later[i % len(later)], False) for i, k in enumerate(groups)],
        2,
    )
    if final:
        import cv2

        cases = []
        for folder in sorted((WIN.parent / "va_e1").glob("*/result.json")):
            d = json.loads(folder.read_text())
            cap = cv2.VideoCapture(str(folder.parent / "screen.mp4"))
            frames = []
            while True:
                ok, im = cap.read()
                if not ok:
                    break
                frames.append(
                    cv2.resize(im, (256, 144), interpolation=cv2.INTER_AREA)[
                        :, :, ::-1
                    ].copy()
                )
            cap.release()
            for task in d["tasks"]:
                names = tuple(g["params"]["item_id"] for g in task["goal"])
                times = [task["start_s"]] + [
                    task["start_s"] + e["elapsed"] - 0.15
                    for e in task["events"]
                    if e["op"] == "click"
                ]
                cases.append(
                    (names, [frames[round(t * d["fps"])] for t in times], False)
                )
        run("archived video simulation", cases, 2)
        cases = []
        for r in json.loads((OUT / "rows.json").read_text()):
            if r["fold"] != "test":
                continue
            f = clip(r)
            a, c, b = r["times"]
            cases.append(
                (
                    tuple(r["items"]),
                    [f(a - 50000), f(c - 10000)]
                    + [f(min(t + 65000, b - 1)) for t in r["clicks"]],
                    False,
                )
            )
        run("held-out frame simulation", cases, 2)


if __name__ == "__main__":
    torch._C._set_graph_executor_optimize(False)
    check(Path(sys.argv[1]) if len(sys.argv) > 1 else dest, "--final" in sys.argv)
