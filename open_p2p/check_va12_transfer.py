from train_va12_context import *
from va_protocol import decode_waypoints

torch._C._set_graph_executor_optimize(False)


@torch.no_grad()
def check(m):
    rows = list(win_frames("20261219_150613_397653"))
    names = list(GOALS) * 4
    g = torch.tensor([GOALS[k] for k in names], device="cuda")
    for mode in ["normal", "lag", "open", "closed"]:
        hist = [[] for _ in names]
        xy = np.tile([480.0, 270.0], (len(names), 1))
        scenarios = np.repeat(np.stack([x for _, x in rows]), 8, axis=0)
        resets = np.array([mode == "open"] * len(names))
        done = [False] * len(names)
        hits = [False] * len(names)
        prev = None
        for i in range(8):
            cur = []
            for j, h in enumerate(hist):
                is_open = resets[j] ^ (h.count("B") % 2 == 1)
                if mode == "closed" or mode == "lag" and i < 3:
                    is_open = False
                cur.append(scenarios[j, 2 if is_open else i % 2])
            x = np.stack(
                [pack_feedback(h, p, c) for h, p, c in zip(hist, prev or cur, cur)]
            )
            prev = cur
            z = (
                m(
                    torch.tensor(x, device="cuda")
                    .permute(0, 3, 1, 2)[:, None]
                    .contiguous(),
                    g,
                )
                .cpu()
                .numpy()
            )
            for j, a in enumerate(z):
                if done[j]:
                    continue
                cmd = decode_waypoints(a)
                done[j] = cmd["op"] == "done"
                for part in cmd["parts"]:
                    if part["op"] == "move":
                        xy[j] = part["point"]
                    else:
                        hist[j].append(part["op"])
                        if part["op"] == "click":
                            l, t, r, b = BOX[names[j]]
                            hits[j] = bool(
                                l < xy[j, 0] < r
                                and t < xy[j, 1] < b
                                and np.array_equal(cur[j], scenarios[j, 2])
                            )
        expected = ["click", "B"] if mode == "open" else ["B", "click", "B"]
        print(
            mode,
            "clicks",
            sum("click" in h for h in hist),
            "ok",
            sum(b and d and h == expected for b, d, h in zip(hits, done, hist)),
        )


for name in sys.argv[1:]:
    print(name)
    check(torch.jit.load(str(D / name / "policy.pt"), map_location="cuda").eval())
