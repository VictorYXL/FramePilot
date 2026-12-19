from train_va12_context import *
from va_protocol import decode_waypoints
import cv2


def episodes():
    for d in sorted(Path("others/experiments/va/va_v1.1").iterdir()):
        meta = json.loads((d / "result.json").read_text())
        cap = cv2.VideoCapture(str(d / "screen.mp4"))
        for job in meta["tasks"]:
            if not job["events"]:
                continue
            a = job["start_s"] + job["events"][0]["elapsed"] - 0.1
            cap.set(1, max(0, int(a * meta["fps"])))
            frames = []
            for i in range(12):
                ok, im = cap.read()
                if not ok:
                    break
                if i % 2:
                    cap.grab()
                frames.append(
                    cv2.resize(im, (256, 144), interpolation=cv2.INTER_AREA)[:, :, ::-1]
                )
            yield job["goal"]["params"]["item_id"], frames
        cap.release()


@torch.no_grad()
def check(m, rows):
    g = torch.tensor([GOALS[r[0]] for r in rows], device="cuda")
    hist = [[] for _ in rows]
    xy = np.tile([480.0, 270.0], (len(rows), 1))
    done = [False] * len(rows)
    hit = [False] * len(rows)
    prev = None
    for i in range(12):
        cur = [frames[min(i, len(frames) - 1)] for _, frames in rows]
        batch = np.stack(
            [pack_feedback(h, p, c) for h, p, c in zip(hist, prev or cur, cur)]
        )
        prev = cur
        z = (
            m(
                torch.tensor(batch, device="cuda")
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
                        l, t, r, b = BOX[rows[j][0]]
                        hit[j] = bool(l < xy[j, 0] < r and t < xy[j, 1] < b)
    print(
        "hits",
        sum(hit),
        "ok",
        sum(b and d and h == ["B", "click", "B"] for b, d, h in zip(hit, done, hist)),
        hist,
    )


torch._C._set_graph_executor_optimize(False)
rows = list(episodes())
for name in sys.argv[1:]:
    print(name)
    check(torch.jit.load(str(D / name / "policy.pt"), map_location="cuda").eval(), rows)
