"""Prepare causal 20Hz shop windows at instruction onset, split by session."""

import json, collections, concurrent.futures, bisect
from pathlib import Path
import av, numpy as np, cv2

root = Path("others/temp/va_v1")
records = json.loads(Path("others/temp/buy_one/candidates.json").read_text())
items = {
    "短炮": 300,
    "重型护甲": 1000,
    "狂徒": 2900,
    "幻影": 2900,
    "正义": 800,
    "轻型护甲": 400,
    "莽侠": 2400,
    "追猎": 600,
}


def one(sid):
    src = Path("data/20261215_annotation") / sid / "source"
    frames = [json.loads(l) for l in open(src / "frames.jsonl")]
    ts = [f["t_us"] for f in frames]
    events = [json.loads(l) for l in open(src / "input_events.jsonl")]
    et = [e["t_us"] for e in events]
    assert ts == sorted(ts) and et == sorted(et)
    results = []
    with av.open(str(src / "gameplay.mp4")) as stream:
        v = stream.streams.video[0]
        v.thread_count = 2
        for r in records:
            if r["sid"] != sid or items.get(r["item"]) != r["cost"]:
                continue
            a, c, b = r["start"], r["click"], r["end"]
            if b - a > 2000000 or b - c < 20000:
                continue
            lo = bisect.bisect_left(ts, a - 150000)
            hi = bisect.bisect_right(ts, b + 250000)
            ff = frames[lo:hi]
            if (
                not ff
                or ff[0]["t_us"] > a - 60000
                or ff[-1]["t_us"] < b + 100000
                or any(f["part"] != r["part"] for f in ff)
                or max(np.diff(ts[lo:hi])) > 50000
            ):
                continue
            clickidx = bisect.bisect_right(ts, c) - 1
            if abs(frames[clickidx]["pts_us"] / 1e6 - r["pts"]) > 0.05:
                continue
            images = {}
            stream.seek(int(ff[0]["pts_us"] / 1e6 / v.time_base), stream=v)
            for frame in stream.decode(v):
                pt = round(frame.pts * frame.time_base * 1e6)
                if pt > ff[-1]["pts_us"]:
                    break
                if pt >= ff[0]["pts_us"]:
                    images[pt] = frame.reformat(
                        width=192, height=192, format="rgb24"
                    ).to_ndarray()
            if not all(f["pts_us"] in images for f in ff):
                continue
            name = sid[-8:] + "_" + str(r["id"])
            preview = np.hstack(
                [images[f["pts_us"]] for f in [ff[0], frames[clickidx], ff[-1]]]
            )
            cv2.imwrite(str(root / (name + ".jpg")), preview[:, :, ::-1])
            offsets = []
            for offset in [5000, 15000, 25000, 35000, 45000]:
                rgb = []
                acts = []
                for t in range(a - offset, b + 125000, 50000):
                    f = frames[bisect.bisect_right(ts, t) - 1]
                    rgb.append(images[f["pts_us"]])
                    ds = events[
                        bisect.bisect_left(et, t) : bisect.bisect_left(et, t + 50000)
                    ]
                    # Only supervise camera-independent pointer motion during visible menu interaction.
                    move = [
                        e
                        for e in ds
                        if e["type"] == "mouse_move" and a <= e["t_us"] < b
                    ]
                    acts.append(
                        [
                            int(t <= a < t + 50000 or t <= b < t + 50000),
                            int(t <= c < t + 50000),
                            sum(e["dx"] for e in move),
                            sum(e["dy"] for e in move),
                        ]
                    )
                if sum(z[0] for z in acts) != 2 or sum(z[1] for z in acts) != 1:
                    continue
                np.savez(root / f"{name}_{offset}.npz", rgb=rgb, actions=acts)
                offsets.append(offset)
            results.append(dict(**r, name=name, offsets=offsets))
    return results


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(4) as p:
        rows = sum(p.map(one, sorted({x["sid"] for x in records})), [])
    (root / "rows.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    for i, r in enumerate(rows):
        print(i, r["name"], r["item"], round((r["end"] - r["start"]) / 1e6, 2))
