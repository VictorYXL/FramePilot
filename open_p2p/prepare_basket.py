"""Collect one shop visit per sample. Cursor data is used for supervision only."""

import json
import bisect
from collections import defaultdict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import av
import numpy as np

OUT = Path("others/temp/va_v1.2")


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def collect(d):
    groups = defaultdict(list)
    for x in read(d / "extracted/tasks.json")["tasks"]:
        if x["goal"]["task_id"] == "buy":
            groups[x["location"]["episode_id"]].append(x)
    b, clicks = [], {}
    src = d / "source"
    for line in open(src / "input_events.jsonl", "rb"):
        if b"mouse_down" in line or (b"key_down" in line and b'"b"' in line):
            e = json.loads(line)
            if e.get("key") == "b" and not e.get("repeat"):
                b.append(e["t_us"])
            elif e.get("button") in ["left", "right"]:
                clicks[e["seq"]] = e
    frames = [json.loads(line) for line in open(src / "frames.jsonl", "rb")]
    ts = [f["t_us"] for f in frames]
    res = read(d / "session.json")["capture"]["stored_resolution"]
    scale = np.array([960 / res["width"], 540 / res["height"]])
    samples = []
    with av.open(str(src / "gameplay.mp4")) as video:
        stream = video.streams.video[0]
        stream.thread_count = 2
        for eid, rows in groups.items():
            if not all(
                x["quality"]["outcome"] == "success"
                and x["goal"]["params"]["recipient"] == "self"
                and x["quality"]["actor"] == "self"
                and "conflict" not in x["quality"]["checks"].values()
                for x in rows
            ):
                continue
            rows.sort(key=lambda x: x["location"]["seq"][0])
            es = [clicks.get(x["location"]["seq"][0]) for x in rows]
            if not all(e and e["button"] == "left" for e in es):
                continue
            times = [e["t_us"] for e in es]
            i = bisect.bisect_left(b, times[0])
            if not 0 < i < len(b):
                continue
            start, end = b[i - 1 : i + 1]
            if (
                times[-1] >= end
                or end - start > 5000000
                or sum(start < e["t_us"] < end for e in clicks.values()) != len(rows)
            ):
                continue
            lo, hi = [bisect.bisect_right(ts, t) - 1 for t in (start - 25000, end)]
            if (
                lo < 0
                or hi <= lo
                or any(
                    f["part"] != rows[0]["location"]["part"]
                    for f in frames[lo : hi + 1]
                )
                or max(np.diff(ts[lo : hi + 1])) > 60000
            ):
                continue
            if any(
                abs(
                    frames[bisect.bisect_right(ts, t) - 1]["pts_us"] / 1e6
                    - x["location"]["click_t"]
                )
                > 0.05
                for t, x in zip(times, rows)
            ):
                continue

            def pos(t):
                f = frames[bisect.bisect_right(ts, t) - 1]
                return np.array([f["cursor_x"], f["cursor_y"]], float) * scale

            paths = np.array(
                [
                    [pos(t) for t in np.linspace(a, c, 9)]
                    for a, c in zip([start] + times, times)
                ]
            )
            paths[0, 0] = [480, 270]
            if not np.isfinite(paths).all():
                continue
            pts = frames[lo]["pts_us"]
            video.seek(int(pts / 1e6 / stream.time_base), stream=stream)
            name = f"{d.name[-8:]}_{eid}"
            for frame in video.decode(stream):
                pt = round(frame.pts * frame.time_base * 1e6)
                if pt < pts:
                    continue
                if pt == pts:
                    np.save(
                        OUT / (name + ".npy"),
                        frame.reformat(
                            width=256, height=144, format="rgb24"
                        ).to_ndarray(),
                    )
                    samples.append(
                        dict(
                            name=name,
                            sid=d.name,
                            items=[x["goal"]["params"]["item_id"] for x in rows],
                            paths=paths.tolist(),
                            times=[start, *times, end],
                        )
                    )
                break
    return samples


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    dirs = sorted(
        p.parent.parent
        for p in Path("data/20261215_annotation").glob("*/extracted/tasks.json")
    )
    with ThreadPoolExecutor(5) as pool:
        samples = sum(pool.map(collect, dirs), [])
    (OUT / "samples.json").write_text(
        json.dumps(samples, ensure_ascii=False), encoding="utf8"
    )
    print(len(samples), "visits")
