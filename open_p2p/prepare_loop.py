"""Causal RGB histories and shop event supervision for closed-loop BC."""

import bisect, json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import av
from train_basket import split, GOALS

OUT = Path("others/temp/va_v1.3")


def collect(group):
    sid, visits = group
    src = Path("data/20261215_annotation") / sid / "source"
    fs = [json.loads(line) for line in open(src / "frames.jsonl", "rb")]
    stamps = [f["t_us"] for f in fs]
    result = []
    with av.open(str(src / "gameplay.mp4")) as stream:
        v = stream.streams.video[0]
        v.thread_count = 2
        for r in visits:
            a, c, b = r["times"]
            lo = bisect.bisect_right(stamps, a - 450000) - 1
            hi = bisect.bisect_right(stamps, b + 460000)
            if lo < 0 or hi >= len(stamps) or len({x["part"] for x in fs[lo:hi]}) != 1:
                continue
            times = np.arange(a - 240000, b + 350000, 20000, dtype=np.int64)
            idx = (
                np.searchsorted(
                    stamps, times[:, None] - [180000, 120000, 60000, 0], side="right"
                )
                - 1
            )
            unique, inverse = np.unique(idx.flatten(), return_inverse=True)
            if (times - np.array(stamps)[idx[:, -1]]).max() > 50000:
                continue
            pts = [fs[j]["pts_us"] for j in unique]
            want = set(pts)
            imgs = {}
            stream.seek(int(min(pts) / 1e6 / v.time_base), stream=v)
            for fr in stream.decode(v):
                pt = round(fr.pts * v.time_base * 1e6)
                if pt > pts[-1]:
                    break
                if pt in want:
                    imgs[pt] = fr.reformat(
                        width=256, height=144, format="rgb24"
                    ).to_ndarray()
                if len(imgs) == len(pts):
                    break
            if len(imgs) != len(pts):
                continue
            np.savez(
                OUT / (r["name"] + ".npz"),
                rgb=[imgs[j] for j in pts],
                idx=inverse.reshape(idx.shape),
                times=times,
                frame_us=np.array(stamps)[unique],
            )
            result.append(r)
    return result


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    groups = {}
    for fold, rows in split().items():
        for r in rows:
            if len(r["items"]) == 1 and r["items"][0] in GOALS:
                groups.setdefault(r["sid"], []).append(dict(r, fold=fold))
    with ThreadPoolExecutor(5) as pool:
        data = sum(pool.map(collect, groups.items()), [])
    (OUT / "rows.json").write_text(
        json.dumps(data, ensure_ascii=False), encoding="utf8"
    )
    from collections import Counter

    print(Counter((r["fold"], r["items"][0]) for r in data))
