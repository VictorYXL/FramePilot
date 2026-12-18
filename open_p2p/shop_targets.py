"""Only for making labels. Cursor values are never read by the policy."""

from pathlib import Path
import numpy as np, json, collections

p = Path("others/temp/va_v1")
rows = json.loads((p / "rows.json").read_text())
for sid in sorted(set(x["sid"] for x in rows)):
    d = Path("data/20261215_annotation") / sid
    res = json.loads((d / "session.json").read_text())["capture"]["stored_resolution"]
    scale = np.array([res["width"], res["height"]])
    frames = np.array(
        [
            [x["t_us"], x["cursor_x"], x["cursor_y"]]
            for x in map(json.loads, open(d / "source/frames.jsonl"))
        ],
        float,
    )
    for i, r in enumerate(rows):
        if r["sid"] != sid:
            continue
        a, c, b = r["start"], r["click"], r["end"]

        def pos(t):
            return (
                frames[np.searchsorted(frames[:, 0], t, side="right") - 1, 1:] / scale
            )

        dest = pos(c)
        print(i, r["item"], dest.round(3))
        for off in r["offsets"]:
            f = p / f"{r['name']}_{off}.npz"
            with np.load(f) as z:
                y = z["actions"].astype(float)
            prev = np.array([0.5, 0.5])
            for k in range(len(y)):
                t = a - off + 50000 * (k + 1)
                cur = prev if t < a + 65000 else pos(min(t, c))
                if not np.isfinite(cur).all():
                    raise ValueError(i)
                y[k, 2:] = (cur - prev) * [960, 540]
                prev = cur
            np.save(f.with_suffix(".npy"), y)
