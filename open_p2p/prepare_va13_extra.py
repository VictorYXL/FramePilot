"""Check secondary annotations against event IDs, balances and training split."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json, numpy as np
from prepare_va13 import OUT
from train_basket import split, GOALS
import prepare_loop

ROOT = OUT.parent / "async"


def main():
    groups = {}
    base = split()
    old = {x["sid"] for rows in base.values() for x in rows}
    rows = json.loads((ROOT / "review_set.json").read_text())
    for x in rows:
        sid = x["sid"]
        assert sid not in old
        audit = json.loads((ROOT / "review" / sid / "shop001.json").read_text())
        buys = audit["buys"]
        if audit["issues"] or len(buys) != len(x["items"]):
            continue
        if not all(
            q[:3] == [seq, item, "self"]
            and isinstance(q[3], int)
            and isinstance(q[4], int)
            and q[3] > q[4] >= 0
            for q, seq, item in zip(buys, x["seq"], x["items"])
        ):
            continue
        if any(l[4] != r[3] for l, r in zip(buys, buys[1:])):
            continue
        a, *cs, b = x["times"]
        groups[sid] = [dict(x, fold="train", times=[a, cs[0], b], clicks=cs)]
    prepare_loop.OUT = OUT
    with ThreadPoolExecutor(4) as pool:
        extra = sum(pool.map(prepare_loop.collect, groups.items()), [])
    (OUT / "extra.json").write_text(json.dumps(extra, ensure_ascii=False, indent=2))
    profiles = []
    for row in base["train"]:
        for j, path in enumerate(row["paths"]):
            p = np.asarray(path)
            d = p[-1] - p[0]
            if (
                not j
                or np.linalg.norm(d) <= 60
                or not np.all((p >= 0) & (p <= [960, 540]))
            ):
                continue
            # Treat unsupported items only as examples of motion, never as goal labels.
            progress = np.clip((p - p[0]) @ d / (d @ d), 0, 1)
            profiles.append(
                dict(
                    source=row["name"],
                    index=j,
                    progress=progress.tolist(),
                    supported=row["items"][j] in GOALS,
                )
            )
    (OUT / "progress.json").write_text(json.dumps(profiles))
    print(
        len(extra),
        "additional visits",
        len(profiles),
        "profiles",
        sum(p["supported"] for p in profiles),
        "supported destinations",
    )


if __name__ == "__main__":
    main()
