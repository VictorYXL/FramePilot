"""Reuse v1.2 visit timings and v1.3 causal frame extraction."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import prepare_loop
from train_basket import split, GOALS

OUT = Path("others/temp/va13_retrain/data")
if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    prepare_loop.OUT = OUT
    groups = {}
    for fold, rows in split().items():
        for r in rows:
            if len(r["items"]) > 3 or not all(i in GOALS for i in r["items"]):
                continue
            a, *clicks, b = r["times"]
            groups.setdefault(r["sid"], []).append(
                dict(r, fold=fold, times=[a, clicks[0], b], clicks=clicks)
            )
    with ThreadPoolExecutor(6) as pool:
        records = sum(pool.map(prepare_loop.collect, groups.items()), [])
    (OUT / "rows.json").write_text(json.dumps(records, ensure_ascii=False))
    from collections import Counter

    print(Counter((r["fold"], len(r["items"])) for r in records))
