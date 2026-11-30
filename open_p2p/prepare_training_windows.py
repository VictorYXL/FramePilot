"""Build a training-window manifest from reviewed episodes and aligned policy traces."""

import argparse
import json
from pathlib import Path

from trace_bc_data import load_source_windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True, help="Clean dataset containing episodes.jsonl")
    parser.add_argument("--sources", nargs="+", required=True, help="Training sessions only; exclude validation and regression sessions")
    parser.add_argument("--output", type=Path, required=True, help="New directory for manifest.json")
    args = parser.parse_args()
    windows, sessions = [], set()
    for source in args.sources:
        rows, session, _ = load_source_windows(args.data_root.resolve(), args.dataset, source, "train")
        if session in sessions:
            parser.error(f"Duplicate source session: {source}")
        sessions.add(session)
        windows.extend(rows)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "manifest.json").open("x", encoding="utf-8") as target:
        json.dump({"training_windows": {"single": windows}}, target)


if __name__ == "__main__":
    main()
