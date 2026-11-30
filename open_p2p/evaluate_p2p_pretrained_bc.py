"""Exercise the actual P2P BC deployment adapter on saved frames, without device input."""

import argparse
from collections import deque
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch
from PIL import Image

import p2p_pretrained_bc as policy
from train_temporal_action_bc import DATA, KEYS, metrics, segments, trace_bc_data

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def archived(checkpoint, log):
    frames = [r for r in map(json.loads, log.read_text(encoding="utf-8").splitlines()) if r["type"] == "frame"]
    if len(frames) < policy.SIZE:
        raise ValueError(f"Not enough saved frames: {log}")
    runtime = policy.P2PPolicy(checkpoint)
    history = deque(maxlen=policy.SIZE)
    decisions, elapsed = [], []
    for row in frames:
        path = (log.parent/row["path"]).resolve()
        if not path.is_relative_to(log.parent.resolve()):
            raise ValueError(f"Unsafe frame path: {path}")
        with Image.open(path) as image, patch("p2p_pretrained_bc.time.perf_counter", return_value=row["frame_qpc_ns"]/1e9):
            history.append(runtime.preprocess(image))
        if len(history) == policy.SIZE:
            started = time.monotonic()
            _, result = runtime.predict(history)
            elapsed.append(time.monotonic()-started)
            decisions.append({"frame": row["path"], **result})
    return {"log": str(log), "frames": len(frames), "decisions": decisions,
            "fire": sum(r["fire"] for r in decisions), "move": sum(bool(r["dx"] or r["dy"]) for r in decisions),
            "mean_policy_ms": 1000*sum(elapsed[1:])/max(1,len(elapsed)-1)}


def verify(checkpoint, expected):
    windows, _, _ = trace_bc_data.load_source_windows(DATA, DATA/"single_front_clean", "single_front_9", "validation")
    runtime = policy.P2PPolicy(checkpoint)
    pred, truth = [], []
    for run in segments(windows):
        runtime.past = deque([(0, 0, 0, False)] * (policy.SIZE-1), maxlen=policy.SIZE-1)
        history = deque(maxlen=policy.SIZE)
        for row in run:
            c = row["cell"]
            with Image.open(Path(row["path"])/c["frame"]) as image, patch("p2p_pretrained_bc.time.perf_counter", return_value=c["frame_received_qpc_ns"]/1e9):
                history.append(runtime.preprocess(image))
            if len(history) == policy.SIZE:
                steps, _ = runtime.predict(history)
                step = steps[0]
                pred.append([step.dx, step.dy, *[float(k in step.held_keys) for k in KEYS]])
                truth.append([c["dx"], c["dy"], *[float(c["left_down"]) if k == "LB" else 0 for k in KEYS]])
    p, y = torch.tensor(pred, device="cuda"), torch.tensor(truth, device="cuda")
    result = metrics((p[:, :2], p[:, 2:]), (y[:, :2], y[:, 2:]))
    if result != expected:
        raise ValueError(f"Deployment replay differs from training evaluation: {result} vs {expected}")
    return {"identical_metrics": True, "result": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--log", type=Path, action="append", default=[])
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = {"checkpoint": str(args.checkpoint)}
    if args.summary:
        expected = json.loads(args.summary.read_text())["sets"]["single_front_9"]
        report["deployment_verification"] = verify(args.checkpoint, expected)
        print(json.dumps(report["deployment_verification"]), flush=True)
    report["archives"] = []
    for log in args.log:
        result = archived(args.checkpoint, log)
        report["archives"].append(result)
        print(json.dumps({k:v for k,v in result.items() if k != "decisions"}), flush=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
