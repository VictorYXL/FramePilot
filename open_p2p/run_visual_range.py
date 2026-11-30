"""Run a trained visual policy in the foreground VALORANT practice range."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
TITLE = "VALORANT  "


class Stopped(Exception):
    pass


@contextmanager
def frame_archive(directory):
    directory.mkdir()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = None

        def save(frame, stamp):
            nonlocal pending
            if pending is not None:
                pending.result()
            path = directory / f"{stamp}.png"
            pending = pool.submit(frame.save, path, format="PNG", compress_level=1)
            return str(Path(directory.name) / path.name)

        try:
            yield save
        finally:
            if pending is not None:
                pending.result()


def load_policy(path):
    print("Loading PyTorch and visual policy runtime...", flush=True)
    sys.path.append(str(ROOT / "tools" / "open_p2p"))
    import rollout_trace_bc as rt

    if path.is_dir():
        path = path / "best_visual.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    view = json.loads(path.with_name("manifest.json").read_text(encoding="utf-8"))["view"]
    if view not in ("center", "full"):
        raise ValueError(f"Unknown model view: {view}")
    print("Preparing base model on GPU...", flush=True)
    model = rt.train_bc.prepare_model()
    print(f"Loading trained weights: {path}", flush=True)
    checkpoint = rt.train_trace_visual.load_checkpoint(model, path)
    threshold, moves = checkpoint["threshold"], checkpoint["move_thresholds"]
    size = rt.train_bc.bc_data.WINDOW_SIZE
    window = {"path": "", "cells": [{"frame_index": i, "left_down": False} for i in range(size)]}

    def predict(history):
        frames = {("", i): frame for i, frame in enumerate(history)}
        prob, _, x, y, *_ = rt.rollout_batch(model, [window], frames, threshold, moves, no_action_history=True)
        p = prob[0, -1].item()
        return {"probability": p, "fire": p >= threshold,
                "dx": round(rt.MOUSE_X_BIN_CENTERS[x[0, -1, 0].item()]),
                "dy": round(rt.MOUSE_Y_BIN_CENTERS[y[0, -1, 0].item()])}

    return size, lambda image: rt.train_trace_bc.preprocess_frame(image, view), predict


def run(args):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from range_policies import open_policy

    path = args.model.resolve()
    with open_policy(path, ROOT, load_policy) as policy:
        run_session(args, path, *policy)


def run_session(args, path, family, size, preprocess, predict, interval):
    from pico_io import PicoExecutor, UnsupportedPicoAction
    from windows_io import check_input_integrity, find, foreground, key_state, thread_dpi, window_frames

    if not thread_dpi(-4):
        raise OSError("Could not enable per-monitor DPI awareness")
    hwnd = find(None, TITLE)
    if not hwnd:
        raise RuntimeError("VALORANT window not found. Open the practice range first.")
    if not args.observe:
        check_input_integrity(hwnd)
    stop = threading.Event()
    active = threading.Event()

    def interrupted():
        return (key_state(0x7B) & 0x8000 or find(None, TITLE) != hwnd
                or (active.is_set() and foreground() != hwnd))

    def guard():
        if stop.is_set() or interrupted():
            raise Stopped

    def watch():
        while not stop.wait(.01):
            if interrupted():
                stop.set()
                return

    history = deque(maxlen=size)
    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        print("Opening game window capture...", flush=True)
        with window_frames(hwnd) as grab:
            print("READY: focus the practice range and tap F8 to start. F12 exits.", flush=True)
            prev = key_state(0x77) & 0x8000
            while True:
                guard()
                down = key_state(0x77) & 0x8000
                if down and not prev:
                    if foreground() == hwnd:
                        break
                    print("F8 detected but ignored: focus VALORANT and tap F8 again.", flush=True)
                prev = down
                stop.wait(.01)
            active.set()
            guard()
            logs = args.output_dir.resolve() if args.output_dir is not None else ROOT / "data" / "collected" / "static_target" / "visual_range"
            logs.mkdir(parents=True, exist_ok=True)
            log = logs / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".jsonl")
            print(f"{'OBSERVE' if args.observe else 'PICO'}: {path}\nLog: {log}", flush=True)
            archive = frame_archive(log.with_suffix(".frames")) if args.save_frames else nullcontext(None)
            with log.open("x", encoding="utf-8", buffering=1) as output, archive as save:
                def record(kind, **fields):
                    print(json.dumps({"type": kind, "qpc_ns": time.perf_counter_ns(), **fields}), file=output)

                record("start", model=str(path), family=family, observe=args.observe, port=None if args.observe else args.port)
                device = nullcontext(None) if args.observe else PicoExecutor.open(args.port, ROOT / "tools" / "partner" / "va-input-sim-for-rd")
                with device as pico:
                    while True:
                        guard()
                        started = time.monotonic()
                        frame = grab()
                        captured = time.perf_counter_ns()
                        if save:
                            record("frame", frame_qpc_ns=captured, path=save(frame, captured))
                        history.append(preprocess(frame))
                        if len(history) == size:
                            try:
                                steps, metadata = predict(history)
                            except ValueError as exc:
                                if family not in ("gamescaling", "script2play"):
                                    raise
                                record("invalid_prediction", reason=str(exc))
                                guard()
                                continue
                            guard()
                            record("prediction", frame_qpc_ns=captured, steps=[asdict(s) for s in steps], **metadata)
                            if pico and steps:
                                try:
                                    pico.execute(steps, guard, lambda event: record("ack", frame_qpc_ns=captured, command=event))
                                except UnsupportedPicoAction as exc:
                                    record("unsupported_action", reason=str(exc))
                        stop.wait(max(0, interval - (time.monotonic() - started)))
    except Stopped:
        print("Stopped: F12, window closed, or game lost focus.", flush=True)
    finally:
        stop.set()
        watcher.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="Local GameScaling, Script2Play, or Open-P2P-150M directory, official P2P .ckpt, visual run/best_visual.pt, offset_probe.pt, spatial_student.pt, temporal_action.pt, or p2p_bc.pt")
    parser.add_argument("--port", default="COM4", help="Practice range Pico serial port (default COM4)")
    parser.add_argument("--output-dir", "--output", type=Path, help="Directory for timestamped JSONL logs (default: data\\collected\\static_target\\visual_range under the project root)")
    parser.add_argument("--observe", action="store_true", help="Log predictions only; never open Pico")
    parser.add_argument("--save-frames", action="store_true", help="Save full client frames including history warmup as lossless PNG beside the log")
    run(parser.parse_args())
