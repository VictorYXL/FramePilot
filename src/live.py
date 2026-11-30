import argparse
import io
import json
import math
import time
from itertools import count
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from threading import Event, Thread

from llm_client.provider import add_provider_args, open_client
from gamescaling_policy import GameScalingPolicy, InvalidPrediction
from pico_io import PicoExecutor, UnsupportedPicoAction
from windows_io import check_input_integrity, find, foreground, key_state, thread_dpi, window_frames


class DurationExpired(RuntimeError):
    pass


def wait_for_range_start(hwnd, title):
    down = bool(key_state(0x77) & 0x8000)
    print("READY: spawn the robots, then tap F8 with the game focused. Hold F12 to cancel.", flush=True)
    while True:
        if key_state(0x7B) & 0x8000 or find(None, title) != hwnd:
            raise RuntimeError("Cancelled before start: F12 held or target changed.")
        pressed = bool(key_state(0x77) & 0x8000)
        if pressed and not down and foreground() == hwnd:
            return
        down = pressed
        time.sleep(.015)


def main():
    parser = argparse.ArgumentParser(description="Observe a named Windows window. Input is opt-in.")
    parser.add_argument("--window", required=True, help="Exact top-level window title")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--snapshot", type=Path, help="Save a screenshot and exit without inference")
    mode.add_argument("--execute", action="store_true", help="Send Pico input in an authorized test environment")
    limit = parser.add_mutually_exclusive_group()
    limit.add_argument("--steps", type=int, help="Decision limit (default: 1 without --duration)")
    limit.add_argument("--duration", type=float, help="Input time budget in seconds after readiness")
    parser.add_argument("--port", help="Pico data serial port, e.g. COM4")
    parser.add_argument("--pico-sdk", type=Path,
                        default=Path(__file__).resolve().parents[2] / "tools" / "partner" / "va-input-sim-for-rd")
    parser.add_argument("--ready-key", action="store_true", help="Wait for F8 in the practice range instead of a countdown")
    parser.add_argument("--record-dir", type=Path, help="Record decision images and action trace in a new directory")
    parser.add_argument("--practice-range", action="store_true",
                        help="Use the official prompt template, reasoning and five-frame history for the range")
    add_provider_args(parser)
    args = parser.parse_args()
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration must be finite and positive")
    if args.duration is None and args.steps is None:
        args.steps = 1
    if args.execute and not args.port:
        parser.error("--port is required for Pico execution")
    if args.ready_key and not (args.execute and args.practice_range and args.provider == "vllm"):
        parser.error("--ready-key requires --execute --practice-range with local vLLM")
    if not thread_dpi(-4):
        parser.error("Cannot initialize per-monitor DPI handling")
    hwnd = find(None, args.window)
    if not hwnd:
        parser.error(f"Window not found: {args.window!r}")

    cancelled = Event()
    deadline = None

    def guard():
        if deadline is not None and time.monotonic() >= deadline:
            raise DurationExpired("Duration reached; input stopped.")
        if cancelled.is_set() or key_state(0x7B) & 0x8000 or find(None, args.window) != hwnd or foreground() != hwnd:
            cancelled.set()
            raise RuntimeError("Stopped: F12 held, target changed or window not in foreground.")

    if args.snapshot:
        with window_frames(hwnd) as grab:
            image = grab()
        args.snapshot.parent.mkdir(parents=True, exist_ok=True)
        image.save(args.snapshot)
        print(f"Saved {image.width}x{image.height}: {args.snapshot}")
        return
    if args.execute:
        try:
            check_input_integrity(hwnd)
        except (OSError, RuntimeError) as exc:
            parser.exit(1, f"{exc}\n")
        if not args.ready_key:
            print("Input armed in 5 seconds. Focus the target; hold F12 or switch away to stop.", flush=True)
            time.sleep(5)
    with open_client(args.provider, args.model, "http://127.0.0.1:8000/v1", trust_env=False,
                     practice_range=args.practice_range) as client, \
            window_frames(hwnd) as grab, ExitStack() as stack:
        trace = None
        if args.record_dir:
            args.record_dir.mkdir(parents=True, exist_ok=False)
            trace = stack.enter_context((args.record_dir / "trace.jsonl").open("x", encoding="utf-8"))
            config = dict(client=client.configuration(), image_size=[854, 480] if args.practice_range else [1280, 720],
                          input_backend="pico" if args.execute else None, port=args.port,
                          duration=args.duration, steps=args.steps)
            (args.record_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        if args.practice_range:
            print("Range profile: official prompt template; reasoning ON; history 5; 480p; 2048 tokens.", flush=True)
        policy = GameScalingPolicy(client)
        policy.reset()
        if args.execute:
            pico = stack.enter_context(PicoExecutor.open(args.port, args.pico_sdk))
            print(f"Pico ready on {args.port}: PONG and release acknowledged.", flush=True)
        if args.ready_key:
            grab()  # Check capture before reporting readiness; never use this frame for a decision.
            wait_for_range_start(hwnd, args.window)
        if args.duration is not None:
            deadline = time.monotonic() + args.duration
            print(f"Running for {args.duration:g} seconds; no actions after the deadline.", flush=True)
        if args.execute:
            guard()
            finished = Event()

            def watch():
                while not finished.wait(.01):
                    try:
                        guard()
                    except RuntimeError:
                        return

            watcher = Thread(target=watch, daemon=True)
            watcher.start()

            def stop_watch():
                finished.set()
                watcher.join()

            stack.callback(stop_watch)
        for step in count():
            if args.steps is not None and step >= args.steps:
                break
            if deadline is not None and time.monotonic() >= deadline:
                print("Duration reached; input stopped.", flush=True)
                break
            if args.execute:
                try:
                    guard()
                except DurationExpired as exc:
                    print(str(exc), flush=True)
                    break
            elif find(None, args.window) != hwnd:
                raise RuntimeError("Target window changed.")
            image = grab()
            size = image.size
            jpeg = io.BytesIO()
            if args.practice_range:
                image = image.resize((854, 480))
            else:
                image.thumbnail((1280, 720))
            image.save(jpeg, format="JPEG", quality=90)
            start = time.perf_counter()
            data = jpeg.getvalue()
            if trace:
                (args.record_dir / f"{step:04d}.jpg").write_bytes(data)
            if deadline is not None and time.monotonic() >= deadline:
                print("Duration reached during capture; input stopped.", flush=True)
                break
            try:
                chunk = policy.act(data, size)
            except InvalidPrediction as exc:
                if not args.practice_range:
                    raise
                record = dict(step=step, inference_ms=round((time.perf_counter()-start)*1000),
                              raw=exc.raw, error=str(exc), executed=False)
            else:
                record = dict(step=step, inference_ms=round((time.perf_counter()-start)*1000),
                              steps=[asdict(s) for s in chunk], executed=False,
                              input_backend="pico" if args.execute else None, raw=policy.last_raw)
                if args.execute:
                    execution_start = time.perf_counter()
                    execution_started = False
                    try:
                        guard()
                        execution_started = True
                        pico.execute(chunk, guard)
                        record["executed"] = True
                    except UnsupportedPicoAction as exc:
                        client.discard_last_prediction()
                        record["error"] = str(exc)
                    except DurationExpired as exc:
                        record["stop_reason"] = str(exc)
                        record["execution_interrupted"] = execution_started
                    record["execution_ms"] = round((time.perf_counter()-execution_start)*1000)
            if args.provider == "vllm":
                record["model_response"] = client.last_metadata
            line = json.dumps(record)
            print(line, flush=True)
            if trace:
                print(line, file=trace, flush=True)
        if trace:
            grab().save(args.record_dir / "final.jpg")


if __name__ == "__main__":
    main()
