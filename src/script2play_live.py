"""Run Script2Play in a focused VALORANT window with a hard time limit."""

import argparse
import base64
import io
import json
import math
import tempfile
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import httpx
from PIL import Image

from actions import ActionStep
from pico_io import BUTTONS, KEYS, PicoExecutor, UnsupportedPicoAction
from script2play_probe import build_request, parse_action, system_prompt
from windows_io import check_input_integrity, find, foreground, minimized, thread_dpi, window_frames


PICO_COUNTS_PER_DEGREE = 60 / (60 / 18.6)
MAX_STEP_COUNTS = 127


class StopRun(RuntimeError):
    pass


def action_chunk(action: dict) -> tuple[ActionStep, ...]:
    if action["scroll_notches"]:
        raise UnsupportedPicoAction("Pico firmware does not support scroll actions.")
    unknown = {key for group in action["held_keys"] for key in group} - KEYS.keys() - BUTTONS.keys()
    if unknown:
        raise UnsupportedPicoAction(f"Unsupported keys: {sorted(unknown)}")
    total = [
        round(value * 0.15 * PICO_COUNTS_PER_DEGREE)
        for value in action["mouse_units"]
    ]
    max_total = MAX_STEP_COUNTS * 4
    total = [max(-max_total, min(max_total, value)) for value in total]
    deltas = []
    for axis in total:
        edges = [round(i * axis / 4) for i in range(5)]
        deltas.append([edges[i + 1] - edges[i] for i in range(4)])
    return tuple(
        ActionStep(50_000, tuple(keys), deltas[0][i], deltas[1][i])
        for i, keys in enumerate(action["held_keys"])
    )


def encode_frame(image: Image.Image) -> bytes:
    image = image.convert("RGB")
    if image.width != 832:
        image = image.resize((832, round(image.height * 832 / image.width)), Image.Resampling.BICUBIC)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=88)
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", default="VALORANT  ")
    parser.add_argument("--port", required=True)
    parser.add_argument("--start-delay", type=float, default=5)
    parser.add_argument("--duration", type=float, default=30)
    parser.add_argument("--pico-sdk", type=Path,
                        default=Path(__file__).resolve().parents[2] / "tools" / "partner" / "va-input-sim-for-rd")
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(__file__).resolve().parents[2] / "models" / "Script2Play-4B")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not math.isfinite(args.start_delay) or args.start_delay < 0:
        parser.error("--start-delay must be finite and non-negative")
    if not math.isfinite(args.duration) or not 0 < args.duration <= 30:
        parser.error("--duration must be greater than 0 and no more than 30 seconds")
    hwnd = find(None, args.window)
    if not hwnd or minimized(hwnd):
        parser.error("VALORANT must be open and restored.")
    if not thread_dpi(-4):
        parser.error("Cannot initialize per-monitor DPI handling.")
    try:
        check_input_integrity(hwnd)
    except (OSError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")

    out = args.out or Path(tempfile.gettempdir()) / "FramePilot" / (
        "script2play-live-" + datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    tokenizer = json.loads((args.checkpoint / "tokenizer.json").read_text(encoding="utf-8"))
    added = {token["content"]: token["id"] for token in tokenizer["added_tokens"]}
    stop_ids = [added[name] for name in ("<|action_end|>", "<|im_end|>")]
    prompt = system_prompt("VALORANT", "Aim at the visible stationary training robots and shoot them. "
                           "Do not interact with the practice console.")
    out.mkdir(parents=True, exist_ok=False)
    config = dict(model="script2play", window=args.window, port=args.port,
                  start_delay_s=args.start_delay, duration_s=args.duration,
                  prompt=prompt, image_width=832, jpeg_quality=88,
                  pico_counts_per_model_unit=0.15 * PICO_COUNTS_PER_DEGREE,
                  calibration="60 Pico counts produced about 60px scene shift on 1920px capture",
                  per_step_mouse_cap=MAX_STEP_COUNTS, executed=True)
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    deadline = None

    def guard():
        if deadline is not None and time.monotonic() >= deadline:
            raise StopRun("Time limit reached.")

    with httpx.Client(base_url="http://127.0.0.1:8000/v1/", trust_env=False, timeout=180) as http:
        models = http.get("models")
        models.raise_for_status()
        if "script2play" not in [item["id"] for item in models.json()["data"]]:
            raise RuntimeError("The local server is not serving Script2Play.")
        with window_frames(hwnd) as grab, PicoExecutor.open(args.port, args.pico_sdk) as pico, \
                (out / "trace.jsonl").open("x", encoding="utf-8") as trace:
            grab()
            print(f"Taking control in {args.start_delay:g}s; focus VALORANT now.", flush=True)
            time.sleep(args.start_delay)
            if foreground() != hwnd:
                raise RuntimeError("VALORANT is not foreground after the start delay; no input sent.")
            deadline = time.monotonic() + args.duration
            print(f"Running Script2Play for {args.duration:g}s; focus loss will not stop input.",
                  flush=True)
            index = 0
            last_image = None
            while True:
                try:
                    guard()
                except StopRun as exc:
                    print(str(exc), flush=True)
                    break
                image = grab()
                last_image = image
                jpeg = encode_frame(image)
                (out / f"{index:04d}.jpg").write_bytes(jpeg)
                started = time.perf_counter()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    response = http.post(
                        "chat/completions", json=build_request(jpeg, prompt, stop_ids, index),
                        timeout=max(.1, min(30, remaining)),
                    )
                except httpx.TimeoutException:
                    if time.monotonic() >= deadline:
                        print("Time limit reached during inference.", flush=True)
                        break
                    raise
                response.raise_for_status()
                choice = response.json()["choices"][0]
                raw = choice["message"]["content"]
                record = dict(index=index, inference_ms=round((time.perf_counter()-started)*1000),
                              raw=raw, finish_reason=choice.get("finish_reason"), executed=False)
                try:
                    if choice.get("finish_reason") == "length":
                        raise ValueError("Incomplete output: token limit reached.")
                    action = parse_action(raw)
                    chunk = action_chunk(action)
                    record["action"] = action
                    record["pico_steps"] = [asdict(step) for step in chunk]
                    guard()
                    pico.execute(chunk, guard)
                    record["executed"] = True
                except (ValueError, StopRun) as exc:
                    record["error"] = str(exc)
                    if isinstance(exc, StopRun):
                        record["stop_reason"] = str(exc)
                except UnsupportedPicoAction as exc:
                    record["error"] = str(exc)
                record["usage"] = response.json().get("usage")
                line = json.dumps(record)
                print(line, file=trace, flush=True)
                print(line, flush=True)
                index += 1
                if record.get("stop_reason"):
                    break
            if last_image is not None:
                last_image.save(out / "final.jpg")
    print(f"Results: {out}", flush=True)


if __name__ == "__main__":
    main()
