import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from actions import ActionStep
from pico_io import PicoExecutor
from windows_io import check_input_integrity, foreground, key_state, thread_dpi, window_frames


def landmark_shifts(before, after):
    a, b = [cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY) for im in (before, after)]
    if a.shape != b.shape:
        raise ValueError("Capture size changed during measurement.")
    h, w = a.shape
    result = []
    for center in (.30, .50, .70):
        x, y = int(w * (center - .05)), int(h * .20)
        patch = a[y:y + h // 8, x:x + w // 10]
        if patch.std() < 5:
            continue
        scores = cv2.matchTemplate(b, patch, cv2.TM_CCOEFF_NORMED)
        _, score, _, (xx, yy) = cv2.minMaxLoc(scores)
        result.append(dict(dx=xx-x, dy=yy-y, correlation=round(score, 4)))
    return result


def axis_delta(axis, amount):
    if axis == "x":
        return amount, 0
    if axis == "y":
        return 0, amount
    raise ValueError(f"Unsupported axis: {axis}")


def main():
    parser = argparse.ArgumentParser(description="Measure Pico mouse response in the practice range.")
    parser.add_argument("hwnd", type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", required=True, help="Pico data serial port")
    parser.add_argument("--axis", choices=("x", "y"), default="x")
    parser.add_argument("--pico-sdk", type=Path,
                        default=Path(__file__).resolve().parents[2] / "Data" / "va-input-sim-for-rd")
    args = parser.parse_args()
    if not thread_dpi(-4):
        raise RuntimeError("Cannot initialize per-monitor DPI handling.")
    check_input_integrity(args.hwnd)

    def guard():
        if foreground() != args.hwnd or key_state(0x7B) & 0x8000:
            raise RuntimeError("Stopped: focus lost or F12 held.")

    args.out.mkdir(parents=True, exist_ok=False)
    with PicoExecutor.open(args.port, args.pico_sdk) as pico, window_frames(args.hwnd) as grab:
        print("READY: focus the practice range, face a textured wall, then tap F8. F12 cancels.", flush=True)
        held = bool(key_state(0x77) & 0x8000)
        while True:
            if key_state(0x7B) & 0x8000:
                raise RuntimeError("Cancelled before input.")
            down = bool(key_state(0x77) & 0x8000)
            if down and not held and foreground() == args.hwnd:
                break
            held = down
            time.sleep(.015)
        guard()
        before = grab()
        before.save(args.out / "before.png")
        phases = [("idle", 0), ("right" if args.axis == "x" else "positive", 48),
                  ("left" if args.axis == "x" else "negative", -48)]
        for label, amount in phases:
            dx, dy = axis_delta(args.axis, amount // 6)
            pico.execute((ActionStep(33_333, dx=dx, dy=dy),) * 6, guard)
            time.sleep(.15)
            guard()
            after = grab()
            after.save(args.out / f"{label}.png")
            row = dict(phase=label, input_backend="pico", axis=args.axis,
                       input_dx=dx * 6, input_dy=dy * 6,
                       landmarks=landmark_shifts(before, after))
            line = json.dumps(row)
            with (args.out / "trace.jsonl").open("a", encoding="utf-8") as log:
                print(line, file=log)
            print(line, flush=True)
            before = after


if __name__ == "__main__":
    main()
