"""One-shot horizontal motion check in a FramePilot-owned window."""

import argparse
import io
import json
import sys
import time
import tkinter as tk
from pathlib import Path

import httpx

from gamescaling_policy import GameScalingPolicy, InvalidPrediction
from llm_client.vllm_client import VLLMClient
from windows_io import foreground, key_state, thread_dpi, window_frames


PROMPT = """You are controlling a pointer in a desktop test. Move the white pointer toward the green dot.
Predict the next 200 ms of keyboard and mouse input.
Output <|action_start|>X Y Z ; g1 ; g2 ; g3 ; g4 ; g5 ; g6<|action_end|>.
X and Y are relative mouse motion in thousandths of screen width and height;
Z is scroll notches. Each group lists keys held during one 33 ms step.
An empty group holds no keys. Output the action directly."""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="COM4")
    args = parser.parse_args()
    sdk = Path(__file__).resolve().parents[2] / "Data" / "va-input-sim-for-rd"
    if not (sdk / "backend_hid.py").is_file():
        parser.exit(1, f"Partner Pico SDK not found: {sdk}\n")
    sys.path.insert(0, str(sdk))
    from backend_hid import WinSerial
    from protocol import encode_mouse_move, encode_ping

    if not thread_dpi(-4):
        raise RuntimeError("Cannot initialize per-monitor DPI handling.")
    with httpx.Client(base_url="http://127.0.0.1:8000/v1", trust_env=False, timeout=30) as http:
        models = http.get("models")
        models.raise_for_status()
        if not any(m["id"] == "gamescaling" for m in models.json()["data"]):
            raise RuntimeError("Local GameScaling model is not available.")
        policy = GameScalingPolicy(VLLMClient(http, prompt=PROMPT, action_prefix=True, temperature=1))
        with WinSerial(args.port) as serial:
            serial.write(encode_ping())
            reply = b""
            deadline = time.monotonic() + 2
            while b"PONG" not in reply.splitlines() and time.monotonic() < deadline:
                reply += serial.read()
                time.sleep(.01)
            if b"PONG" not in reply.splitlines():
                raise RuntimeError(f"No Pico PONG on {args.port}. No motion sent.")

            root = tk.Tk()
            try:
                root.overrideredirect(True)
                root.geometry(f"640x360+{max(0,(root.winfo_screenwidth()-640)//2)}+100")
                canvas = tk.Canvas(root, bg="#243348", highlightthickness=0)
                canvas.pack(fill="both", expand=True)
                marker = canvas.create_oval(314, 174, 326, 186, fill="white")
                canvas.create_oval(440, 165, 470, 195, fill="#38df79")
                root.update()
                hwnd = int(root.wm_frame(), 16)

                def guard():
                    if foreground() != hwnd or key_state(0x7B) & 0x8000:
                        raise RuntimeError("Stopped: receiver not focused or F12 held.")

                guard()
                canvas.event_generate("<Motion>", warp=True, x=320, y=180)
                root.update()
                start = canvas.winfo_pointerxy()
                events = []

                def receive(e):
                    events.append((e.x_root, e.y_root))
                    canvas.coords(marker, e.x-6, e.y-6, e.x+6, e.y+6)

                canvas.bind("<Motion>", receive)
                with window_frames(hwnd) as grab:
                    image = grab()
                jpeg = io.BytesIO()
                image.save(jpeg, "JPEG")
                for attempt in range(1, 5):
                    guard()
                    try:
                        chunk = policy.act(jpeg.getvalue(), image.size)
                    except InvalidPrediction as exc:
                        print(f"Attempt {attempt}: {exc}: {exc.raw!r}", flush=True)
                        continue
                    dx = sum(step.dx for step in chunk)
                    if dx:
                        break
                    print(f"Attempt {attempt}: no horizontal motion.", flush=True)
                else:
                    raise RuntimeError("Model produced no usable horizontal motion. No input sent.")

                root.update()
                guard()
                if canvas.winfo_pointerxy() != start or canvas.winfo_containing(*start) != canvas:
                    raise RuntimeError("Pointer moved or left receiver during inference. No input sent.")
                sent = max(-20, min(20, dx))
                events.clear()
                serial.write(encode_mouse_move(sent, 0))
                deadline = time.monotonic() + 1
                while time.monotonic() < deadline:
                    root.update()
                    guard()
                    if events:
                        break
                    time.sleep(.005)
                observed = events[-1][0] - start[0] if events else 0
                print(json.dumps(dict(port=args.port, attempt=attempt, model_dx=dx,
                                      sent_dx=sent, receiver_dx_px=observed)))
                if observed * sent <= 0:
                    raise RuntimeError("No matching horizontal movement received by the canvas.")
            finally:
                root.destroy()


if __name__ == "__main__":
    main()
