"""Read-only Script2Play screenshot inference; no input executor is imported."""

import argparse
import base64
import io
import json
import re
import time
from pathlib import Path

import httpx
from PIL import Image


MODEL_REVISION = "0e71811b045e0cbf9c4a0b2cbeb141ed25f91e63"
REFERENCE = "https://github.com/AssetTool-Labs/script2play-inference/tree/36b740d36e68b27670f31285fd699f354dedcac5"
NAMED_KEYS = {
    "Space", "Shift", "Ctrl", "Alt", "Tab", "Esc", "Enter", "Back", "Caps",
    "Up", "Down", "Left", "Right", "LB", "RB", "MB",
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "zero",
    "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine",
    "Ten", "Eleven", "Twelve",
}


def parse_action(raw: str) -> dict:
    text = raw.strip()
    if text.startswith("<|action_start|>"):
        text = text[len("<|action_start|>"):].strip()
    if text.endswith("<|action_end|>"):
        text = text[:-len("<|action_end|>")].strip()
    mouse, *groups = text.split(";")
    if len(groups) != 4 or not re.fullmatch(r"\s*-?\d+\s+-?\d+\s+-?\d+\s*", mouse):
        raise ValueError("Expected three integer mouse values and four key groups.")
    keys = [group.split() for group in groups]
    if any(len(group) > 4 for group in keys):
        raise ValueError("More than four keys in a step.")
    unknown = {key for group in keys for key in group
               if key not in NAMED_KEYS and not re.fullmatch(r"[A-Z]", key)}
    if unknown:
        raise ValueError(f"Unknown action keys: {sorted(unknown)}")
    dx, dy, scroll = map(int, mouse.split())
    return dict(mouse_units=[dx, dy], reference_turn_degrees=[dx * .15, dy * .15],
                scroll_notches=scroll, step_duration_ms=50, held_keys=keys)


def encode_image(path: Path) -> bytes:
    with Image.open(path) as source:
        image = source.convert("RGB")
        if image.width != 832:
            image = image.resize((832, round(image.height * 832 / image.width)), Image.Resampling.BICUBIC)
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=88)
        return buffer.getvalue()


def system_prompt(game_label: str, task: str) -> str:
    task = task.strip()
    if not task:
        raise ValueError("Task must not be empty.")
    task = task[0].upper() + task[1:]
    if task[-1] not in ".!?":
        task += "."
    return (
        f"You are an experienced {game_label} PC player, proficient in keyboard and mouse operations. "
        "Based on the current game screen, plan the next 200ms of actions, consisting of 4 "
        "steps. Each step is spaced 50ms apart.\n"
        f"Your current task is: {task}"
    )


def build_request(jpeg: bytes, prompt: str, stop_ids: list[int], seed: int) -> dict:
    return dict(
        model="script2play",
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": [{"type": "image_url", "image_url": {
                "url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")}}]},
        ],
        temperature=.8, top_p=.99, max_tokens=48, skip_special_tokens=True,
        chat_template_kwargs={"enable_thinking": False}, stop_token_ids=stop_ids, seed=seed,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(__file__).resolve().parents[2] / "models" / "Script2Play-4B")
    parser.add_argument("--game-label", default="VALORANT")
    parser.add_argument("--task", default="Aim at the visible stationary training robots and shoot them. "
                        "Do not interact with the practice console.")
    parser.add_argument("--repeat", type=int, default=3, help="Independent seeds per image")
    parser.add_argument("--out", type=Path, required=True, help="New results directory")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    for path in args.images:
        if not path.is_file():
            parser.error(f"Image not found: {path}")
    tokenizer = json.loads((args.checkpoint / "tokenizer.json").read_text(encoding="utf-8"))
    added = {token["content"]: token["id"] for token in tokenizer["added_tokens"]}
    stop_ids = [added[name] for name in ("<|action_end|>", "<|im_end|>")]
    prompt = system_prompt(args.game_label, args.task)
    with httpx.Client(base_url="http://127.0.0.1:8000/v1/", trust_env=False, timeout=180) as http:
        response = http.get("models")
        response.raise_for_status()
        if "script2play" not in [model["id"] for model in response.json()["data"]]:
            raise RuntimeError("The local server is not serving script2play; no inference sent.")
        args.out.mkdir(parents=True, exist_ok=False)
        metadata = build_request(b"", prompt, stop_ids, 0)
        metadata.pop("messages")
        metadata.update(prompt=prompt, checkpoint=str(args.checkpoint.resolve()), reference=REFERENCE,
                        checkpoint_revision=MODEL_REVISION, image_width=832, jpeg_quality=88,
                        read_only=True, action_units="model pixels; reference gain 0.15 degrees/unit; "
                        "not calibrated Pico counts", repeat=args.repeat)
        (args.out / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        with (args.out / "trace.jsonl").open("x", encoding="utf-8") as trace:
            for index, image in enumerate(args.images):
                jpeg = encode_image(image)
                (args.out / f"{index:04d}.jpg").write_bytes(jpeg)
                for seed in range(args.repeat):
                    start = time.perf_counter()
                    response = http.post("chat/completions", json=build_request(jpeg, prompt, stop_ids, seed))
                    response.raise_for_status()
                    payload = response.json()
                    choice = payload["choices"][0]
                    raw = choice["message"]["content"]
                    if not isinstance(raw, str):
                        raise ValueError("Script2Play response content must be text.")
                    record = dict(image=str(image.resolve()), seed=seed,
                                  inference_ms=round((time.perf_counter()-start)*1000),
                                  raw=raw, finish_reason=choice.get("finish_reason"),
                                  usage=payload.get("usage"), executed=False)
                    try:
                        if choice.get("finish_reason") == "length":
                            raise ValueError("Output token limit reached; prediction may be incomplete.")
                        record["action"] = parse_action(raw)
                    except ValueError as exc:
                        record["error"] = str(exc)
                    line = json.dumps(record)
                    print(line, file=trace, flush=True)
                    print(line, flush=True)


if __name__ == "__main__":
    main()
