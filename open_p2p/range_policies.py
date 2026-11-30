"""Adapters for the local practice-range policies; none sends device input."""

from contextlib import contextmanager
import io
from itertools import count
import json
from pathlib import Path

from actions import ActionStep


def model_family(path, root):
    models = root / "models"
    for folder, family in (("GameScaling-0.8B-S3", "gamescaling"), ("Script2Play-4B", "script2play")):
        if path == models / folder and (path / "config.json").is_file():
            return family
    p2p = models / "Open-P2P-150M"
    if path in (p2p, p2p / "weights" / "150M" / "checkpoint-step=00500000.ckpt"):
        return "p2p-base"
    if path.is_file() and path.name == "offset_probe.pt":
        return "offset-aim-only"
    if path.is_file() and path.name == "spatial_student.pt":
        return "spatial-student"
    if path.is_file() and path.name == "temporal_action.pt":
        return "temporal-action-bc"
    if path.is_file() and path.name == "p2p_bc.pt":
        return "p2p-pretrained-bc"
    if (path / "best_visual.pt").is_file() or (path.is_file() and path.suffix == ".pt"):
        return "p2p-visual"
    raise ValueError(f"Unrecognized model path: {path}")


def base_policy():
    import offline_test as base

    state = base.prepare_model()
    state.reset()
    keys = {"1": "one", "2": "two", "3": "three", "4": "four", "LeftShift": "Shift", "RightShift": "Shift"}
    buttons = {"0": "LB", "1": "RB", "2": "MB"}

    def predict(history):
        image = history[-1].convert("RGB").resize((192, 192), base.Image.Resampling.HAMMING)
        tensor = base.torch.from_numpy(base.np.array(image)).permute(2, 0, 1).contiguous().to("cuda")
        with base.torch.inference_mode():
            action = state.get_action(tensor)
        held = [keys.get(k, k.upper() if len(k) == 1 else k) for k in action.keys]
        held.extend(buttons[b] for b in action.mouse_buttons)
        return (ActionStep(50_000, tuple(held), round(action.mouse_delta_x), round(action.mouse_delta_y)),), {}

    return predict


def server_policy(family, path, http):
    response = http.get("models")
    response.raise_for_status()
    if not any(item["id"] == family for item in response.json()["data"]):
        raise RuntimeError(f"Wrong local model server. Start repo\\scripts\\serve_{family}.cmd instead.")
    if family == "gamescaling":
        from gamescaling_policy import GameScalingPolicy
        from llm_client.vllm_client import RANGE_PROMPT, VLLMClient

        client = VLLMClient(http, family, prompt=RANGE_PROMPT, temperature=1, history_len=5,
                            reasoning=True, max_tokens=2048)
        policy = GameScalingPolicy(client)
        policy.reset()

        def predict(history):
            image = history[-1]
            buf = io.BytesIO()
            image.resize((854, 480)).save(buf, "JPEG", quality=90)
            steps = policy.act(buf.getvalue(), image.size)
            return steps, {"raw": policy.last_raw}
        return predict

    from script2play_live import action_chunk, encode_frame
    from script2play_probe import build_request, parse_action, system_prompt

    tokens = json.loads((path / "tokenizer.json").read_text(encoding="utf-8"))["added_tokens"]
    ids = {token["content"]: token["id"] for token in tokens}
    stop_ids = [ids[k] for k in ("<|action_end|>", "<|im_end|>")]
    prompt = system_prompt("VALORANT", "Aim at the visible stationary training robots and shoot them. "
                           "Do not interact with the practice console.")
    seeds = count()

    def predict(history):
        body = build_request(encode_frame(history[-1]), prompt, stop_ids, next(seeds))
        reply = http.post("chat/completions", json=body)
        reply.raise_for_status()
        choice = reply.json()["choices"][0]
        if choice.get("finish_reason") == "length":
            raise ValueError("Script2Play response exceeded its token limit")
        raw = choice["message"]["content"]
        return action_chunk(parse_action(raw)), {"raw": raw}

    return predict


@contextmanager
def open_policy(path, root, visual_loader):
    family = model_family(path, root)
    if family in ("script2play", "gamescaling"):
        import httpx

        with httpx.Client(base_url="http://127.0.0.1:8000/v1/", trust_env=False, timeout=30) as http:
            try:
                predict = server_policy(family, path, http)
            except httpx.ConnectError as exc:
                raise RuntimeError(f"Start repo\\scripts\\serve_{family}.cmd in a separate terminal.") from exc
            yield family, 1, lambda im: im, predict, .2
    elif family == "spatial-student":
        from spatial_student import SpatialPolicy
        yield family, 1, lambda im: im, SpatialPolicy(path).predict, .1
    elif family == "temporal-action-bc":
        from temporal_action_bc import TemporalPolicy
        policy = TemporalPolicy(path)
        yield family, 1, lambda im: im, policy.predict, policy.interval
    elif family == "p2p-pretrained-bc":
        print("Loading official P2P base and trained BC weights...", flush=True)
        from p2p_pretrained_bc import P2PPolicy, SIZE
        policy = P2PPolicy(path)
        yield family, SIZE, policy.preprocess, policy.predict, policy.interval
    elif family == "offset-aim-only":
        import sys
        sys.path.append(str(root / "tools" / "open_p2p"))
        from range_offset_aim import OffsetAim
        yield family, 8, lambda im: im, OffsetAim(path, root).predict, .1
    elif family == "p2p-base":
        yield family, 1, lambda im: im, base_policy(), .05
    else:
        size, prep, visual_predict = visual_loader(path)

        def predict(history):
            action = visual_predict(history)
            steps = []
            if action["dx"] or action["dy"]:
                steps.append(ActionStep(10_000, dx=action["dx"], dy=action["dy"]))
            if action["fire"]:
                steps.append(ActionStep(50_000, held_keys=("LB",)))
            return tuple(steps), action

        yield family, size, prep, predict, .1
