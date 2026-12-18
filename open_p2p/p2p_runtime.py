"""Run P2P on recorded frames only; no keyboard or mouse events are sent."""

import hashlib
import json
from pathlib import Path
import sys
import time
import types

import cv2
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[1]
EXPERIMENTS = WORKSPACE / "others" / "temp" / "experiments" / "open_p2p"
ASSETS = WORKSPACE / "tools" / "open_p2p"
SOURCE = ASSETS / "vendor" / "open-p2p"
CHECKPOINT = WORKSPACE / "models" / "Open-P2P-150M" / "weights" / "150M" / "checkpoint-step=00500000.ckpt"
CHECKPOINT_SHA256 = "2a3b43121144ca2d9c2b8aa605e313184c98ac5ef6d2c3b530c2d353d886c5bc"
DATA = WORKSPACE / "data" / "20261128_static_target"
EPISODES = [
    DATA / "single_front_clean" / "episodes" / "single_front_1_episode_001",
    DATA / "five_front_clean" / "episodes" / "five_front_1_episode_001",
]

deps = [str(ASSETS / "runtime" / "python-deps-pinned"), str(ASSETS / "runtime" / "python-deps"), str(SOURCE)]
if sys.platform == "win32":
    sys.path[:0] = deps
else:
    sys.path.extend(deps)
torch.hub.set_dir(str(ASSETS / "runtime" / "torch-cache" / "hub"))

# The official training-data loader requires Rust; offline inference does not use it.
rust = types.ModuleType("elefant_rust")
rust.zmq_queue = types.ModuleType("elefant_rust.zmq_queue")
sys.modules["elefant_rust"] = rust
sys.modules["elefant_rust.zmq_queue"] = rust.zmq_queue

# No text is supplied; loading a language tokenizer is not needed for the zero-text path.
text_package = types.ModuleType("elefant.text_tokenizer")
text_package.__path__ = [str(SOURCE / "elefant" / "text_tokenizer")]
sys.modules[text_package.__name__] = text_package
text_factory = types.ModuleType("elefant.text_tokenizer.factory")


def unsupported_text(*args, **kwargs):
    raise RuntimeError("The offline test supports no-text inference only")


text_factory.get_text_tokenizer = unsupported_text
sys.modules[text_factory.__name__] = text_factory

from elefant.config import load_config
from elefant.data.action_mapping import UniversalAutoregressiveActionMapping
from elefant.policy_model.config import LightningPolicyConfig
from elefant.policy_model.inference import KVCacheInferenceState
from elefant.policy_model.stage3_finetune import Stage3LabelledBCLightning


def check_checkpoint():
    digest = hashlib.sha256()
    with CHECKPOINT.open("rb") as source:
        while chunk := source.read(8 * 1024 * 1024):
            digest.update(chunk)
    if digest.hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("Checkpoint SHA-256 does not match the official model")


def prepare_model():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this test")
    check_checkpoint()
    torch.manual_seed(0)
    config = load_config(str(SOURCE / "config" / "policy_model" / "150M.yaml"), LightningPolicyConfig)
    torch.compiler.set_stance("force_eager")
    model = Stage3LabelledBCLightning(config=config, inference_mode=True)
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    del checkpoint
    model = model.to(device="cuda", dtype=torch.bfloat16).eval()
    model.bc_transformer.block_mask_to_device(model.device)
    model.bc_transformer.action_decoder._setup_kv_cache_state()
    model.action_mapping._mouse_delta_x_edges = model.action_mapping._mouse_delta_x_edges.to(model.device)
    model.action_mapping._mouse_delta_y_edges = model.action_mapping._mouse_delta_y_edges.to(model.device)
    model._get_text_tokenizer_name = lambda: None
    mapping = UniversalAutoregressiveActionMapping(config=config.shared.action_mapping)
    return KVCacheInferenceState(config, mapping, model, max_virtual_steps=300)


def ms(start_ns, end_ns):
    return (end_ns - start_ns) / 1_000_000


def run_episode(state, episode, output, max_frames=100):
    with (episode / "frames.jsonl").open(encoding="utf-8") as source:
        frames = [json.loads(line) for line in source if line.strip()]
    capture = cv2.VideoCapture(str(episode / "gameplay.mp4"))
    if not capture.isOpened():
        raise OSError(f"Unable to open {episode / 'gameplay.mp4'}")
    state.reset()
    next_pts = 0
    records = []
    try:
        for frame in frames:
            decode_start = time.perf_counter_ns()
            ok, bgr = capture.read()
            decoded = time.perf_counter_ns()
            if not ok:
                raise OSError(f"Video decode failed at frame {frame['frame_index']}: {episode}")
            if frame["pts_us"] < next_pts:
                continue
            while next_pts <= frame["pts_us"]:
                next_pts += 50_000
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            resized = Image.fromarray(rgb).resize((192, 192), Image.Resampling.HAMMING)
            tensor = torch.from_numpy(np.array(resized)).permute(2, 0, 1).contiguous().to("cuda")
            torch.cuda.synchronize()
            prepared = time.perf_counter_ns()
            action = state.get_action(tensor)
            torch.cuda.synchronize()
            finished = time.perf_counter_ns()
            record = {
                "episode": episode.name,
                "frame_index": frame["frame_index"],
                "source_frame_index": frame["source_frame_index"],
                "video_pts_us": frame["pts_us"],
                "source_capture_t_us": frame["source_t_us"],
                "keys": action.keys,
                "mouse_buttons": action.mouse_buttons,
                "mouse_delta_x": action.mouse_delta_x,
                "mouse_delta_y": action.mouse_delta_y,
                "decode_ms": ms(decode_start, decoded),
                "preprocess_and_transfer_ms": ms(decoded, prepared),
                "prediction_and_decode_ms": ms(prepared, finished),
                "selected_frame_total_ms": ms(decode_start, finished),
            }
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
            records.append(record)
            if len(records) >= max_frames:
                break
    finally:
        capture.release()
    if len(records) < 10:
        raise RuntimeError(f"Not enough sample frames in {episode}: {len(records)}")
    return records


def main():
    state = prepare_model()
    with torch.inference_mode():
        warmup = torch.zeros((3, 192, 192), dtype=torch.uint8, device="cuda")
        for _ in range(8):
            state.get_action(warmup)
        torch.cuda.synchronize()
        run = EXPERIMENTS / "offline-tests" / time.strftime("%Y%m%d_%H%M%S")
        run.mkdir(parents=True, exist_ok=False)
        records = []
        with (run / "actions.jsonl").open("x", encoding="utf-8") as output:
            for episode in EPISODES:
                records.extend(run_episode(state, episode, output))

    latency = {}
    for metric in ("decode_ms", "preprocess_and_transfer_ms", "prediction_and_decode_ms", "selected_frame_total_ms"):
        values = np.array([record[metric] for record in records])
        latency[metric] = {"mean": float(values.mean()), "p50": float(np.percentile(values, 50)),
                           "p95": float(np.percentile(values, 95)), "max": float(values.max())}
    summary = {
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "mode": "pretrained, no text, CUDA bf16, eager; recorded frames only; no actions executed",
        "preprocessing": "RGB, Pillow Hamming resize to 192x192; approximation of official Rust Hamming resize",
        "sample_interval_us": 50000,
        "warmup_frames": 8,
        "episodes": [str(episode) for episode in EPISODES],
        "sample_count": len(records),
        "episode_sample_counts": {episode.name: sum(record["episode"] == episode.name for record in records)
                                  for episode in EPISODES},
        "predicted_frames_with_keys": sum(bool(record["keys"]) for record in records),
        "predicted_frames_with_mouse_buttons": sum(bool(record["mouse_buttons"]) for record in records),
        "predicted_frames_with_mouse_movement": sum(bool(record["mouse_delta_x"] or record["mouse_delta_y"])
                                                     for record in records),
        "mouse_button_convention": "Official P2P strings: 0 typically left, 1 right, 2 middle; predictions only",
        "random_seed": 0,
        "latency_ms": latency,
        "latency_scope": "Offline selected-frame decode, preprocessing, transfer and model prediction; excludes live capture and action execution",
    }
    with (run / "summary.json").open("x", encoding="utf-8") as output:
        json.dump(summary, output, indent=2, ensure_ascii=False)
    print(json.dumps({"output_directory": str(run), **summary}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
