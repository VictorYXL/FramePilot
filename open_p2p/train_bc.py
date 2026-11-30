"""Small mouse-only P2P behavior-cloning experiment using cleaned episodes."""

import argparse
from collections import defaultdict
from datetime import datetime
import json
import math
from pathlib import Path
import random
import time

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

import bc_data
import offline_test as runtime
from elefant.data.action_mapping import StructuredAction


HEADS = ("mouse_button_out_logits", "mouse_delta_x_out_logits", "mouse_delta_y_out_logits")


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-windows", type=positive_int, default=48, help="windows per training group")
    parser.add_argument("--validation-windows", type=positive_int, default=32, help="windows per validation group")
    parser.add_argument("--steps", type=positive_int, default=300)
    parser.add_argument("--batch-windows", type=positive_int, default=16)
    parser.add_argument("--evaluate-every", type=positive_int, default=25)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--positive-button-weight", type=float, default=1.0)
    parser.add_argument("--nonzero-move-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.batch_windows % 2 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("batch-windows must be even and learning-rate must be finite and positive")
    if any(not math.isfinite(weight) or weight <= 0 for weight in (args.positive_button_weight, args.nonzero_move_weight)):
        parser.error("loss weights must be finite and positive")
    return args


def prepare_model():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for local training")
    runtime.check_checkpoint()
    config = runtime.load_config(str(runtime.SOURCE / "config" / "policy_model" / "150M.yaml"), runtime.LightningPolicyConfig)
    config.shared.n_seq_timesteps = bc_data.WINDOW_SIZE
    config.policy_model.attention_history_len = [bc_data.WINDOW_SIZE] * config.policy_model.n_transformer_layers
    torch.compiler.set_stance("force_eager")
    model = runtime.Stage3LabelledBCLightning(config=config, inference_mode=False)
    checkpoint = torch.load(runtime.CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    del checkpoint
    model = model.to(device="cuda", dtype=torch.bfloat16).eval()
    model.bc_transformer.block_mask_to_device(model.device)
    model.requires_grad_(False)
    for name in HEADS:
        getattr(model, name).float().requires_grad_(True)
    return model


def decode_selected_frames(windows):
    required = defaultdict(set)
    for window in windows:
        required[window["path"]].update(cell["frame_index"] for cell in window["cells"])
    cache = {}
    for episode_number, (path, indices) in enumerate(sorted(required.items()), 1):
        video = Path(path) / "gameplay.mp4"
        capture = cv2.VideoCapture(str(video))
        if not capture.isOpened():
            raise OSError(f"Cannot open {video}")
        found = 0
        try:
            for index in range(max(indices) + 1):
                ok, frame = capture.read()
                if not ok:
                    raise OSError(f"Decode failed in {video} at frame {index}")
                if index in indices:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    resized = Image.fromarray(rgb).resize((192, 192), Image.Resampling.HAMMING)
                    cache[path, index] = np.array(resized)
                    found += 1
        finally:
            capture.release()
        if found != len(indices):
            raise ValueError(f"Frame count mismatch in {video}: {found}/{len(indices)}")
        if episode_number % 10 == 0 or episode_number == len(required):
            print(f"Decoded {episode_number}/{len(required)} selected episodes", flush=True)
    return cache


def encode_window(model, window, frames):
    cells = window["cells"]
    images = np.stack([frames[window["path"], cell["frame_index"]] for cell in cells])
    frame_tensor = torch.from_numpy(images).permute(0, 3, 1, 2).unsqueeze(0).to("cuda")
    button = torch.tensor([int(cell["left_down"]) for cell in cells], dtype=torch.long)
    dx = torch.tensor([cell["dx"] for cell in cells], dtype=torch.float32)
    dy = torch.tensor([cell["dy"] for cell in cells], dtype=torch.float32)
    x_bins = torch.bucketize(dx, model.action_mapping._mouse_delta_x_edges.cpu())
    y_bins = torch.bucketize(dy, model.action_mapping._mouse_delta_y_edges.cpu())
    mouse_buttons = torch.stack((button, torch.zeros_like(button)), dim=1).unsqueeze(0).to("cuda")
    actions = StructuredAction(
        keys=torch.zeros((1, bc_data.WINDOW_SIZE, model.n_keyboard_actions), dtype=torch.long, device="cuda"),
        mouse_buttons=mouse_buttons,
        mouse_delta_x=x_bins.view(1, -1, 1).to("cuda"),
        mouse_delta_y=y_bins.view(1, -1, 1).to("cuda"),
    )
    text = torch.zeros((1, bc_data.WINDOW_SIZE, 1, model._get_text_embedding_dim()), device="cuda", dtype=torch.bfloat16)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        action_embeddings = model.action_in_to_tokens(actions)
        features, _, _, _ = model.bc_transformer(model._normalize_frames(frame_tensor), action_embeddings, text)
    # First button token, then the x and y tokens, matching P2P's autoregressive order.
    features = features[0, :, [model.n_keyboard_actions,
                              model.n_keyboard_actions + model.n_mouse_button_actions,
                              model.n_keyboard_actions + model.n_mouse_button_actions + 1], :].detach().cpu()
    return features, button, x_bins, y_bins, dx, dy


def make_cache(model, selected):
    windows = [window for group in selected.values() for window in group]
    frames = decode_selected_frames(windows)
    result = {}
    total = sum(len(group) for group in selected.values())
    done = 0
    for key, group in selected.items():
        encoded = []
        for window in group:
            encoded.append(encode_window(model, window, frames))
            done += 1
            if done % 20 == 0 or done == total:
                print(f"Encoded {done}/{total} windows", flush=True)
        columns = list(zip(*encoded))
        result[key] = tuple(torch.stack(column).to("cuda") for column in columns)
    return result


def predictions(model, data):
    features, button, x_bins, y_bins, dx, dy = data
    features = features.float()
    button_logits = model.mouse_button_out_logits(features[:, :, 0])
    x_logits = model.mouse_delta_x_out_logits(features[:, :, 1])
    y_logits = model.mouse_delta_y_out_logits(features[:, :, 2])
    return (button_logits, x_logits, y_logits), (button, x_bins, y_bins, dx, dy)


def loss_for(logits, labels, positive_button_weight=1.0, nonzero_move_weight=1.0):
    button_logits, x_logits, y_logits = logits
    button, x_bins, y_bins, dx, dy = labels
    heads = ((button_logits, button, button == 1, positive_button_weight),
             (x_logits, x_bins, dx != 0, nonzero_move_weight),
             (y_logits, y_bins, dy != 0, nonzero_move_weight))
    losses = []
    for output, target, active, multiplier in heads:
        per_item = F.cross_entropy(output.reshape(-1, output.shape[-1]), target.reshape(-1), reduction="none")
        weights = torch.where(active.reshape(-1), multiplier, 1.0)
        losses.append((per_item * weights).sum() / weights.sum())
    return sum(loss / math.log(output.shape[-1]) for loss, (output, _, _, _) in zip(losses, heads)) / len(losses), losses


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def evaluate(model, data, args):
    with torch.no_grad():
        logits, labels = predictions(model, data)
        loss, head_losses = loss_for(logits, labels)
        weighted_loss, _ = loss_for(logits, labels, args.positive_button_weight, args.nonzero_move_weight)
        button, x_bins, y_bins, dx, dy = labels
        predicted_button = logits[0].argmax(dim=-1) == 1
        actual_button = button == 1
        tp = int((predicted_button & actual_button).sum().item())
        fp = int((predicted_button & ~actual_button).sum().item())
        fn = int((~predicted_button & actual_button).sum().item())
        tn = int((~predicted_button & ~actual_button).sum().item())
        x_correct = logits[1].argmax(dim=-1) == x_bins
        y_correct = logits[2].argmax(dim=-1) == y_bins
        x_active, y_active = dx != 0, dy != 0
        return {
            "normalized_loss": float(loss.item()),
            "weighted_normalized_loss": float(weighted_loss.item()),
            "button_loss": float(head_losses[0].item()),
            "x_loss": float(head_losses[1].item()),
            "y_loss": float(head_losses[2].item()),
            "button_accuracy": ratio(tp + tn, tp + tn + fp + fn),
            "button_precision": ratio(tp, tp + fp),
            "button_recall": ratio(tp, tp + fn),
            "button_f1": ratio(2 * tp, 2 * tp + fp + fn),
            "button_tp": tp, "button_fp": fp, "button_fn": fn, "button_tn": tn,
            "x_bin_accuracy": float(x_correct.float().mean().item()),
            "y_bin_accuracy": float(y_correct.float().mean().item()),
            "x_nonzero_bin_accuracy": ratio(int((x_correct & x_active).sum().item()), int(x_active.sum().item())),
            "y_nonzero_bin_accuracy": ratio(int((y_correct & y_active).sum().item()), int(y_active.sum().item())),
            "x_nonzero_count": int(x_active.sum().item()),
            "y_nonzero_count": int(y_active.sum().item()),
            "frames": int(button.numel()),
        }


def combine(groups):
    return tuple(torch.cat(columns, dim=0) for columns in zip(*groups))


def snapshot(model, run, step, metric):
    state = {name: {key: value.detach().cpu().clone() for key, value in getattr(model, name).state_dict().items()}
             for name in HEADS}
    output = {"base_checkpoint_sha256": runtime.CHECKPOINT_SHA256, "step": step, "validation_loss": metric,
              "sequence_length": bc_data.WINDOW_SIZE, "heads": state}
    temporary = run / "best_mouse_heads.pt.tmp"
    torch.save(output, temporary)
    temporary.replace(run / "best_mouse_heads.pt")


def load_mouse_heads(model, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["base_checkpoint_sha256"] != runtime.CHECKPOINT_SHA256:
        raise ValueError("Mouse heads do not match the base checkpoint")
    if checkpoint["sequence_length"] != bc_data.WINDOW_SIZE or set(checkpoint["heads"]) != set(HEADS):
        raise ValueError("Mouse heads are incompatible with this experiment")
    for name in HEADS:
        getattr(model, name).load_state_dict(checkpoint["heads"][name], strict=True)
    return checkpoint


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    started = time.monotonic()
    selected, sessions = bc_data.load_split(runtime.DATA, args.train_windows, args.validation_windows, args.seed)
    run = runtime.EXPERIMENTS / "training-runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run.mkdir(parents=True, exist_ok=False)
    manifest = {
        "base_checkpoint_sha256": runtime.CHECKPOINT_SHA256,
        "args": vars(args), "source_sessions": sessions,
        "windows": {f"{split}_{group}": group_windows for (split, group), group_windows in selected.items()},
        "action_alignment": "Latest captured frame at or before each 50ms grid; sum Pico movement sent in the following half-open 50ms interval; left button state at interval end.",
        "uncertainty": "Unknown episode-start left state, stale frames and intervals with multiple left transitions are excluded. Keyboard and other mouse buttons are unobserved and imputed zero. When left is up, the supervised first button slot is treated as no button; this additionally assumes no other mouse button is down. Keyboard and second button slots are excluded from loss. The button head is shared between slots, so training it can also affect the unobserved second button. Pico send time is not in-game execution time; Pico counts need not equal P2P pixels.",
        "evaluation": "Teacher-forced preceding action tokens; held-out sessions, not closed-loop gameplay accuracy. Test-reserved sessions are not used. Best checkpoint minimizes validation weighted_normalized_loss, with weights supplied in args; normalized_loss is unweighted.",
        "preprocessing": "RGB Pillow Hamming 192x192, approximate official Rust Hamming resize; frozen pretrained backbone and decoder.",
    }
    with (run / "manifest.json").open("x", encoding="utf-8") as output:
        json.dump(manifest, output, ensure_ascii=False, indent=2)
    print(f"Run directory: {run}", flush=True)
    model = prepare_model()
    cache = make_cache(model, selected)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.learning_rate, weight_decay=0.01)
    rng = random.Random(args.seed + 1)
    train_groups = (cache["train", "single"], cache["train", "five"])
    val_groups = (cache["validation", "single"], cache["validation", "five"])
    train_all = combine(train_groups)
    val_all = combine(val_groups)
    best_loss = float("inf")
    best_step = -1
    start_training = time.monotonic()
    with (run / "metrics.jsonl").open("x", encoding="utf-8") as metrics:
        for step in range(args.steps + 1):
            if step == 0 or step % args.evaluate_every == 0 or step == args.steps:
                row = {
                    "step": step, "elapsed_seconds": time.monotonic() - start_training,
                    "train": evaluate(model, train_all, args), "validation": evaluate(model, val_all, args),
                    "validation_single": evaluate(model, val_groups[0], args), "validation_five": evaluate(model, val_groups[1], args),
                    "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                }
                if not math.isfinite(row["train"]["normalized_loss"]) or not math.isfinite(row["validation"]["normalized_loss"]):
                    raise FloatingPointError("Non-finite training or validation loss")
                if row["validation"]["weighted_normalized_loss"] < best_loss:
                    best_loss = row["validation"]["weighted_normalized_loss"]
                    best_step = step
                    snapshot(model, run, step, best_loss)
                row["best_step"] = best_step
                metrics.write(json.dumps(row, ensure_ascii=False) + "\n")
                metrics.flush()
                print(f"step={step} train_weighted_loss={row['train']['weighted_normalized_loss']:.4f} val_weighted_loss={row['validation']['weighted_normalized_loss']:.4f} val_click_f1={row['validation']['button_f1']} best={best_step}", flush=True)
            if step == args.steps:
                break
            batches = []
            for group in train_groups:
                indices = torch.tensor([rng.randrange(group[0].shape[0]) for _ in range(args.batch_windows // 2)], device="cuda")
                batches.append(tuple(column.index_select(0, indices) for column in group))
            batch = combine(batches)
            optimizer.zero_grad(set_to_none=True)
            logits, labels = predictions(model, batch)
            loss, _ = loss_for(logits, labels, args.positive_button_weight, args.nonzero_move_weight)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at step {step}")
            loss.backward()
            optimizer.step()
    summary = {"best_step": best_step, "best_validation_loss": best_loss, "steps_completed": args.steps,
               "total_seconds": time.monotonic() - started, "training_seconds": time.monotonic() - start_training,
               "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
               "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(), "output_directory": str(run)}
    with (run / "summary.json").open("x", encoding="utf-8") as output:
        json.dump(summary, output, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
