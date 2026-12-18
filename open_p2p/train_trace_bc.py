"""Offline firing-event experiments on the teacher policy's original decision frames."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

import calibrate_bc
import trace_bc_data
import train_bc


def preprocess_frame(image, view):
    image = image.convert("RGB")
    if view == "center":
        width, height = image.size
        if width < 640 or height < 640:
            raise ValueError(f"Frame too small for 640px center crop: {image.size}")
        left, top = (width - 640) // 2, (height - 640) // 2
        image = image.crop((left, top, left + 640, top + 640))
    elif view != "full":
        raise ValueError(f"Unsupported visual view: {view}")
    return np.array(image.resize((192, 192), Image.Resampling.HAMMING))


def load_frames(selected, view):
    requested = {}
    for windows in selected.values():
        for window in windows:
            for cell in window["cells"]:
                requested[window["path"], cell["frame_index"]] = cell["frame"]
    frames = {}
    for (path, index), name in requested.items():
        with Image.open(Path(path) / name) as image:
            frames[path, index] = preprocess_frame(image, view)
    return frames


def build_features(model, selected, view):
    frames = load_frames(selected, view)
    result = {}
    done = 0
    total = sum(len(windows) for windows in selected.values())
    for key, windows in selected.items():
        samples = []
        for window in windows:
            features, buttons, *_ = train_bc.encode_window(model, window, frames)
            samples.append((features[:, 0], buttons))
            done += 1
            if done % 50 == 0 or done == total:
                print(f"Encoded {done}/{total} decision windows ({view})", flush=True)
        features, labels = zip(*samples)
        result[key] = (torch.stack(features).to("cuda"), torch.stack(labels).to("cuda"))
    return result


def get_logits(model, data):
    features, labels = data
    return model.mouse_button_out_logits(features.float()), labels


def combine(groups):
    return tuple(torch.cat(columns) for columns in zip(*groups))


def evaluate(model, groups, threshold=None):
    with torch.no_grad():
        outputs = []
        for group_data in groups:
            logits, labels = get_logits(model, group_data)
            outputs.append((logits.cpu(), labels.cpu()))
        logits = torch.cat([item[0].reshape(-1, item[0].shape[-1]) for item in outputs])
        labels = torch.cat([item[1].reshape(-1) for item in outputs])
        probabilities = logits.softmax(-1)[..., 1]
        group_probabilities = [(item_logits.softmax(-1)[..., 1], item_labels) for item_logits, item_labels in outputs]
        def threshold_metrics(value):
            return [calibrate_bc.metrics(item_probability >= value, item_labels)
                    for item_probability, item_labels in group_probabilities]

        if threshold is None:
            choices = []
            for value in (i / 100 for i in range(1, 100)):
                combined = calibrate_bc.metrics(probabilities >= value, labels)
                single, five = threshold_metrics(value)
                eligible = (combined["precision"] is not None and combined["precision"] >= 0.30 and
                            combined["recall"] is not None and combined["recall"] >= 0.20 and
                            single["recall"] is not None and single["recall"] >= 0.10 and
                            five["recall"] is not None and five["recall"] >= 0.10)
                choices.append((eligible, combined["f1"] or 0, value))
            _, _, chosen = max(choices)
        else:
            chosen = threshold
        result = {"cross_entropy": float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1)).item()),
                  "argmax": calibrate_bc.metrics(logits.argmax(-1) == 1, labels),
                  "threshold": chosen, "combined": calibrate_bc.metrics(probabilities >= chosen, labels)}
        result["single"], result["five"] = threshold_metrics(chosen)
        result["eligible"] = (result["combined"]["precision"] is not None and result["combined"]["precision"] >= 0.30 and
                              result["combined"]["recall"] is not None and result["combined"]["recall"] >= 0.20 and
                              result["single"]["recall"] is not None and result["single"]["recall"] >= 0.10 and
                              result["five"]["recall"] is not None and result["five"]["recall"] >= 0.10)
        return result


def save_checkpoint(model, path, metadata):
    output = dict(metadata)
    output["task"] = "trace_fire_event_not_held_button_state"
    output["base_checkpoint_sha256"] = train_bc.runtime.CHECKPOINT_SHA256
    output["sequence_length"] = train_bc.bc_data.WINDOW_SIZE
    output["button_head"] = {key: value.detach().cpu().clone() for key, value in model.mouse_button_out_logits.state_dict().items()}
    temporary = path.with_suffix(".tmp")
    torch.save(output, temporary)
    temporary.replace(path)


def load_checkpoint(model, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["task"] != "trace_fire_event_not_held_button_state" or checkpoint["base_checkpoint_sha256"] != train_bc.runtime.CHECKPOINT_SHA256 or checkpoint["sequence_length"] != train_bc.bc_data.WINDOW_SIZE:
        raise ValueError("Incompatible firing-event checkpoint")
    model.mouse_button_out_logits.load_state_dict(checkpoint["button_head"], strict=True)
    return checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--view", choices=("full", "center"), required=True)
    parser.add_argument("--train-windows", type=train_bc.positive_int, default=200)
    parser.add_argument("--validation-windows", type=train_bc.positive_int, default=26)
    parser.add_argument("--steps", type=train_bc.positive_int, default=500)
    parser.add_argument("--evaluate-every", type=train_bc.positive_int, default=25)
    parser.add_argument("--batch-windows", type=train_bc.positive_int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.batch_windows % 2:
        parser.error("batch-windows must be even")
    torch.manual_seed(args.seed)
    selected, sessions, audit = trace_bc_data.load_split(train_bc.runtime.DATA, args.train_windows,
                                                         args.validation_windows, seed=args.seed)
    run = train_bc.runtime.EXPERIMENTS / "training-runs" / ("trace_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run.mkdir(parents=True)
    manifest = {"args": vars(args), "source_sessions": sessions, "audit": audit,
                "windows": {f"{split}_{group}": windows for (split, group), windows in selected.items()},
                "labels": "Pico button-down command matched within 30ms after original YOLO decision, supervised against that decision's original captured image. Movement history comes from matched commands.",
                "limitations": "Labels are teacher policy fire events, not held-state labels or hit truth. Images are irregularly spaced decision frames, not 20 Hz. Previous action tokens are teacher-forced; keyboard and other buttons are unknown and imputed zero. Pico counts are not necessarily P2P pixels. The button head is shared across slots. No real inputs are sent.",
                "selection": "Select on validation F1, preferring candidates with combined precision >= 0.30, combined recall >= 0.20 and recall >= 0.10 in each group; thresholds are swept only on validation. Reserved test sessions are not used in training or selection. These exploratory minima are not proof of stability."}
    (run / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Run directory: {run}", flush=True)
    started = time.monotonic()
    model = train_bc.prepare_model()
    model.requires_grad_(False)
    model.mouse_button_out_logits.requires_grad_(True)
    initial = {key: value.detach().clone() for key, value in model.mouse_button_out_logits.state_dict().items()}
    cache = build_features(model, selected, args.view)
    train_groups = tuple(cache["train", group] for group in ("single", "five"))
    val_groups = tuple(cache["validation", group] for group in ("single", "five"))
    best = None
    with (run / "metrics.jsonl").open("x", encoding="utf-8") as metrics:
        for positive_weight in (1.0, 4.0):
            model.mouse_button_out_logits.load_state_dict(initial, strict=True)
            optimizer = torch.optim.AdamW(model.mouse_button_out_logits.parameters(), lr=1e-4, weight_decay=0.01)
            rng = random.Random(args.seed + 1)
            for step in range(args.steps + 1):
                if step == 0 or step % args.evaluate_every == 0 or step == args.steps:
                    val = evaluate(model, val_groups)
                    with torch.no_grad():
                        train_logits, train_labels = get_logits(model, combine(train_groups))
                        train_ce = float(F.cross_entropy(train_logits.reshape(-1, train_logits.shape[-1]), train_labels.reshape(-1)).item())
                    row = {"positive_weight": positive_weight, "step": step, "train_cross_entropy": train_ce,
                           "validation": val, "elapsed_seconds": time.monotonic() - started}
                    score = val["combined"]["f1"]
                    if score is None:
                        raise ValueError("Validation F1 undefined")
                    if best is None or (val["eligible"], score) > (best["eligible"], best["validation_f1"]):
                        best = {"view": args.view, "positive_weight": positive_weight, "step": step,
                                "threshold": val["threshold"], "validation_f1": score, "eligible": val["eligible"]}
                        save_checkpoint(model, run / "best_fire_event_head.pt", best)
                    metrics.write(json.dumps(row) + "\n")
                    metrics.flush()
                    print(f"weight={positive_weight:g} step={step} train_ce={train_ce:.3f} val_ce={val['cross_entropy']:.3f} val_f1={score:.3f} threshold={val['threshold']:.2f} best={best['validation_f1']:.3f}", flush=True)
                if step == args.steps:
                    break
                batches = []
                for features, labels in train_groups:
                    indices = torch.tensor([rng.randrange(features.shape[0]) for _ in range(args.batch_windows // 2)], device="cuda")
                    batches.append((features.index_select(0, indices), labels.index_select(0, indices)))
                logits, labels = get_logits(model, combine(batches))
                losses = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction="none")
                weights = torch.where(labels.reshape(-1) == 1, positive_weight, 1.0)
                loss = (losses * weights).sum() / weights.sum()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss at {step}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
    checkpoint = load_checkpoint(model, run / "best_fire_event_head.pt")
    verified = evaluate(model, val_groups, threshold=checkpoint["threshold"])
    if abs(verified["combined"]["f1"] - checkpoint["validation_f1"]) > 1e-8:
        raise ValueError("Reloaded firing head did not reproduce validation F1")
    summary = {"best": best, "reload_validation": verified, "total_seconds": time.monotonic() - started,
               "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(), "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved()}
    (run / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(run), **summary}, indent=2), flush=True)


if __name__ == "__main__":
    main()
