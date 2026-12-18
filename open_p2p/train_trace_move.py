"""Train experimental mouse-delta heads on decision-aligned policy frames."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F

import calibrate_bc
import trace_bc_data
import train_bc
import train_trace_bc
from elefant.data.action_mapping import MOUSE_X_BIN_CENTERS, MOUSE_Y_BIN_CENTERS


MOVE_HEADS = ("mouse_delta_x_out_logits", "mouse_delta_y_out_logits")


def predicted_bin(logits, zero_bin, threshold):
    if threshold is None:
        return logits.argmax(-1)
    active = (1 - logits.softmax(-1)[..., zero_bin]) >= threshold
    nonzero_logits = logits.clone()
    nonzero_logits[..., zero_bin] = float("-inf")
    return torch.where(active, nonzero_logits.argmax(-1), zero_bin)


def build_features(model, selected, view):
    frames = train_trace_bc.load_frames(selected, view)
    result = {}
    total = sum(len(windows) for windows in selected.values())
    done = 0
    for key, windows in selected.items():
        encoded = []
        for window in windows:
            encoded.append(train_bc.encode_window(model, window, frames))
            done += 1
            if done % 50 == 0 or done == total:
                print(f"Encoded {done}/{total} movement windows", flush=True)
        result[key] = tuple(torch.stack(column).to("cuda") for column in zip(*encoded))
    return result


def axis_outputs(model, data, axis):
    features, _, x_bins, y_bins, dx, dy = data
    index = 1 if axis == "x" else 2
    head = getattr(model, MOVE_HEADS[index - 1])
    return head(features[:, :, index].float()), (x_bins if axis == "x" else y_bins), (dx if axis == "x" else dy)


def axis_evaluate(model, groups, axis, threshold=None):
    centers = torch.tensor(MOUSE_X_BIN_CENTERS if axis == "x" else MOUSE_Y_BIN_CENTERS)
    zero = int((centers == 0).nonzero().item())
    values = []
    with torch.no_grad():
        for data in groups:
            logits, bins, movement = axis_outputs(model, data, axis)
            logits, bins, movement = logits.cpu(), bins.cpu(), movement.cpu()
            probabilities = 1 - logits.softmax(-1)[..., zero]
            nonzero_logits = logits.clone()
            nonzero_logits[..., zero] = float("-inf")
            nonzero_bins = nonzero_logits.argmax(-1)
            values.append((logits, bins, movement, probabilities, nonzero_bins))
    def measure(value, threshold_value):
        logits, bins, movement, probabilities, nonzero_bins = value
        active = movement != 0
        selected = probabilities >= threshold_value
        predicted_bins = torch.where(selected, nonzero_bins, zero)
        metric = calibrate_bc.metrics(selected, active)
        count = int(active.sum().item())
        metric["nonzero_count"] = count
        metric["nonzero_exact_bin_accuracy"] = train_bc.ratio(int(((predicted_bins == bins) & active).sum().item()), count)
        predicted_sign = centers[predicted_bins].sign()
        metric["nonzero_direction_accuracy"] = train_bc.ratio(int(((predicted_sign == movement.sign()) & active).sum().item()), count)
        metric["cross_entropy"] = float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), bins.reshape(-1)).item())
        return metric

    combined = tuple(torch.cat([value[i].reshape(-1, value[i].shape[-1]) if i == 0 else value[i].reshape(-1)
                                for value in values]) for i in range(5))
    if threshold is None:
        choices = []
        for value in (i / 100 for i in range(1, 100)):
            whole = calibrate_bc.metrics(combined[3] >= value, combined[2] != 0)
            single = calibrate_bc.metrics(values[0][3] >= value, values[0][2] != 0)
            five = calibrate_bc.metrics(values[1][3] >= value, values[1][2] != 0)
            eligible = (whole["precision"] is not None and whole["precision"] >= 0.30 and
                        whole["recall"] is not None and whole["recall"] >= 0.20 and
                        single["recall"] is not None and single["recall"] >= 0.10 and
                        five["recall"] is not None and five["recall"] >= 0.10)
            choices.append((eligible, whole["f1"] or 0, value))
        eligible, _, chosen = max(choices)
    else:
        chosen = threshold
        eligible = None
    result = {"threshold": chosen, "combined": measure(combined, chosen),
              "single": measure(values[0], chosen), "five": measure(values[1], chosen)}
    result["eligible"] = (result["combined"]["precision"] is not None and result["combined"]["precision"] >= 0.30 and
                          result["combined"]["recall"] is not None and result["combined"]["recall"] >= 0.20 and
                          result["single"]["recall"] is not None and result["single"]["recall"] >= 0.10 and
                          result["five"]["recall"] is not None and result["five"]["recall"] >= 0.10)
    return result


def evaluate(model, groups, thresholds=None):
    return {axis: axis_evaluate(model, groups, axis, None if thresholds is None else thresholds[axis]) for axis in ("x", "y")}


def save_checkpoint(model, path, metadata):
    output = dict(metadata)
    output.update({"task": "trace_move_bins_pico_counts_not_calibrated_pixels", "base_checkpoint_sha256": train_bc.runtime.CHECKPOINT_SHA256,
                   "sequence_length": train_bc.bc_data.WINDOW_SIZE,
                   "move_heads": {name: {key: value.detach().cpu().clone() for key, value in getattr(model, name).state_dict().items()}
                                  for name in MOVE_HEADS}})
    temporary = path.with_suffix(".tmp")
    torch.save(output, temporary)
    temporary.replace(path)


def load_checkpoint(model, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["task"] != "trace_move_bins_pico_counts_not_calibrated_pixels" or checkpoint["base_checkpoint_sha256"] != train_bc.runtime.CHECKPOINT_SHA256 or checkpoint["sequence_length"] != train_bc.bc_data.WINDOW_SIZE or set(checkpoint["move_heads"]) != set(MOVE_HEADS):
        raise ValueError("Incompatible movement checkpoint")
    for name in MOVE_HEADS:
        getattr(model, name).load_state_dict(checkpoint["move_heads"][name], strict=True)
    return checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fire_run", type=Path)
    parser.add_argument("--steps", type=train_bc.positive_int, default=500)
    parser.add_argument("--evaluate-every", type=train_bc.positive_int, default=25)
    parser.add_argument("--batch-windows", type=train_bc.positive_int, default=32)
    args = parser.parse_args()
    if args.batch_windows % 2:
        parser.error("batch-windows must be even")
    fire_manifest = json.loads((args.fire_run / "manifest.json").read_text(encoding="utf-8"))
    settings = fire_manifest["args"]
    torch.manual_seed(settings["seed"])
    selected, sessions, audit = trace_bc_data.load_split(train_bc.runtime.DATA, settings["train_windows"], settings["validation_windows"], seed=settings["seed"])
    for (split, group), windows in selected.items():
        if windows != fire_manifest["windows"][f"{split}_{group}"]:
            raise ValueError(f"Windows differ from firing experiment: {split} {group}")
    if sessions != fire_manifest["source_sessions"]:
        raise ValueError("Session split differs from firing experiment")
    run = train_bc.runtime.EXPERIMENTS / "training-runs" / ("trace_move_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run.mkdir(parents=True)
    manifest = {"fire_run": str(args.fire_run), "args": vars(args) | {"fire_run": str(args.fire_run)},
                "view": settings["view"], "source_sessions": sessions, "audit": audit,
                "selection": "Validation only: select step, weight and independent axis thresholds by mean nonzero-detection F1; prefer precision >= 0.30, recall >= 0.20 and recall >= 0.10 per group for both axes.",
                "limitations": "Teacher-forced actions; Pico counts are assigned to P2P pixel bins without calibration and may not correspond to screen displacement. Decision frames have irregular timing. No input is sent."}
    (run / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Run directory: {run}", flush=True)
    started = time.monotonic()
    model = train_bc.prepare_model()
    model.requires_grad_(False)
    for name in MOVE_HEADS:
        getattr(model, name).requires_grad_(True)
    initial = {name: {key: value.detach().clone() for key, value in getattr(model, name).state_dict().items()} for name in MOVE_HEADS}
    cache = build_features(model, selected, settings["view"])
    train_groups = tuple(cache["train", group] for group in ("single", "five"))
    val_groups = tuple(cache["validation", group] for group in ("single", "five"))
    best = None
    with (run / "metrics.jsonl").open("x", encoding="utf-8") as metrics:
        for active_weight in (1.0, 4.0):
            for name in MOVE_HEADS:
                getattr(model, name).load_state_dict(initial[name], strict=True)
            optimizer = torch.optim.AdamW([p for name in MOVE_HEADS for p in getattr(model, name).parameters()], lr=1e-4, weight_decay=0.01)
            rng = random.Random(settings["seed"] + 2)
            for step in range(args.steps + 1):
                if step == 0 or step % args.evaluate_every == 0 or step == args.steps:
                    result = evaluate(model, val_groups)
                    score = sum(result[axis]["combined"]["f1"] or 0 for axis in ("x", "y")) / 2
                    eligible = all(result[axis]["eligible"] for axis in ("x", "y"))
                    if best is None or (eligible, score) > (best["eligible"], best["validation_mean_f1"]):
                        best = {"view": settings["view"], "active_weight": active_weight, "step": step,
                                "thresholds": {axis: result[axis]["threshold"] for axis in ("x", "y")},
                                "validation_mean_f1": score, "eligible": eligible}
                        save_checkpoint(model, run / "best_move_heads.pt", best)
                    metrics.write(json.dumps({"step": step, "active_weight": active_weight, "validation": result}) + "\n")
                    metrics.flush()
                    print(f"weight={active_weight:g} step={step} val_f1_x={result['x']['combined']['f1']:.3f} val_f1_y={result['y']['combined']['f1']:.3f} best={best['validation_mean_f1']:.3f}", flush=True)
                if step == args.steps:
                    break
                batches = []
                for group in train_groups:
                    indices = torch.tensor([rng.randrange(group[0].shape[0]) for _ in range(args.batch_windows // 2)], device="cuda")
                    batches.append(tuple(column.index_select(0, indices) for column in group))
                batch = train_bc.combine(batches)
                losses = []
                for axis in ("x", "y"):
                    logits, labels, movement = axis_outputs(model, batch, axis)
                    per_item = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction="none")
                    weights = torch.where(movement.reshape(-1) != 0, active_weight, 1.0)
                    losses.append((per_item * weights).sum() / weights.sum())
                loss = sum(losses) / 2
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite movement loss at {step}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
    checkpoint = load_checkpoint(model, run / "best_move_heads.pt")
    verified = evaluate(model, val_groups, checkpoint["thresholds"])
    score = sum(verified[axis]["combined"]["f1"] or 0 for axis in ("x", "y")) / 2
    if abs(score - checkpoint["validation_mean_f1"]) > 1e-8:
        raise ValueError("Reloaded movement heads did not reproduce validation F1")
    summary = {"best": best, "reload_validation": verified, "total_seconds": time.monotonic() - started,
               "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated()}
    (run / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(run), **summary}, indent=2), flush=True)


if __name__ == "__main__":
    main()
