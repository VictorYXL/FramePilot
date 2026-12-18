"""Evaluate predicted action history on recorded frames without sending input."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

import calibrate_bc
import trace_bc_data
import train_bc
import train_trace_bc
import train_trace_move
import train_trace_robust
import train_trace_visual
from elefant.data.action_mapping import StructuredAction
from elefant.data.action_mapping import MOUSE_X_BIN_CENTERS, MOUSE_Y_BIN_CENTERS


def rollout_batch(model, windows, frames, threshold, movement_thresholds=None, no_action_history=False):
    n = len(windows)
    images = np.stack([np.stack([frames[window["path"], cell["frame_index"]] for cell in window["cells"]]) for window in windows])
    images = torch.from_numpy(images).permute(0, 1, 4, 2, 3).to("cuda")
    size = train_bc.bc_data.WINDOW_SIZE
    zero_x = int(torch.bucketize(torch.tensor(0.0), model.action_mapping._mouse_delta_x_edges.cpu()).item())
    zero_y = int(torch.bucketize(torch.tensor(0.0), model.action_mapping._mouse_delta_y_edges.cpu()).item())
    actions = StructuredAction(
        keys=torch.zeros((n, size, model.n_keyboard_actions), dtype=torch.long, device="cuda"),
        mouse_buttons=torch.zeros((n, size, model.n_mouse_button_actions), dtype=torch.long, device="cuda"),
        mouse_delta_x=torch.full((n, size, 1), zero_x, dtype=torch.long, device="cuda"),
        mouse_delta_y=torch.full((n, size, 1), zero_y, dtype=torch.long, device="cuda"),
    )
    text = torch.zeros((n, size, 1, model._get_text_embedding_dim()), dtype=torch.bfloat16, device="cuda")
    key_count = model.n_keyboard_actions
    move_index = key_count + model.n_mouse_button_actions
    predicted_x = torch.empty_like(actions.mouse_delta_x)
    predicted_y = torch.empty_like(actions.mouse_delta_y)

    if no_action_history:
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                embeddings = model.action_in_to_tokens(actions)
                features, context, *_ = model.bc_transformer(model._normalize_frames(images), embeddings, text)
            probabilities = model.mouse_button_out_logits(features[:, :, key_count].float()).softmax(-1)[..., 1]
            actions.mouse_buttons[:, :, 0] = (probabilities >= threshold).long()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                features = model.bc_transformer.action_decoder(context, model.action_in_to_tokens(actions))
            x_logits = model.mouse_delta_x_out_logits(features[:, :, move_index].float())
            actions.mouse_delta_x[:, :, 0] = train_trace_move.predicted_bin(x_logits, zero_x, None if movement_thresholds is None else movement_thresholds["x"])
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                features = model.bc_transformer.action_decoder(context, model.action_in_to_tokens(actions))
            y_logits = model.mouse_delta_y_out_logits(features[:, :, move_index + 1].float())
            actions.mouse_delta_y[:, :, 0] = train_trace_move.predicted_bin(y_logits, zero_y, None if movement_thresholds is None else movement_thresholds["y"])
        true = torch.tensor([[int(cell["left_down"]) for cell in window["cells"]] for window in windows])
        return probabilities.cpu(), true, actions.mouse_delta_x.cpu(), actions.mouse_delta_y.cpu(), zero_x, zero_y

    def forward():
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            embeddings = model.action_in_to_tokens(actions)
            return model.bc_transformer(model._normalize_frames(images), embeddings, text)[0]

    with torch.no_grad():
        probabilities = []
        for step in range(size):
            features = forward()
            button_logits = model.mouse_button_out_logits(features[:, step, key_count].float())
            probability = button_logits.softmax(-1)[:, 1]
            probabilities.append(probability.cpu())
            actions.mouse_buttons[:, step, 0] = (probability >= threshold).long()
            features = forward()
            x_logits = model.mouse_delta_x_out_logits(features[:, step, move_index].float())
            actions.mouse_delta_x[:, step, 0] = train_trace_move.predicted_bin(x_logits, zero_x, None if movement_thresholds is None else movement_thresholds["x"])
            features = forward()
            y_logits = model.mouse_delta_y_out_logits(features[:, step, move_index + 1].float())
            actions.mouse_delta_y[:, step, 0] = train_trace_move.predicted_bin(y_logits, zero_y, None if movement_thresholds is None else movement_thresholds["y"])
            predicted_x[:, step] = actions.mouse_delta_x[:, step]
            predicted_y[:, step] = actions.mouse_delta_y[:, step]
    true = torch.tensor([[int(cell["left_down"]) for cell in window["cells"]] for window in windows])
    return torch.stack(probabilities, dim=1), true, predicted_x.cpu(), predicted_y.cpu(), zero_x, zero_y


def movement_metrics(predicted, actual, edges, centers, zero):
    predicted, actual = predicted.reshape(-1), actual.reshape(-1)
    bins = torch.bucketize(actual.float(), edges.cpu())
    active = actual != 0
    result = calibrate_bc.metrics(predicted != zero, active)
    result["nonzero_count"] = int(active.sum().item())
    result["nonzero_exact_correct"] = int(((predicted == bins) & active).sum().item())
    result["nonzero_direction_correct"] = int(((torch.tensor(centers)[predicted].sign() == actual.sign()) & active).sum().item())
    result["nonzero_exact_bin_accuracy"] = train_bc.ratio(result["nonzero_exact_correct"], result["nonzero_count"])
    result["nonzero_direction_accuracy"] = train_bc.ratio(result["nonzero_direction_correct"], result["nonzero_count"])
    return result


def evaluate(model, selected, frames, threshold, batch_size, movement_thresholds=None, no_action_history=False):
    result = {}
    signals = []
    combined_moves = {"x_pred": [], "x_actual": [], "y_pred": [], "y_actual": []}
    for group in ("single", "five"):
        windows = selected["test_reserved", group]
        probabilities, labels, xs, ys = [], [], [], []
        for start in range(0, len(windows), batch_size):
            batch = windows[start:start + batch_size]
            probability, truth, dx, dy, zero_x, zero_y = rollout_batch(model, batch, frames, threshold, movement_thresholds, no_action_history)
            probabilities.append(probability)
            labels.append(truth)
            xs.append(dx)
            ys.append(dy)
            for index, window in enumerate(batch):
                for step, cell in enumerate(window["cells"]):
                    x_bin, y_bin = int(dx[index, step, 0].item()), int(dy[index, step, 0].item())
                    signals.append({"group": group, "source": window["source"], "episode_id": window["episode_id"],
                                    "policy_step": cell["step"], "frame_received_qpc_ns": cell["frame_received_qpc_ns"],
                                    "fire_probability": float(probability[index, step].item()),
                                    "predicted_fire": bool(probability[index, step].item() >= threshold),
                                    "recorded_fire": bool(cell["left_down"]), "predicted_x_bin": x_bin,
                                    "predicted_y_bin": y_bin, "predicted_x_bin_center": MOUSE_X_BIN_CENTERS[x_bin],
                                    "predicted_y_bin_center": MOUSE_Y_BIN_CENTERS[y_bin],
                                    "recorded_pico_dx": cell["dx"], "recorded_pico_dy": cell["dy"]})
            print(f"Rollout {group} {min(start + batch_size, len(windows))}/{len(windows)} windows", flush=True)
        probability, truth = torch.cat(probabilities), torch.cat(labels)
        x_pred, y_pred = torch.cat(xs).squeeze(-1), torch.cat(ys).squeeze(-1)
        x_actual = torch.tensor([[cell["dx"] for cell in window["cells"]] for window in windows])
        y_actual = torch.tensor([[cell["dy"] for cell in window["cells"]] for window in windows])
        combined_moves["x_pred"].append(x_pred)
        combined_moves["x_actual"].append(x_actual)
        combined_moves["y_pred"].append(y_pred)
        combined_moves["y_actual"].append(y_actual)
        result[group] = {"threshold": threshold, **calibrate_bc.metrics(probability >= threshold, truth),
                         "x_movement": movement_metrics(x_pred, x_actual, model.action_mapping._mouse_delta_x_edges, MOUSE_X_BIN_CENTERS, zero_x),
                         "y_movement": movement_metrics(y_pred, y_actual, model.action_mapping._mouse_delta_y_edges, MOUSE_Y_BIN_CENTERS, zero_y)}
    combined = {name: result["single"][name] + result["five"][name] for name in ("tp", "fp", "fn", "tn")}
    tp, fp, fn, tn = (combined[name] for name in ("tp", "fp", "fn", "tn"))
    combined.update({"precision": train_bc.ratio(tp, tp + fp), "recall": train_bc.ratio(tp, tp + fn),
                     "f1": train_bc.ratio(2 * tp, 2 * tp + fp + fn), "accuracy": train_bc.ratio(tp + tn, tp + tn + fp + fn)})
    combined["x_movement"] = movement_metrics(torch.cat(combined_moves["x_pred"]), torch.cat(combined_moves["x_actual"]),
                                              model.action_mapping._mouse_delta_x_edges, MOUSE_X_BIN_CENTERS, zero_x)
    combined["y_movement"] = movement_metrics(torch.cat(combined_moves["y_pred"]), torch.cat(combined_moves["y_actual"]),
                                              model.action_mapping._mouse_delta_y_edges, MOUSE_Y_BIN_CENTERS, zero_y)
    result["combined"] = combined
    return result, signals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("comparison", type=Path)
    parser.add_argument("--test-windows", type=train_bc.positive_int, default=47)
    parser.add_argument("--batch-windows", type=train_bc.positive_int, default=8)
    runs = parser.add_mutually_exclusive_group()
    runs.add_argument("--move-run", type=Path)
    runs.add_argument("--robust-run", type=Path)
    runs.add_argument("--visual-run", type=Path)
    parser.add_argument("--split", choices=("test_reserved", "validation", "overfit_train"), default="test_reserved")
    args = parser.parse_args()
    if args.split == "overfit_train" and args.visual_run is None:
        parser.error("overfit_train requires a visual memorization run")
    teacher = json.loads((args.comparison / "teacher_forced_evaluation.json").read_text(encoding="utf-8"))
    run = Path(teacher["chosen_run"])
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    settings = manifest["args"]
    selected, sessions, _ = trace_bc_data.load_split(train_bc.runtime.DATA, settings["train_windows"],
                                                      settings["validation_windows"], args.test_windows if args.split == "test_reserved" else None, settings["seed"])
    if sessions != manifest["source_sessions"]:
        raise ValueError("Source sessions do not match training")
    if args.split == "test_reserved" and args.test_windows == len(teacher["test_windows"]["single"]):
        for group in ("single", "five"):
            if selected["test_reserved", group] != teacher["test_windows"][group]:
                raise ValueError("Rollout windows differ from teacher-forced test")
    visual_manifest = None
    if args.visual_run is not None:
        visual_manifest = json.loads((args.visual_run / "manifest.json").read_text(encoding="utf-8"))
        if Path(visual_manifest["fire_run"]) != run or visual_manifest["view"] != settings["view"] or visual_manifest["source_sessions"] != sessions:
            raise ValueError("Visual and firing models use incompatible experiments")
    if args.split == "overfit_train":
        windows = visual_manifest.get("overfit_training_windows")
        if windows is None:
            raise ValueError("Visual run has no memorization subset")
        for group in ("single", "five"):
            if any(window not in selected["train", group] for window in windows[group]):
                raise ValueError("Memorization windows differ from training selection")
        selected_eval = {("test_reserved", group): windows[group] for group in ("single", "five")}
    else:
        selected_eval = {("test_reserved", group): selected[args.split, group] for group in ("single", "five")}
    frames = train_trace_bc.load_frames(selected_eval, settings["view"])
    started = time.monotonic()
    model = train_bc.prepare_model()
    robust_manifest = None
    if args.robust_run is not None:
        robust_manifest = json.loads((args.robust_run / "manifest.json").read_text(encoding="utf-8"))
        if Path(robust_manifest["fire_run"]) != run or robust_manifest["view"] != settings["view"]:
            raise ValueError("Robust decoder and firing models use incompatible experiments")
    no_action_history = visual_manifest is not None or (robust_manifest is not None and robust_manifest.get("history_mode") == "vision_only")
    baseline, baseline_signals = evaluate(model, selected_eval, frames, teacher["baseline_validation"]["threshold"], args.batch_windows,
                                          no_action_history=no_action_history)
    checkpoint = train_trace_bc.load_checkpoint(model, run / "best_fire_event_head.pt")
    movement_thresholds = None
    fire_threshold = checkpoint["threshold"]
    if args.move_run is not None:
        move_manifest = json.loads((args.move_run / "manifest.json").read_text(encoding="utf-8"))
        if Path(move_manifest["fire_run"]) != run or move_manifest["view"] != settings["view"]:
            raise ValueError("Movement and firing models use incompatible experiments")
        move_checkpoint = train_trace_move.load_checkpoint(model, args.move_run / "best_move_heads.pt")
        movement_thresholds = move_checkpoint["thresholds"]
    initial = None
    initial_signals = []
    if no_action_history and robust_manifest is not None and robust_manifest.get("initial_robust"):
        initial_checkpoint = train_trace_robust.load_checkpoint(model, Path(robust_manifest["initial_robust"]) / "best_robust_decoder.pt")
        initial, initial_signals = evaluate(model, selected_eval, frames, initial_checkpoint["threshold"], args.batch_windows,
                                            initial_checkpoint["move_thresholds"], no_action_history=True)
    if visual_manifest is not None:
        initial_path = Path(visual_manifest["initial_run"]) / "best_robust_decoder.pt"
        if train_trace_visual.sha256(initial_path) != visual_manifest["initial_checkpoint_sha256"]:
            raise ValueError("Visual initialization checkpoint has changed")
        if visual_manifest.get("initial_weights") == "official_base":
            model = train_bc.prepare_model()
            initial_checkpoint = {"threshold": teacher["baseline_validation"]["threshold"], "move_thresholds": None}
        else:
            initial_checkpoint = train_trace_robust.load_checkpoint(model, initial_path)
        initial, initial_signals = evaluate(model, selected_eval, frames, initial_checkpoint["threshold"], args.batch_windows,
                                            initial_checkpoint["move_thresholds"], no_action_history=True)
        visual_checkpoint = train_trace_visual.load_checkpoint(model, args.visual_run / "best_visual.pt")
        movement_thresholds = visual_checkpoint["move_thresholds"]
        fire_threshold = visual_checkpoint["threshold"]
    if args.robust_run is not None:
        robust_checkpoint = train_trace_robust.load_checkpoint(model, args.robust_run / "best_robust_decoder.pt")
        movement_thresholds = robust_checkpoint["move_thresholds"]
        fire_threshold = robust_checkpoint["threshold"]
    trained, trained_signals = evaluate(model, selected_eval, frames, fire_threshold, args.batch_windows, movement_thresholds, no_action_history)
    result = {"checkpoint_run": str(run), "test_windows_per_group": args.test_windows,
              "movement_run": str(args.move_run) if args.move_run is not None else None,
              "robust_run": str(args.robust_run) if args.robust_run is not None else None,
              "visual_run": str(args.visual_run) if args.visual_run is not None else None, "split": args.split,
              "windows_per_group": {group: len(selected_eval["test_reserved", group]) for group in ("single", "five")},
              "baseline": baseline, "initial": initial, "trained": trained, "no_action_history": no_action_history,
              "limitations": "Recorded expert frames remain fixed, so this is not environment feedback. Previous actions are either self-predicted or deliberately set to zero as recorded in no_action_history; keyboard and second button are forced absent. Fire labels are decision events, not held states; action intervals are irregular.",
              "elapsed_seconds": time.monotonic() - started,
              "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated()}
    suffix = "_" + args.visual_run.name if args.visual_run is not None else "_" + args.robust_run.name if args.robust_run is not None else "_with_move" if args.move_run is not None else ""
    prefix = f"rollout_{args.test_windows}_windows" if args.split == "test_reserved" else f"rollout_{args.split}"
    path = args.comparison / f"{prefix}{suffix}.json"
    signals_path = args.comparison / f"{prefix}{suffix}_signals.jsonl"
    with signals_path.open("x", encoding="utf-8") as output:
        for variant, signals in (("baseline", baseline_signals), ("initial", initial_signals), ("trained", trained_signals)):
            for signal in signals:
                output.write(json.dumps({"variant": variant, **signal}) + "\n")
    result["signals_path"] = str(signals_path)
    with path.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
    print(json.dumps({"output": str(path), **result}, indent=2), flush=True)


if __name__ == "__main__":
    main()
