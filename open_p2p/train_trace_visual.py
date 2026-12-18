"""Fine-tune the visual tokenizer on recorded decision frames only."""

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

import calibrate_bc
import trace_bc_data
import train_bc
import train_trace_bc
import train_trace_move
import train_trace_robust
from elefant.data.action_mapping import MOUSE_X_BIN_CENTERS, MOUSE_Y_BIN_CENTERS, StructuredAction


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_batch(model, windows, frames):
    size = train_bc.bc_data.WINDOW_SIZE
    images = np.stack([np.stack([frames[window["path"], cell["frame_index"]] for cell in window["cells"]]) for window in windows])
    images = torch.from_numpy(images).permute(0, 1, 4, 2, 3).to("cuda")
    button = torch.tensor([[int(cell["left_down"]) for cell in w["cells"]] for w in windows], device="cuda")
    dx = torch.tensor([[cell["dx"] for cell in w["cells"]] for w in windows], device="cuda", dtype=torch.float32)
    dy = torch.tensor([[cell["dy"] for cell in w["cells"]] for w in windows], device="cuda", dtype=torch.float32)
    x_edges = model.action_mapping._mouse_delta_x_edges.to("cuda")
    y_edges = model.action_mapping._mouse_delta_y_edges.to("cuda")
    x, y = torch.bucketize(dx, x_edges), torch.bucketize(dy, y_edges)
    zero_x = int(torch.bucketize(torch.tensor(0.0), x_edges.cpu()).item())
    zero_y = int(torch.bucketize(torch.tensor(0.0), y_edges.cpu()).item())
    keys = torch.zeros((len(windows), size, model.n_keyboard_actions), dtype=torch.long, device="cuda")
    buttons = torch.zeros((len(windows), size, model.n_mouse_button_actions), dtype=torch.long, device="cuda")
    buttons[:, :, 0] = button
    truth = StructuredAction(keys=keys, mouse_buttons=buttons, mouse_delta_x=x.unsqueeze(-1), mouse_delta_y=y.unsqueeze(-1))
    zeros = StructuredAction(keys=keys, mouse_buttons=torch.zeros_like(buttons),
                             mouse_delta_x=torch.full_like(truth.mouse_delta_x, zero_x),
                             mouse_delta_y=torch.full_like(truth.mouse_delta_y, zero_y))
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        true_embeddings = model.action_in_to_tokens(truth)
        zero_embeddings = model.action_in_to_tokens(zeros)
    return images, true_embeddings, zero_embeddings, (button, x, y, dx, dy)


def forward(model, batch, zero_decoder_inputs=False):
    images, true_embeddings, zero_embeddings, labels = batch
    text = torch.zeros((images.shape[0], images.shape[1], 1, model._get_text_embedding_dim()), device="cuda", dtype=torch.bfloat16)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        _, context, *_ = model.bc_transformer(model._normalize_frames(images), zero_embeddings, text)
        features = model.bc_transformer.action_decoder(context, zero_embeddings if zero_decoder_inputs else true_embeddings)
    start = model.n_keyboard_actions
    move = start + model.n_mouse_button_actions
    logits = (model.mouse_button_out_logits(features[:, :, start].float()),
              model.mouse_delta_x_out_logits(features[:, :, move].float()),
              model.mouse_delta_y_out_logits(features[:, :, move + 1].float()))
    return logits, labels, context


def evaluate_cache(model, selected, frames, batch_size, group_names=("single", "five")):
    groups = []
    with torch.no_grad():
        for group in group_names:
            windows = selected["validation", group]
            chunks = []
            for start in range(0, len(windows), batch_size):
                batch = make_batch(model, windows[start:start + batch_size], frames)
                _, labels, context = forward(model, batch)
                chunks.append((context, context, batch[1], *labels))
            groups.append(tuple(torch.cat(columns) for columns in zip(*chunks)))
    return tuple(groups)


def training_loss(logits, labels, direction_weight=0.0):
    losses = []
    for output, target, active in zip(logits, labels[:3], (None, labels[3] != 0, labels[4] != 0)):
        per_item = F.cross_entropy(output.reshape(-1, output.shape[-1]), target.reshape(-1), reduction="none")
        weights = torch.ones_like(per_item) if active is None else torch.where(active.reshape(-1), 2.0, 1.0)
        losses.append((per_item * weights).sum() / weights.sum() / math.log(output.shape[-1]))
    base = sum(losses) / len(losses)
    if not direction_weight:
        return base
    direction_losses = []
    for output, actual, centers in ((logits[1], labels[3], MOUSE_X_BIN_CENTERS), (logits[2], labels[4], MOUSE_Y_BIN_CENTERS)):
        signs = torch.tensor(centers, device=output.device).sign()
        grouped = torch.stack([torch.logsumexp(output[..., signs == sign], dim=-1) for sign in (-1, 0, 1)], dim=-1)
        target = actual.sign().long() + 1
        per_item = F.cross_entropy(grouped.reshape(-1, 3), target.reshape(-1), reduction="none")
        weights = torch.where(actual.reshape(-1) != 0, 2.0, 1.0)
        direction_losses.append((per_item * weights).sum() / weights.sum() / math.log(3))
    return (base + direction_weight * sum(direction_losses) / 2) / (1 + direction_weight)


def load_target_labels(windows):
    paths = {window["path"] for window in windows}
    targets = {}
    for path in paths:
        with (Path(path) / "trace.jsonl").open(encoding="utf-8") as source:
            for line in source:
                decision = json.loads(line)
                if decision.get("selected_target") is None or decision.get("crosshair_error_px") is None:
                    continue
                error = decision["crosshair_error_px"]
                if not isinstance(error, list) or len(error) != 2 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in error):
                    raise ValueError(f"Invalid target error in {path}, step {decision['step']}")
                if all(abs(value) <= 320 for value in error):
                    targets[path, decision["step"]] = tuple(value / 320 for value in error)
    return targets


def auxiliary_target_loss(head, context, windows, target_labels):
    mask = torch.tensor([[(window["path"], cell["step"]) in target_labels for cell in window["cells"]] for window in windows], device="cuda", dtype=torch.bool)
    count = int(mask.sum().item())
    if not count:
        return None, 0
    target = torch.tensor([[target_labels.get((window["path"], cell["step"]), (0.0, 0.0)) for cell in window["cells"]] for window in windows], device="cuda", dtype=torch.float32)
    return F.smooth_l1_loss(head(context.float())[mask], target[mask]), count


def autonomous_movement(model, groups, fire_threshold, movement_thresholds):
    results = {axis: {"predicted": [], "actual": []} for axis in ("x", "y")}
    zero_x = int(torch.bucketize(torch.tensor(0.0), model.action_mapping._mouse_delta_x_edges.cpu()).item())
    zero_y = int(torch.bucketize(torch.tensor(0.0), model.action_mapping._mouse_delta_y_edges.cpu()).item())
    with torch.no_grad():
        for data in groups:
            context, button = data[1], data[3]
            n, size = button.shape
            actions = StructuredAction(keys=torch.zeros((n, size, model.n_keyboard_actions), dtype=torch.long, device="cuda"),
                                       mouse_buttons=torch.zeros((n, size, model.n_mouse_button_actions), dtype=torch.long, device="cuda"),
                                       mouse_delta_x=torch.full((n, size, 1), zero_x, dtype=torch.long, device="cuda"),
                                       mouse_delta_y=torch.full((n, size, 1), zero_y, dtype=torch.long, device="cuda"))
            def decode():
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    return model.bc_transformer.action_decoder(context, model.action_in_to_tokens(actions))
            features = decode()
            fire = model.mouse_button_out_logits(features[:, :, model.n_keyboard_actions].float()).softmax(-1)[..., 1]
            actions.mouse_buttons[:, :, 0] = (fire >= fire_threshold).long()
            features = decode()
            move_slot = model.n_keyboard_actions + model.n_mouse_button_actions
            x_logits = model.mouse_delta_x_out_logits(features[:, :, move_slot].float())
            actions.mouse_delta_x[:, :, 0] = train_trace_move.predicted_bin(x_logits, zero_x, movement_thresholds["x"])
            features = decode()
            y_logits = model.mouse_delta_y_out_logits(features[:, :, move_slot + 1].float())
            actions.mouse_delta_y[:, :, 0] = train_trace_move.predicted_bin(y_logits, zero_y, movement_thresholds["y"])
            for axis, predicted, actual in (("x", actions.mouse_delta_x[:, :, 0], data[6]), ("y", actions.mouse_delta_y[:, :, 0], data[7])):
                results[axis]["predicted"].append(predicted.cpu().reshape(-1))
                results[axis]["actual"].append(actual.cpu().reshape(-1))
    metrics = {}
    for axis, centers, zero in (("x", MOUSE_X_BIN_CENTERS, zero_x), ("y", MOUSE_Y_BIN_CENTERS, zero_y)):
        predicted, actual = (torch.cat(results[axis][key]) for key in ("predicted", "actual"))
        active = actual != 0
        count = int(active.sum())
        correct = int(((torch.tensor(centers)[predicted].sign() == actual.sign()) & active).sum())
        metrics[axis] = {**calibrate_bc.metrics(predicted != zero, active), "nonzero_count": count,
                         "nonzero_direction_correct": correct, "nonzero_direction_accuracy": train_bc.ratio(correct, count)}
    return metrics


def save_checkpoint(model, path, metadata):
    result = dict(metadata)
    result.update({"task": "trace_visual_zero_history", "base_checkpoint_sha256": train_bc.runtime.CHECKPOINT_SHA256,
                   "sequence_length": train_bc.bc_data.WINDOW_SIZE,
                   "visual": {key: value.detach().cpu().clone() for key, value in model.image_tokenizer.state_dict().items()},
                   "decoder": {key: value.detach().cpu().clone() for key, value in model.bc_transformer.action_decoder.state_dict().items()},
                   "heads": {name: {key: value.detach().cpu().clone() for key, value in getattr(model, name).state_dict().items()}
                             for name in train_bc.HEADS}})
    if hasattr(model, "target_aux_head"):
        result["target_aux_head"] = {key: value.detach().cpu().clone() for key, value in model.target_aux_head.state_dict().items()}
    temporary = path.with_suffix(".tmp")
    torch.save(result, temporary)
    temporary.replace(path)


def load_checkpoint(model, path):
    result = torch.load(path, map_location="cpu", weights_only=True)
    if result["task"] != "trace_visual_zero_history" or result["base_checkpoint_sha256"] != train_bc.runtime.CHECKPOINT_SHA256 or result["sequence_length"] != train_bc.bc_data.WINDOW_SIZE or set(result["heads"]) != set(train_bc.HEADS):
        raise ValueError("Incompatible visual checkpoint")
    model.image_tokenizer.float().load_state_dict(result["visual"], strict=True)
    model.bc_transformer.action_decoder.float().load_state_dict(result["decoder"], strict=True)
    for name in train_bc.HEADS:
        getattr(model, name).load_state_dict(result["heads"][name], strict=True)
    if hasattr(model, "target_aux_head"):
        if "target_aux_head" not in result:
            raise ValueError("Visual checkpoint is missing the target auxiliary head")
        model.target_aux_head.load_state_dict(result["target_aux_head"], strict=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("initial_run", type=Path)
    parser.add_argument("--steps", type=train_bc.positive_int, default=300)
    parser.add_argument("--batch-windows", type=train_bc.positive_int, default=4)
    parser.add_argument("--evaluate-every", type=train_bc.positive_int, default=25)
    parser.add_argument("--overfit-windows", type=train_bc.positive_int, help="Use and select on this many fixed training windows per group for a memorization diagnostic")
    parser.add_argument("--single-only", action="store_true", help="Train and select on the single-target scenario only")
    parser.add_argument("--all-train-windows", action="store_true", help="Use all eligible training windows without changing validation windows")
    parser.add_argument("--direction-loss-weight", type=float, default=0.0)
    parser.add_argument("--joint-selection", action="store_true", help="Select on firing and autoregressive movement direction rather than firing alone")
    parser.add_argument("--fresh-base", action="store_true", help="Start from official pretrained weights rather than the previous experiment")
    parser.add_argument("--holdout-source", action="append", default=[], help="Reserve a single-target training source for final evaluation; repeat for multiple sources")
    parser.add_argument("--target-aux-weight", type=float, default=0.0, help="Train with detector aim-point offsets as auxiliary labels, not inference inputs")
    parser.add_argument("--additional-single-dataset", type=Path, help="Clean dataset containing an additional single-target training source")
    parser.add_argument("--additional-single-source", help="Source to add to training; all other sources stay unused")
    parser.add_argument("--initial-visual-checkpoint", type=Path, help="Continue from a compatible visual checkpoint")
    args = parser.parse_args()
    if args.batch_windows % 2:
        parser.error("batch-windows must be even")
    if not math.isfinite(args.direction_loss_weight) or args.direction_loss_weight < 0:
        parser.error("direction-loss-weight must be finite and nonnegative")
    if not math.isfinite(args.target_aux_weight) or args.target_aux_weight < 0:
        parser.error("target-aux-weight must be finite and nonnegative")
    if args.holdout_source and (not args.fresh_base or not args.single_only or not args.all_train_windows or args.overfit_windows):
        parser.error("holdout-source requires fresh-base, single-only and all-train-windows, without overfit-windows")
    if bool(args.additional_single_dataset) != bool(args.additional_single_source):
        parser.error("additional-single-dataset and additional-single-source must be provided together")
    if args.additional_single_dataset and (not args.single_only or not args.all_train_windows or args.overfit_windows or args.holdout_source):
        parser.error("additional single source requires single-only and all-train-windows, without overfit or holdout-source")
    if args.initial_visual_checkpoint and args.fresh_base:
        parser.error("initial-visual-checkpoint cannot be combined with fresh-base")
    initial_manifest = json.loads((args.initial_run / "manifest.json").read_text(encoding="utf-8"))
    if initial_manifest.get("history_mode") != "vision_only":
        raise ValueError("Initial checkpoint must use zero prior action history")
    fire_run = Path(initial_manifest["fire_run"])
    fire_manifest = json.loads((fire_run / "manifest.json").read_text(encoding="utf-8"))
    settings = fire_manifest["args"]
    selected, sessions, audit = trace_bc_data.load_split(train_bc.runtime.DATA, settings["train_windows"], settings["validation_windows"], seed=settings["seed"])
    if sessions != initial_manifest["source_sessions"] or sessions != fire_manifest["source_sessions"]:
        raise ValueError("Source sessions do not match previous experiments")
    for (split, group), windows in selected.items():
        if windows != fire_manifest["windows"][f"{split}_{group}"]:
            raise ValueError("Window selection differs from previous experiments")
    if args.all_train_windows:
        counts = {group: audit[f"train_{group}_windows"] for group in ("single", "five")}
        expanded, expanded_sessions, _ = trace_bc_data.load_split(train_bc.runtime.DATA, counts, settings["validation_windows"], seed=settings["seed"])
        if expanded_sessions != sessions:
            raise ValueError("Expanded training sessions differ")
        for group in ("single", "five"):
            selected["train", group] = expanded["train", group]
    extra_session = None
    extra_audit = None
    if args.additional_single_dataset:
        additional, extra_session, extra_audit = trace_bc_data.load_source_windows(
            train_bc.runtime.DATA, args.additional_single_dataset, args.additional_single_source, "train")
        if extra_session in set().union(*(set(ids) for ids in sessions.values())):
            raise ValueError("Additional source session overlaps the existing split")
        selected["train", "single"].extend(additional)
    group_names = ("single",) if args.single_only else ("single", "five")
    heldout_windows = []
    if args.holdout_source:
        available_sources = {window["source"] for window in selected["train", "single"]}
        if len(set(args.holdout_source)) != len(args.holdout_source) or not set(args.holdout_source) <= available_sources:
            parser.error("holdout sources must be unique and present in the training split")
        heldout_windows = [window for window in selected["train", "single"] if window["source"] in args.holdout_source]
        selected["train", "single"] = [window for window in selected["train", "single"] if window["source"] not in args.holdout_source]
        if not selected["train", "single"] or not heldout_windows:
            parser.error("holdout must leave nonempty training and evaluation sets")
    if args.overfit_windows:
        rng = random.Random(settings["seed"] + 29)
        for group in group_names:
            if args.overfit_windows > len(selected["train", group]):
                parser.error(f"not enough {group} training windows for the overfit diagnostic")
            selected["train", group] = rng.sample(selected["train", group], args.overfit_windows)
    selection_windows = ({("validation", group): selected["train", group] for group in group_names}
                         if args.overfit_windows else selected)
    run = train_bc.runtime.EXPERIMENTS / "training-runs" / ("trace_visual_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run.mkdir(parents=True)
    prior = args.initial_run / "best_robust_decoder.pt"
    manifest = {"initial_run": str(args.initial_run), "initial_checkpoint_sha256": sha256(prior), "fire_run": str(fire_run),
                "args": vars(args) | {"initial_run": str(args.initial_run),
                                       "additional_single_dataset": str(args.additional_single_dataset) if args.additional_single_dataset else None,
                                       "initial_visual_checkpoint": str(args.initial_visual_checkpoint) if args.initial_visual_checkpoint else None},
                "source_sessions": sessions, "audit": audit,
                "additional_source_session": extra_session, "additional_source_audit": extra_audit,
                "initial_visual_checkpoint_sha256": sha256(args.initial_visual_checkpoint) if args.initial_visual_checkpoint else None,
                "initial_weights": "official_base" if args.fresh_base else "previous_decoder",
                "view": settings["view"], "history_mode": "vision_only",
                "selection": ("Memorization diagnostic only: select and calibrate on the fixed training subset; separate validation is diagnostic only." if args.overfit_windows else "Validation only: select by " + ("0.4 fire F1 + 0.3 x direction accuracy + 0.3 y direction accuracy" if args.joint_selection else "eligible fire F1") + "; calibrate movement thresholds on validation."),
                "overfit_training_windows": {group: selected["train", group] for group in ("single", "five")} if args.overfit_windows else None,
                "training_groups": group_names, "training_windows": {group: selected["train", group] for group in group_names},
                "reserved_windows": heldout_windows,
                "training": "Frozen temporal transformer; train image tokenizer, action decoder and mouse heads. Prior actions zero, current decoder inputs randomly true or zero. BatchNorm kept in evaluation mode.",
                "target_auxiliary": "When enabled, regress selected-target crosshair error normalized by 320 pixels. Only in-crop, present policy detections are supervised; detector labels are not input at inference.",
                "limitations": "Recorded policy frames with irregular intervals, no closed-loop feedback, uncalibrated Pico counts; not a game controller."}
    (run / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Run directory: {run}", flush=True)
    started = time.monotonic()
    torch.manual_seed(settings["seed"])
    model = train_bc.prepare_model()
    if not args.fresh_base:
        train_trace_robust.load_checkpoint(model, prior)
    if args.initial_visual_checkpoint:
        load_checkpoint(model, args.initial_visual_checkpoint)
    model.requires_grad_(False)
    model.image_tokenizer.float().requires_grad_(True)
    model.bc_transformer.action_decoder.float().requires_grad_(True)
    for name in train_bc.HEADS:
        getattr(model, name).requires_grad_(True)
    if args.target_aux_weight:
        if settings["view"] != "center":
            raise ValueError("Target offset labels require the 640-pixel center crop")
        model.target_aux_head = torch.nn.Sequential(torch.nn.Linear(model.bc_transformer.config.embed_dim, 256), torch.nn.SiLU(), torch.nn.Linear(256, 2)).to("cuda")
    model.eval()
    parameter_groups = [
        {"params": list(model.image_tokenizer.parameters()), "lr": 1e-5},
        {"params": list(model.bc_transformer.action_decoder.parameters()), "lr": 1e-5},
        {"params": [p for name in train_bc.HEADS for p in getattr(model, name).parameters()], "lr": 1e-4},
    ]
    if args.target_aux_weight:
        parameter_groups.append({"params": list(model.target_aux_head.parameters()), "lr": 1e-4})
    optimizer = torch.optim.AdamW(parameter_groups, weight_decay=0.01)
    parameters = [p for group in optimizer.param_groups for p in group["params"]]
    frame_windows = dict(selected)
    if heldout_windows:
        frame_windows["reserved", "single"] = heldout_windows
    frames = train_trace_bc.load_frames(frame_windows, settings["view"])
    target_labels = load_target_labels([window for group in group_names for window in selected["train", group]]) if args.target_aux_weight else None
    if args.target_aux_weight and not target_labels:
        raise ValueError("No valid in-crop target labels in training sources")
    rng = random.Random(settings["seed"] + 17)
    best = None
    interval_losses = []
    interval_target_labels = 0
    with (run / "metrics.jsonl").open("x", encoding="utf-8") as metrics:
        for step in range(args.steps + 1):
            if step == 0 or step % args.evaluate_every == 0 or step == args.steps:
                val_groups = evaluate_cache(model, selection_windows, frames, args.batch_windows, group_names)
                val = train_trace_robust.validation(model, val_groups, vision_only=True, group_names=group_names)
                policy_moves = None
                score = val["worst_history_f1"]
                if args.joint_selection:
                    calibrated = train_trace_robust.movement_thresholds(model, val_groups, vision_only=True)
                    thresholds = {axis: result["threshold"] for axis, result in calibrated.items()}
                    policy_moves = autonomous_movement(model, val_groups, val["threshold"], thresholds)
                    if any(policy_moves[axis]["nonzero_direction_accuracy"] is None for axis in ("x", "y")):
                        raise ValueError("Selection data does not contain nonzero movements on both axes")
                    score = 0.4 * score + 0.3 * sum(policy_moves[axis]["nonzero_direction_accuracy"] for axis in ("x", "y"))
                if best is None or (val["eligible"], score) > (best["eligible"], best["selection_score"]):
                    best = {"step": step, "threshold": val["threshold"], "eligible": val["eligible"], "worst_history_f1": val["worst_history_f1"], "selection_score": score}
                    save_checkpoint(model, run / "best_visual.pt", best)
                mean_loss = sum(interval_losses) / len(interval_losses) if interval_losses else None
                held_out = None
                if args.overfit_windows:
                    held_out = train_trace_robust.validation(model, evaluate_cache(model, selected, frames, args.batch_windows, group_names), val["threshold"], vision_only=True, group_names=group_names)
                metrics.write(json.dumps({"step": step, "training_loss_mean_since_previous_evaluation": mean_loss, "training_target_labels_since_previous_evaluation": interval_target_labels, "selection_evaluation": val, "autonomous_movement": policy_moves, "selection_score": score, "held_out_validation": held_out}) + "\n")
                metrics.flush()
                print(f"step={step} training_loss={mean_loss} fire_f1={val['worst_history_f1']:.3f} score={score:.3f} best={best['selection_score']:.3f}" + (f" held_out_f1={held_out['worst_history_f1']:.3f}" if held_out else ""), flush=True)
                interval_losses.clear()
                interval_target_labels = 0
            if step == args.steps:
                break
            windows = [rng.choice(selected["train", group_names[index % len(group_names)]]) for index in range(args.batch_windows)]
            batch = make_batch(model, windows, frames)
            logits, labels, context = forward(model, batch, bool(rng.randrange(2)))
            loss = training_loss(logits, labels, args.direction_loss_weight)
            if target_labels is not None:
                target_loss, target_count = auxiliary_target_loss(model.target_aux_head, context, windows, target_labels)
                interval_target_labels += target_count
                if target_loss is not None:
                    loss = (loss + args.target_aux_weight * target_loss) / (1 + args.target_aux_weight)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at {step}")
            interval_losses.append(loss.item())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
    checkpoint = load_checkpoint(model, run / "best_visual.pt")
    val_groups = evaluate_cache(model, selection_windows, frames, args.batch_windows, group_names)
    verified = train_trace_robust.validation(model, val_groups, checkpoint["threshold"], vision_only=True, group_names=group_names)
    if abs(verified["worst_history_f1"] - checkpoint["worst_history_f1"]) > 1e-8:
        raise ValueError("Reloaded visual checkpoint did not reproduce validation")
    movement = train_trace_robust.movement_thresholds(model, val_groups, vision_only=True)
    best["move_thresholds"] = {axis: item["threshold"] for axis, item in movement.items()}
    save_checkpoint(model, run / "best_visual.pt", best)
    held_out = None
    if args.overfit_windows:
        held_out = train_trace_robust.validation(model, evaluate_cache(model, selected, frames, args.batch_windows, group_names), checkpoint["threshold"], vision_only=True, group_names=group_names)
    reserved = None
    if heldout_windows:
        reserved_groups = evaluate_cache(model, {("validation", "single"): heldout_windows}, frames, args.batch_windows, ("single",))
        reserved = {"fire": train_trace_robust.validation(model, reserved_groups, checkpoint["threshold"], vision_only=True, group_names=("single",)),
                    "movement": autonomous_movement(model, reserved_groups, checkpoint["threshold"], best["move_thresholds"])}
    summary = {"best": best, "reload_selection_evaluation": verified, "held_out_validation": held_out, "movement_calibration": movement,
               "reserved_source_evaluation": reserved,
               "total_seconds": time.monotonic() - started, "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
               "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved()}
    (run / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(run), **summary}, indent=2), flush=True)


if __name__ == "__main__":
    main()
