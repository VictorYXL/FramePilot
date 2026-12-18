"""Fine-tune the action decoder with true and missing-history contexts offline."""

import argparse
from datetime import datetime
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
from elefant.data.action_mapping import StructuredAction


def predicted_history_context(model, windows, frames, predictor, return_probabilities=False):
    n = len(windows)
    size = train_bc.bc_data.WINDOW_SIZE
    images = np.stack([np.stack([frames[window["path"], cell["frame_index"]] for cell in window["cells"]]) for window in windows])
    images = torch.from_numpy(images).permute(0, 1, 4, 2, 3).to("cuda")
    zero_x = int(torch.bucketize(torch.tensor(0.0), model.action_mapping._mouse_delta_x_edges.cpu()).item())
    zero_y = int(torch.bucketize(torch.tensor(0.0), model.action_mapping._mouse_delta_y_edges.cpu()).item())
    actions = StructuredAction(
        keys=torch.zeros((n, size, model.n_keyboard_actions), dtype=torch.long, device="cuda"),
        mouse_buttons=torch.zeros((n, size, model.n_mouse_button_actions), dtype=torch.long, device="cuda"),
        mouse_delta_x=torch.full((n, size, 1), zero_x, dtype=torch.long, device="cuda"),
        mouse_delta_y=torch.full((n, size, 1), zero_y, dtype=torch.long, device="cuda"))
    text = torch.zeros((n, size, 1, model._get_text_embedding_dim()), dtype=torch.bfloat16, device="cuda")
    button_slot = model.n_keyboard_actions
    move_slot = button_slot + model.n_mouse_button_actions
    contexts = []
    fire_probabilities = []
    with torch.no_grad():
        for step in range(size):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                embeddings = model.action_in_to_tokens(actions)
                features, context, _, _ = model.bc_transformer(model._normalize_frames(images), embeddings, text)
            contexts.append(context[:, step].cpu())
            probabilities = model.mouse_button_out_logits(features[:, step, button_slot].float()).softmax(-1)[:, 1]
            fire_probabilities.append(probabilities.cpu())
            actions.mouse_buttons[:, step, 0] = (probabilities >= predictor["threshold"]).long()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                embeddings = model.action_in_to_tokens(actions)
                current = model.bc_transformer.action_decoder(context[:, step:step + 1], embeddings[:, step:step + 1])
            x_logits = model.mouse_delta_x_out_logits(current[:, 0, move_slot].float())
            actions.mouse_delta_x[:, step, 0] = train_trace_move.predicted_bin(x_logits, zero_x, predictor["move_thresholds"]["x"])
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                embeddings = model.action_in_to_tokens(actions)
                current = model.bc_transformer.action_decoder(context[:, step:step + 1], embeddings[:, step:step + 1])
            y_logits = model.mouse_delta_y_out_logits(current[:, 0, move_slot + 1].float())
            actions.mouse_delta_y[:, step, 0] = train_trace_move.predicted_bin(y_logits, zero_y, predictor["move_thresholds"]["y"])
    contexts = torch.stack(contexts, dim=1)
    return (contexts, torch.stack(fire_probabilities, dim=1)) if return_probabilities else contexts


def build_cache(model, selected, view, predictor=None):
    frames = train_trace_bc.load_frames(selected, view)
    result = {}
    done = 0
    total = sum(len(windows) for windows in selected.values())
    size = train_bc.bc_data.WINDOW_SIZE
    zero_x = int(torch.bucketize(torch.tensor(0.0), model.action_mapping._mouse_delta_x_edges.cpu()).item())
    zero_y = int(torch.bucketize(torch.tensor(0.0), model.action_mapping._mouse_delta_y_edges.cpu()).item())
    text = torch.zeros((1, size, 1, model._get_text_embedding_dim()), device="cuda", dtype=torch.bfloat16)
    for key, windows in selected.items():
        encoded = []
        for window in windows:
            cells = window["cells"]
            images = np.stack([frames[window["path"], cell["frame_index"]] for cell in cells])
            images = torch.from_numpy(images).permute(0, 3, 1, 2).unsqueeze(0).to("cuda")
            button = torch.tensor([int(cell["left_down"]) for cell in cells], dtype=torch.long, device="cuda")
            dx = torch.tensor([cell["dx"] for cell in cells], dtype=torch.float32)
            dy = torch.tensor([cell["dy"] for cell in cells], dtype=torch.float32)
            x_bins = torch.bucketize(dx, model.action_mapping._mouse_delta_x_edges.cpu()).to("cuda")
            y_bins = torch.bucketize(dy, model.action_mapping._mouse_delta_y_edges.cpu()).to("cuda")
            keys = torch.zeros((1, size, model.n_keyboard_actions), dtype=torch.long, device="cuda")
            buttons = torch.stack((button, torch.zeros_like(button)), dim=1).unsqueeze(0)
            true_actions = StructuredAction(keys=keys, mouse_buttons=buttons,
                                            mouse_delta_x=x_bins.view(1, size, 1), mouse_delta_y=y_bins.view(1, size, 1))
            zero_actions = StructuredAction(keys=keys, mouse_buttons=torch.zeros_like(buttons),
                                            mouse_delta_x=torch.full_like(true_actions.mouse_delta_x, zero_x),
                                            mouse_delta_y=torch.full_like(true_actions.mouse_delta_y, zero_y))
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                true_emb = model.action_in_to_tokens(true_actions)
                zero_emb = model.action_in_to_tokens(zero_actions)
                _, true_context, _, _ = model.bc_transformer(model._normalize_frames(images), true_emb, text)
                if predictor is None:
                    _, alternate_context, _, _ = model.bc_transformer(model._normalize_frames(images), zero_emb, text)
                else:
                    alternate_context = torch.zeros_like(true_context)
            encoded.append((true_context[0].cpu(), alternate_context[0].cpu(), true_emb[0].cpu(),
                            button.cpu(), x_bins.cpu(), y_bins.cpu(), dx, dy))
            done += 1
            if done % 50 == 0 or done == total:
                print(f"Encoded {done}/{total} windows with two history contexts", flush=True)
        columns = [torch.stack(column) for column in zip(*encoded)]
        if predictor is not None:
            self_context = []
            for start in range(0, len(windows), 8):
                self_context.append(predicted_history_context(model, windows[start:start + 8], frames, predictor))
                if (start // 8) % 10 == 0:
                    print(f"Self-history {key[0]} {key[1]} {min(start + 8, len(windows))}/{len(windows)}", flush=True)
            columns[1] = torch.cat(self_context)
        result[key] = tuple(column.to("cuda") for column in columns)
    return result


def logits_for(model, data, use_zero_history, zero_decoder_inputs=False):
    true_context, zero_context, embeddings, button, x, y, dx, dy = data
    context = zero_context if use_zero_history else true_context
    if zero_decoder_inputs:
        n, size = button.shape
        zero_x = int(torch.bucketize(torch.tensor(0.0), model.action_mapping._mouse_delta_x_edges.cpu()).item())
        zero_y = int(torch.bucketize(torch.tensor(0.0), model.action_mapping._mouse_delta_y_edges.cpu()).item())
        zeros = StructuredAction(keys=torch.zeros((n, size, model.n_keyboard_actions), dtype=torch.long, device="cuda"),
                                 mouse_buttons=torch.zeros((n, size, model.n_mouse_button_actions), dtype=torch.long, device="cuda"),
                                 mouse_delta_x=torch.full((n, size, 1), zero_x, dtype=torch.long, device="cuda"),
                                 mouse_delta_y=torch.full((n, size, 1), zero_y, dtype=torch.long, device="cuda"))
        with torch.no_grad():
            embeddings = model.action_in_to_tokens(zeros)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        features = model.bc_transformer.action_decoder(context, embeddings)
    start = model.n_keyboard_actions
    move = start + model.n_mouse_button_actions
    logits = (model.mouse_button_out_logits(features[:, :, start].float()),
              model.mouse_delta_x_out_logits(features[:, :, move].float()),
              model.mouse_delta_y_out_logits(features[:, :, move + 1].float()))
    return logits, (button, x, y, dx, dy)


def validation(model, groups, threshold=None, alternate_label="zero", vision_only=False, group_names=("single", "five")):
    if len(groups) != len(group_names) or not groups:
        raise ValueError("Validation groups and names must be nonempty and match")
    outcomes = {}
    histories = ("vision_true_current", "vision_zero_current") if vision_only else ("true", alternate_label)
    with torch.no_grad():
        for history in histories:
            groups_out = []
            for group in groups:
                logits, labels = logits_for(model, group, vision_only or history != "true", history == "vision_zero_current")
                groups_out.append((logits[0].softmax(-1)[..., 1].cpu(), labels[0].cpu()))
            outcomes[history] = groups_out
    def report(value):
        result = {}
        for history, entries in outcomes.items():
            result[history] = {name: calibrate_bc.metrics(probability >= value, labels)
                               for name, (probability, labels) in zip(group_names, entries)}
            probability = torch.cat([item[0].reshape(-1) for item in entries])
            labels = torch.cat([item[1].reshape(-1) for item in entries])
            result[history]["combined"] = calibrate_bc.metrics(probability >= value, labels)
        return result
    if threshold is None:
        choices = []
        for value in (i / 100 for i in range(1, 100)):
            result = report(value)
            eligible = all(result[h]["combined"]["precision"] is not None and result[h]["combined"]["precision"] >= 0.30 and
                           result[h]["combined"]["recall"] is not None and result[h]["combined"]["recall"] >= 0.20 and
                           all(result[h][g]["recall"] is not None and result[h][g]["recall"] >= 0.10 for g in group_names)
                           for h in histories)
            score = min(result[h]["combined"]["f1"] or 0 for h in histories)
            choices.append((eligible, score, value))
        _, _, threshold = max(choices)
    result = report(threshold)
    eligible = all(result[h]["combined"]["precision"] is not None and result[h]["combined"]["precision"] >= 0.30 and
                   result[h]["combined"]["recall"] is not None and result[h]["combined"]["recall"] >= 0.20 and
                   all(result[h][g]["recall"] is not None and result[h][g]["recall"] >= 0.10 for g in group_names)
                   for h in histories)
    return {"threshold": threshold, "eligible": eligible, "history": result,
            "worst_history_f1": min(result[h]["combined"]["f1"] or 0 for h in histories)}


def movement_thresholds(model, groups, vision_only=False):
    values = {axis: {} for axis in ("x", "y")}
    zeros = {"x": int(torch.bucketize(torch.tensor(0.0), model.action_mapping._mouse_delta_x_edges.cpu()).item()),
             "y": int(torch.bucketize(torch.tensor(0.0), model.action_mapping._mouse_delta_y_edges.cpu()).item())}
    with torch.no_grad():
        for history in ("true", "zero"):
            for zero_decoder in ((False, True) if vision_only else (False,)):
                for axis, index in (("x", 1), ("y", 2)):
                    pairs = []
                    for group in groups:
                        logits, labels = logits_for(model, group, history == "zero", zero_decoder)
                        pairs.append(((1 - logits[index].softmax(-1)[..., zeros[axis]]).cpu(), (labels[index + 2] != 0).cpu()))
                    values[axis][f"{history}_{zero_decoder}"] = (torch.cat([pair[0].reshape(-1) for pair in pairs]),
                                                                  torch.cat([pair[1].reshape(-1) for pair in pairs]))
    thresholds = {}
    for axis in ("x", "y"):
        choices = []
        for value in (i / 100 for i in range(1, 100)):
            measures = [calibrate_bc.metrics(probability >= value, actual) for probability, actual in values[axis].values()]
            eligible = all(row["precision"] is not None and row["precision"] >= 0.30 and
                           row["recall"] is not None and row["recall"] >= 0.20 for row in measures)
            choices.append((eligible, min(row["f1"] or 0 for row in measures), value))
        eligible, score, threshold = max(choices)
        thresholds[axis] = {"threshold": threshold, "eligible": eligible, "worst_history_f1": score}
    return thresholds


def save_checkpoint(model, path, metadata):
    data = dict(metadata)
    data.update({"task": "trace_fire_and_move_decoder_robust_history", "base_checkpoint_sha256": train_bc.runtime.CHECKPOINT_SHA256,
                 "sequence_length": train_bc.bc_data.WINDOW_SIZE,
                 "decoder": {k: v.detach().cpu().clone() for k, v in model.bc_transformer.action_decoder.state_dict().items()},
                 "heads": {name: {k: v.detach().cpu().clone() for k, v in getattr(model, name).state_dict().items()} for name in train_bc.HEADS}})
    temporary = path.with_suffix(".tmp")
    torch.save(data, temporary)
    temporary.replace(path)


def load_checkpoint(model, path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["task"] != "trace_fire_and_move_decoder_robust_history" or data["base_checkpoint_sha256"] != train_bc.runtime.CHECKPOINT_SHA256 or data["sequence_length"] != train_bc.bc_data.WINDOW_SIZE or set(data["heads"]) != set(train_bc.HEADS):
        raise ValueError("Incompatible robust decoder checkpoint")
    model.bc_transformer.action_decoder.float().load_state_dict(data["decoder"], strict=True)
    for name in train_bc.HEADS:
        getattr(model, name).load_state_dict(data["heads"][name], strict=True)
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fire_run", type=Path)
    parser.add_argument("move_run", type=Path)
    parser.add_argument("--steps", type=train_bc.positive_int, default=300)
    parser.add_argument("--evaluate-every", type=train_bc.positive_int, default=25)
    parser.add_argument("--batch-windows", type=train_bc.positive_int, default=8)
    parser.add_argument("--initial-robust", type=Path)
    parser.add_argument("--vision-only", action="store_true", help="Ignore prior action tokens; use only recorded image history")
    args = parser.parse_args()
    if args.batch_windows % 2:
        parser.error("batch-windows must be even")
    fire_manifest = json.loads((args.fire_run / "manifest.json").read_text(encoding="utf-8"))
    move_manifest = json.loads((args.move_run / "manifest.json").read_text(encoding="utf-8"))
    settings = fire_manifest["args"]
    if Path(move_manifest["fire_run"]) != args.fire_run or move_manifest["view"] != settings["view"]:
        raise ValueError("Incompatible initial fire and movement heads")
    torch.manual_seed(settings["seed"])
    selected, sessions, audit = trace_bc_data.load_split(train_bc.runtime.DATA, settings["train_windows"], settings["validation_windows"], seed=settings["seed"])
    if sessions != fire_manifest["source_sessions"]:
        raise ValueError("Source sessions do not match previous experiments")
    for (split, group), windows in selected.items():
        if windows != fire_manifest["windows"][f"{split}_{group}"]:
            raise ValueError("Window selection differs from previous experiments")
    alternate_label = "predicted" if args.initial_robust is not None and not args.vision_only else "zero"
    prefix = "trace_vision_" if args.vision_only else "trace_self_" if args.initial_robust is not None else "trace_robust_"
    run = train_bc.runtime.EXPERIMENTS / "training-runs" / (prefix + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run.mkdir(parents=True)
    manifest = {"fire_run": str(args.fire_run), "move_run": str(args.move_run), "initial_robust": str(args.initial_robust) if args.initial_robust else None,
                "args": vars(args) | {"fire_run": str(args.fire_run), "move_run": str(args.move_run), "initial_robust": str(args.initial_robust) if args.initial_robust else None},
                "history_mode": "vision_only" if args.vision_only else alternate_label,
                "view": settings["view"], "source_sessions": sessions, "audit": audit,
                "history_training": ("Prior action history is always zero. Current decoder input actions randomly alternate between true and zero during training." if args.vision_only else f"Batches randomly alternate between true prior action history and {alternate_label} history, generated without labels. Current decoder slots use teacher-forced preceding action tokens.") + " Frozen image encoder and temporal backbone; train action decoder and three mouse heads.",
                "selection": ("Validation only: maximize fire F1 with zero prior action history;" if args.vision_only else f"Validation only: maximize the lower fire F1 of true and {alternate_label} histories with one threshold;") + " prefer precision >= 0.30 and recall >= 0.20 in both and group recalls >= 0.10.",
                "limitations": "Offline recorded teacher decision frames, variable intervals, Pico count/pixel mismatch, unknown keyboard and other buttons; no real control."}
    (run / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Run directory: {run}", flush=True)
    started = time.monotonic()
    model = train_bc.prepare_model()
    train_trace_bc.load_checkpoint(model, args.fire_run / "best_fire_event_head.pt")
    train_trace_move.load_checkpoint(model, args.move_run / "best_move_heads.pt")
    predictor = None
    if args.initial_robust is not None:
        prior_manifest = json.loads((args.initial_robust / "manifest.json").read_text(encoding="utf-8"))
        if Path(prior_manifest["fire_run"]) != args.fire_run or Path(prior_manifest["move_run"]) != args.move_run or prior_manifest["view"] != settings["view"]:
            raise ValueError("Initial robust decoder is incompatible")
        predictor = load_checkpoint(model, args.initial_robust / "best_robust_decoder.pt")
        if args.vision_only:
            predictor = None
    cache = build_cache(model, selected, settings["view"], predictor)
    if args.vision_only:
        cache = {key: (columns[1], *columns[1:]) for key, columns in cache.items()}
    model.requires_grad_(False)
    model.bc_transformer.action_decoder.float().requires_grad_(True)
    for name in train_bc.HEADS:
        getattr(model, name).requires_grad_(True)
    optimizer = torch.optim.AdamW([
        {"params": list(model.bc_transformer.action_decoder.parameters()), "lr": 1e-5},
        {"params": [p for name in train_bc.HEADS for p in getattr(model, name).parameters()], "lr": 1e-4},
    ], weight_decay=0.01)
    train_groups = tuple(cache["train", group] for group in ("single", "five"))
    val_groups = tuple(cache["validation", group] for group in ("single", "five"))
    rng = random.Random(settings["seed"] + 3)
    best = None
    interval_losses = []
    with (run / "metrics.jsonl").open("x", encoding="utf-8") as metrics:
        for step in range(args.steps + 1):
            if step == 0 or step % args.evaluate_every == 0 or step == args.steps:
                val = validation(model, val_groups, alternate_label=alternate_label, vision_only=args.vision_only)
                if best is None or (val["eligible"], val["worst_history_f1"]) > (best["eligible"], best["worst_history_f1"]):
                    best = {"view": settings["view"], "step": step, "threshold": val["threshold"],
                            "eligible": val["eligible"], "worst_history_f1": val["worst_history_f1"]}
                    save_checkpoint(model, run / "best_robust_decoder.pt", best)
                mean_loss = sum(interval_losses) / len(interval_losses) if interval_losses else None
                metrics.write(json.dumps({"step": step, "training_loss_mean_since_previous_evaluation": mean_loss, "validation": val}) + "\n")
                metrics.flush()
                print(f"step={step} training_loss={mean_loss} worst_val_f1={val['worst_history_f1']:.3f} best={best['worst_history_f1']:.3f}", flush=True)
                interval_losses.clear()
            if step == args.steps:
                break
            batches = []
            for group in train_groups:
                indices = torch.tensor([rng.randrange(group[0].shape[0]) for _ in range(args.batch_windows // 2)], device="cuda")
                batches.append(tuple(column.index_select(0, indices) for column in group))
            batch = train_bc.combine(batches)
            logits, labels = logits_for(model, batch, bool(rng.randrange(2)), args.vision_only and bool(rng.randrange(2)))
            losses = []
            for output, target, weight_active in zip(logits, labels[:3], (None, labels[3] != 0, labels[4] != 0)):
                per_item = F.cross_entropy(output.reshape(-1, output.shape[-1]), target.reshape(-1), reduction="none")
                weights = torch.ones_like(per_item) if weight_active is None else torch.where(weight_active.reshape(-1), 2.0, 1.0)
                losses.append((per_item * weights).sum() / weights.sum() / math.log(output.shape[-1]))
            loss = sum(losses) / len(losses)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite robust training loss at {step}")
            interval_losses.append(loss.item())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for group in optimizer.param_groups for p in group["params"]], 1.0, error_if_nonfinite=True)
            optimizer.step()
    checkpoint = load_checkpoint(model, run / "best_robust_decoder.pt")
    verified = validation(model, val_groups, checkpoint["threshold"], alternate_label, args.vision_only)
    if abs(verified["worst_history_f1"] - checkpoint["worst_history_f1"]) > 1e-8:
        raise ValueError("Reloaded robust decoder did not reproduce validation")
    calibrated_moves = movement_thresholds(model, val_groups, args.vision_only)
    best["move_thresholds"] = {axis: info["threshold"] for axis, info in calibrated_moves.items()}
    save_checkpoint(model, run / "best_robust_decoder.pt", best)
    summary = {"best": best, "reload_validation": verified, "movement_calibration": calibrated_moves, "total_seconds": time.monotonic() - started,
               "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(), "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved()}
    (run / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(run), **summary}, indent=2), flush=True)


if __name__ == "__main__":
    main()
