"""Offline direct-action BC and causal held-session replay on aligned teacher traces."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

import trace_bc_data
from temporal_action_bc import ActionNetwork, FORMAT, HISTORY, KEYS, decode, encode_action, image_tensor, loss

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parents[1] / "data" / "collected" / "static_target"


def segments(windows):
    unique = {}
    for window in windows:
        for cell in window["cells"]:
            key = window["path"], window["episode_id"], cell["step"]
            if key in unique and unique[key]["cell"] != cell:
                raise ValueError(f"Conflicting labels: {key}")
            unique[key] = dict(cell=cell, path=window["path"], episode=window["episode_id"],
                               source=window["source"], session=window["source_session_id"])
    runs, run, previous = [], [], None
    for key, row in sorted(unique.items()):
        stamp = row["cell"]["frame_received_qpc_ns"]
        if previous is not None:
            oldkey, oldstamp = previous
            if key[:2] != oldkey[:2] or key[2] != oldkey[2] + 1 or stamp - oldstamp > trace_bc_data.MAX_FRAME_GAP_NS:
                if run:
                    runs.append(run)
                run = []
            elif stamp <= oldstamp:
                raise ValueError("Non-increasing capture timestamps")
        run.append(row)
        previous = key, stamp
    if run:
        runs.append(run)
    return runs


class Dataset:
    def __init__(self, windows):
        runs = segments(windows)
        images, mouse, keys, known, dt, previous, valid, targets = [], [], [], [], [], [], [], []
        traces = {}
        self.runs, self.windows, self.rows = [], [], []
        lb = KEYS.index("LB")
        for run in runs:
            ids = []
            for i, row in enumerate(run):
                c = row["cell"]
                index = len(images)
                ids.append(index)
                self.rows.append(row)
                if row["path"] not in traces:
                    with (Path(row["path"]) / "trace.jsonl").open(encoding="utf-8") as source:
                        traces[row["path"]] = {r["step"]: r for r in map(json.loads, source)}
                trace = traces[row["path"]][c["step"]]
                offset = trace.get("crosshair_error_px") if trace.get("selected_target") else None
                if offset is not None:
                    point = (np.array(offset) + [960, 540]) / 20
                    if not np.isfinite(point).all() or not (0 <= point[0] < 96 and 0 <= point[1] < 54):
                        raise ValueError(f"Invalid teacher target: {row['path']} {c['step']}")
                    targets.append(int(point[1]) * 96 + int(point[0]))
                else:
                    targets.append(-1)
                with Image.open(Path(row["path"]) / c["frame"]) as im:
                    images.append(image_tensor(im))
                mouse.append([c["dx"], c["dy"]])
                key, mask = [0.] * len(KEYS), [0.] * len(KEYS)
                key[lb], mask[lb] = float(c["left_down"]), 1.
                keys.append(key)
                known.append(mask)
                dt.append((c["frame_received_qpc_ns"] - run[i-1]["cell"]["frame_received_qpc_ns"]) / 1e9 if i else 0.)
                previous.append(index - 1 if i else index)
                valid.append(float(i > 0))
                if len(ids) >= HISTORY:
                    self.windows.append(ids[-HISTORY:])
            self.runs.append(ids)
        if not self.windows:
            raise ValueError("No complete histories")
        self.images = torch.stack(images).cuda()
        self.mouse = torch.tensor(mouse, device="cuda", dtype=torch.float32)
        self.keys = torch.tensor(keys, device="cuda")
        self.known = torch.tensor(known, device="cuda")
        self.dt = torch.tensor(dt, device="cuda")
        self.valid = torch.tensor(valid, device="cuda")
        self.targets = torch.tensor(targets, device="cuda")
        self.previous = encode_action(self.mouse[previous], self.keys[previous], self.known[previous]) * self.valid[:, None]
        self.windows = torch.tensor(self.windows, device="cuda")


def metrics(pred, actual):
    pm, pk = pred
    mouse, keys = actual
    lb = KEYS.index("LB")
    p, y = pk[:, lb] > 0, keys[:, lb] > 0
    tp, fp, fn = int((p & y).sum()), int((p & ~y).sum()), int((~p & y).sum())
    result = {"n": len(y), "fire": {"tp": tp, "fp": fp, "fn": fn,
              "f1": 2 * tp / max(1, 2 * tp + fp + fn), "predicted": int(p.sum()), "teacher": int(y.sum())}}
    for j, name in enumerate(("x", "y")):
        active = mouse[:, j] != 0
        correct = (pm[:, j].sign() == mouse[:, j].sign()) & active
        reversed_direction = pm[:, j] * mouse[:, j] < 0
        result[name] = {"active": int(active.sum()), "correct": int(correct.sum()),
                        "missed": int(((pm[:, j] == 0) & active).sum()),
                        "reversed": int(reversed_direction.sum()),
                        "extra": int(((pm[:, j] != 0) & ~active).sum()),
                        "active_direction_accuracy": float(correct.sum() / active.sum().clamp_min(1)),
                        "direction_f1": float(2 * correct.sum() / (active.sum() + (pm[:, j] != 0).sum()).clamp_min(1)),
                        "active_mae_counts": float((pm[active, j] - mouse[active, j]).abs().mean()) if active.any() else None}
    return result


@torch.inference_mode()
def replay(net, data, enabled, teacher_history=False, include_warmup=False, action_trace=None):
    net.eval()
    features = torch.cat([net.encode(b) for b in data.images.split(32)])
    predictions, labels = [], []
    for ids in data.runs:
        prior = torch.zeros_like(data.previous[0])
        history = []
        for i, index in enumerate(ids):
            history = (history + [(index, prior)])[-HISTORY:]
            ix = torch.tensor([h[0] for h in history], device="cuda")
            previous = torch.stack([h[1] for h in history])[None]
            out = net.sequence(features[ix][None], previous, data.dt[ix][None], data.valid[ix][None])
            pm, pk = decode(tuple(o[:, -1] for o in out), enabled)
            prior = (encode_action(data.mouse[index:index+1], data.keys[index:index+1], data.known[index:index+1])
                     if teacher_history else encode_action(pm, pk, enabled[None]))[0]
            if include_warmup or i >= HISTORY - 1:
                predictions.append(torch.cat((pm[0], pk[0])))
                labels.append(index)
                if action_trace is not None:
                    action_trace.append((index, pm[0].tolist(), pk[0].tolist()))
    pred = torch.stack(predictions)
    return metrics((pred[:, :2], pred[:, 2:]), (data.mouse[labels], data.keys[labels]))


def score(result):
    quality = (result["fire"]["f1"] + result["x"]["direction_f1"] + result["y"]["direction_f1"]) / 3
    return quality, -sum(result[a]["active_mae_counts"] or 0 for a in ("x", "y"))


def main(args):
    if args.steps < 1 or args.batch < 1 or args.evaluate_every < 1:
        raise ValueError("Steps, batch and evaluation interval must be positive")
    if not np.isfinite(args.aux_weight) or args.aux_weight < 0:
        raise ValueError("Auxiliary loss weight must be finite and nonnegative")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(4)
    manifest_path = args.run / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_windows = manifest["training_windows"]["single"]
    if args.overfit:
        train_windows = random.sample(train_windows, min(args.overfit, len(train_windows)))
    train_sessions = {w["source_session_id"] for w in train_windows}
    split = {"train": train_windows}
    for name in ("single_front_9", "single_front_10", "single_front_new_2"):
        dataset = "single_front_merged_with_new" if name.endswith("new_2") else "single_front_clean"
        windows, session, _ = trace_bc_data.load_source_windows(DATA, DATA / dataset, name, "validation" if name == "single_front_9" else "regression")
        if session in train_sessions:
            raise ValueError("Source-session leakage")
        train_sessions.add(session)
        split[name] = windows
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "source_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
              "sources": {k: dict(Counter(w["source"] for w in ws)) for k, ws in split.items()},
              "labels": "Actual aligned Pico relative counts and left-button-down events; 50ms execution pulse. Other key labels UNKNOWN, masked in loss and disabled for this checkpoint.",
              "history": "Past images, past actions and elapsed capture time only. Scheduled predicted-action history in training; no teacher actions in deployment/replay.",
              "selection": "Validation single_front_9 mean of fire F1 and signed-move F1 (penalizes extra/missed/reversed moves), ties by active magnitude MAE; fixed argmax decisions, no target rules. Overfit mode selects on training only.",
              "limitations": "Irregular teacher decision observations. Fire events, not general held-state supervision. Regression sessions were examined in prior experiments and are NOT a fresh blind test. Offline imitation metrics are not kill rates."}
    print("Loading aligned frames...", flush=True)
    data = {k: Dataset(ws) for k, ws in split.items()}
    train = data["train"]
    report["decisions"] = {k: len(v.rows) for k, v in data.items()}
    enabled = train.known.amax(0)
    weights = []
    for j in range(2):
        counts = torch.bincount((train.mouse[:, j].sign() + 1).long(), minlength=3).float()
        weights.append((counts.sum() / counts.clamp_min(1)).sqrt())
    weights = torch.stack(weights)
    weights /= weights.mean(1, keepdim=True)
    net = ActionNetwork().cuda()
    if args.encoder:
        state = torch.load(args.encoder, map_location="cpu", weights_only=True)
        net.encoder.load_state_dict({k: v for k, v in state["network"].items() if int(k.split(".")[0]) < 8})
        with torch.no_grad():
            net.spatial.weight[0].copy_(state["network"]["8.weight"][0])
            net.spatial.bias[0].copy_(state["network"]["8.bias"][0])
        report["encoder_sha256"] = hashlib.sha256(args.encoder.read_bytes()).hexdigest()
    report["parameters"] = sum(p.numel() for p in net.parameters())
    if args.freeze_encoder:
        net.encoder.requires_grad_(False)
    report["trainable_parameters"] = sum(p.numel() for p in net.parameters() if p.requires_grad)
    report["code_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in (Path(__file__), ROOT / "temporal_action_bc.py")}
    report["interval_s"] = float(train.dt[train.dt > 0].median())
    (args.output / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    optimizer = torch.optim.AdamW([
        {"params": net.encoder.parameters(), "lr": 1e-4 if args.encoder else 5e-4},
        {"params": [p for n, p in net.named_parameters() if not n.startswith("encoder.")], "lr": 1e-3}], weight_decay=1e-4)
    best, losses = (-1., -float("inf")), []
    started = time.monotonic()
    with (args.output / "metrics.jsonl").open("x", encoding="utf-8", buffering=1) as log:
        for step in range(args.steps + 1):
            if step % args.evaluate_every == 0 or step == args.steps:
                validation = replay(net, train if args.overfit else data["single_front_9"], enabled,
                                    include_warmup=bool(args.overfit))
                row = {"step": step, "loss": float(np.mean(losses)) if losses else None,
                       "selection": validation, "seconds": time.monotonic() - started}
                if score(validation) > best:
                    best = score(validation)
                    torch.save({"format": FORMAT, "network": net.state_dict(), "hidden": net.hidden,
                                "keys": list(KEYS), "enabled": enabled.cpu().tolist(), "step": step,
                                "duration_us": 50_000, "interval_s": report["interval_s"],
                                "selection": validation}, args.output / "temporal_action.pt")
                print(json.dumps(row), file=log)
                print(json.dumps(row), flush=True)
                losses.clear()
            if step == args.steps:
                break
            net.train()
            ix = train.windows[torch.randint(len(train.windows), (args.batch,), device="cuda")]
            b, t = ix.shape
            visual, heatmap = net.encode(train.images[ix.flatten()], return_spatial=True)
            visual = visual.reshape(b, t, -1)
            previous = train.previous[ix].clone()
            if not args.overfit and step > args.steps // 5:
                with torch.no_grad():
                    trial = net.sequence(visual.detach(), previous, train.dt[ix], train.valid[ix])
                    pm, pk = decode(trial, enabled)
                    predicted = encode_action(pm, pk, enabled.expand_as(pk))
                    choose = torch.rand(b, t - 1, 1, device="cuda") < .5
                    previous[:, 1:] = torch.where(choose, predicted[:, :-1], previous[:, 1:])
            outputs = net.sequence(visual, previous, train.dt[ix], train.valid[ix])
            objective = loss(outputs, train.mouse[ix], train.keys[ix], train.known[ix], weights)
            targets = train.targets[ix.flatten()]
            known_targets = targets >= 0
            if args.aux_weight and known_targets.any():
                objective = objective + args.aux_weight * F.cross_entropy(heatmap[known_targets], targets[known_targets])
            if not torch.isfinite(objective):
                raise FloatingPointError(f"Non-finite objective at step {step}")
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            losses.append(objective.item())
    state = torch.load(args.output / "temporal_action.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(state["network"])
    results = {name: replay(net, ds, enabled, include_warmup=name == "train") for name, ds in data.items()}
    results["train_teacher_history"] = replay(net, train, enabled, teacher_history=True, include_warmup=True)
    selection = results["train" if args.overfit else "single_front_9"]
    if selection != state["selection"]:
        raise ValueError("Checkpoint reload changed selection metrics")
    summary = {"step": state["step"], "sets": results, "seconds": time.monotonic() - started,
               "parameters": report["parameters"]}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--freeze-encoder", action="store_true")
    parser.add_argument("--aux-weight", type=float, default=0.)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--evaluate-every", type=int, default=100)
    parser.add_argument("--overfit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    main(parser.parse_args())
