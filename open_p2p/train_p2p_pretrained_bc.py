"""BC from official P2P weights, with full-frame vision and causal action history."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

import p2p_pretrained_bc as policy
from train_temporal_action_bc import DATA, Dataset, KEYS, metrics, score, trace_bc_data


def load_data(run, overfit):
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    train = manifest["training_windows"]["single"]
    if overfit:
        rng = random.Random(42)
        pool = list(train)
        rng.shuffle(pool)
        groups = [[w for w in pool if w["cells"][-1]["dx"] or w["cells"][-1]["dy"]],
                  [w for w in pool if w["cells"][-1]["left_down"]],
                  [w for w in pool if not any(w["cells"][-1][k] for k in ("dx", "dy", "left_down"))]]
        train = [w for g in groups for w in g[:overfit//3]]
        if len(train) != overfit:
            raise ValueError("Overfit selection needs a multiple of three and enough active examples")
    split = {"train": train}
    sessions = {w["source_session_id"] for w in train}
    for name in ("single_front_9", "single_front_10", "single_front_new_2"):
        base = "single_front_merged_with_new" if name.endswith("new_2") else "single_front_clean"
        ws, session, _ = trace_bc_data.load_source_windows(DATA, DATA/base, name, "validation" if name == "single_front_9" else "regression")
        if session in sessions:
            raise ValueError("Source-session leakage")
        sessions.add(session)
        split[name] = ws
    return split, {k: Dataset(ws) for k, ws in split.items()}


@torch.inference_mode()
def replay(model, data):
    model.eval()
    predicted, actual = [], []
    for ids in data.runs:
        prior_mouse = torch.zeros(len(ids), 2, device="cuda")
        prior_fire = torch.zeros(len(ids), device="cuda")
        known = torch.zeros(len(ids), 3, device="cuda")
        for i in range(policy.SIZE-1, len(ids)):
            start = i-policy.SIZE+1
            ix = ids[start:i+1]
            dt = data.dt[ix][None].clone()
            dt[:, 0] = 0
            mouse, fire, _ = policy.predict_last(model, data.images[ix][None], prior_mouse[start:i+1][None],
                                                 prior_fire[start:i+1][None], known[start:i+1][None], dt)
            prior_mouse[i], prior_fire[i], known[i] = mouse[0], fire[0], 1
            key = torch.zeros(len(KEYS), device="cuda")
            key[KEYS.index("LB")] = fire[0]
            predicted.append(torch.cat((mouse[0], key)))
            actual.append(ids[i])
    pred = torch.stack(predicted)
    return metrics((pred[:, :2], pred[:, 2:]), (data.mouse[actual], data.keys[actual]))


def save(model, output, step, selection, interval):
    state = {"format": policy.FORMAT, "base_sha256": policy.train_bc.runtime.CHECKPOINT_SHA256,
             "network": {k: v.detach().cpu().clone() for k,v in model.state_dict().items()},
             "step": step, "selection": selection, "interval_s": interval,
             "enabled_actions": ["mouse_delta_x", "mouse_delta_y", "LB"]}
    temporary = output.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(output)


@torch.no_grad()
def causal_audit(model, data):
    ix = data.windows[:1]
    images, mouse = data.images[ix], data.mouse[ix]
    fire, dt = data.keys[ix, KEYS.index("LB")], data.dt[ix].clone()
    dt[:, 0] = 0
    known = torch.ones(*ix.shape, 3, device="cuda")
    _, original = policy.forward(model, images, mouse, fire, known, dt)
    changed_mouse, changed_fire = mouse.clone(), fire.clone()
    changed_mouse[:, -1] += 150
    changed_fire[:, -1] = 1 - changed_fire[:, -1]
    _, changed = policy.forward(model, images, changed_mouse, changed_fire, known, dt)
    current_difference = float((original-changed).abs().max())
    future = images.clone()
    future[:, -1] = 0
    _, changed = policy.forward(model, future, mouse, fire, known, dt)
    future_difference = float((original[:, :-1]-changed[:, :-1]).abs().max())
    if current_difference or future_difference:
        raise ValueError(f"Causal leakage: current action {current_difference}, future image {future_difference}")
    return {"current_label_changes_context_max": current_difference, "future_image_changes_past_max": future_difference}


def main(args):
    if args.steps < 1 or args.batch < 1 or args.evaluate_every < 1 or args.aux_weight < 0:
        raise ValueError("Invalid training arguments")
    torch.manual_seed(42)
    torch.set_num_threads(4)
    random.seed(42)
    args.output.mkdir(parents=True, exist_ok=False)
    print("Loading aligned source frames", flush=True)
    splits, data = load_data(args.run, args.overfit)
    train = data["train"]
    print("Loading official P2P-150M pretrained model", flush=True)
    model = policy.build_model()
    interval = float(train.dt[train.dt > 0].median())
    report = {"args": {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
              "base": str(policy.train_bc.runtime.CHECKPOINT), "base_sha256": policy.train_bc.runtime.CHECKPOINT_SHA256,
              "parameters": sum(p.numel() for p in model.parameters()),
              "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
              "sources": {k: sorted({w["source_session_id"] for w in ws}) for k,ws in splits.items()},
              "decisions": {k: len(v.rows) for k,v in data.items()},
              "architecture": "Official EfficientNet image tokenizer, 10-layer temporal Transformer, autoregressive action decoder and original action vocabulary retained. Full 384x216 images pooled to native tokenizer projection grid. Zero-initialized elapsed-time adapter and learned within-bin count correction added.",
              "supervision": "BC on aligned Pico counts and LB down events; optional training-only localization auxiliary head on pretrained image features. NO spatial-student/Temporal-VA weights loaded.",
              "unknown_actions": "Keyboard and other mouse buttons unknown; their token inputs masked and no negative targets supplied. Keyboard head/embedding and mouse-button embedding frozen. Native vocabulary is retained but has unsupported keys requiring future extension.",
              "selection": "Mean fire and signed-move F1 on single_front_9; ties by magnitude MAE. Overfit selects only on training subset. Regression sessions have been examined in previous experiments, not a fresh blind test.",
              "limitations": "Irregular teacher decision observations and 50ms click pulses, not generic held-state trajectories. No guarantee of other-skill retention. Offline imitation metrics are not game kills.",
              "interval_s": interval,
              "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in (Path(__file__), Path(policy.__file__))}}
    report["causal_audit"] = causal_audit(model, train)
    (args.output/"manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    head_names = ("mouse_residual_", "location_aux", "image_tokenizer.time_embedding")
    heads = [p for n,p in model.named_parameters() if p.requires_grad and n.startswith(head_names)]
    backbone = [p for n,p in model.named_parameters() if p.requires_grad and not n.startswith(head_names)]
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": args.lr}, {"params": heads, "lr": args.lr*10}], weight_decay=1e-4)
    best, losses = (-1., -float("inf")), []
    started = time.monotonic()
    with (args.output/"metrics.jsonl").open("x", encoding="utf-8", buffering=1) as log:
        for step in range(args.steps+1):
            if step % args.evaluate_every == 0 or step == args.steps:
                result = replay(model, train if args.overfit else data["single_front_9"])
                row = {"step": step, "loss": float(np.mean(losses)) if losses else None,
                       "selection": result, "seconds": time.monotonic()-started}
                if score(result) > best:
                    best = score(result)
                    save(model, args.output/"p2p_bc.pt", step, result, interval)
                print(json.dumps(row), file=log)
                print(json.dumps(row), flush=True)
                losses.clear()
            if step == args.steps:
                break
            ix = train.windows[torch.randint(len(train.windows), (args.batch,), device="cuda")]
            images, mouse = train.images[ix], train.mouse[ix]
            fire = train.keys[ix, KEYS.index("LB")]
            dt = train.dt[ix].clone()
            dt[:, 0] = 0
            known = torch.ones(*ix.shape, 3, device="cuda")
            history_mouse, history_fire = mouse.clone(), fire.clone()
            # Include cold starts: past labels cannot become a prerequisite for acting.
            keep_sequence = (torch.rand(len(ix), 1, 1, device="cuda") > .5).float()
            keep_step = (torch.rand(*ix.shape, 1, device="cuda") > .25).float()
            known *= keep_sequence * keep_step
            out, _ = policy.forward(model, images, history_mouse, history_fire, known, dt,
                                    decoder_known=torch.ones_like(known))
            objective = policy.bc_loss(model, out, mouse, fire)
            if args.aux_weight:
                objective = objective + args.aux_weight * policy.auxiliary_loss(model, train.targets[ix.flatten()])
            if not torch.isfinite(objective):
                raise FloatingPointError(f"Non-finite objective at step {step}")
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append(objective.item())
    checkpoint = torch.load(args.output/"p2p_bc.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["network"], strict=True)
    results = {name: replay(model, ds) for name, ds in data.items()}
    if results["train" if args.overfit else "single_front_9"] != checkpoint["selection"]:
        raise ValueError("Checkpoint reload changed validation")
    summary = {"step": checkpoint["step"], "sets": results, "seconds": time.monotonic()-started,
               "peak_gpu_bytes": torch.cuda.max_memory_allocated()}
    (args.output/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--evaluate-every", type=int, default=150)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--aux-weight", type=float, default=.1)
    parser.add_argument("--overfit", type=int, default=0)
    main(parser.parse_args())
