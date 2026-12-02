"""Fit two offline BC heads: validation-selected policy and training-fit diagnostic."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import train_match_bc as bc


@torch.no_grad()
def visual_features(model, images, cursor):
    b, t = images.shape[:2]
    rgb = images.flatten(0, 1).float() / 255
    small = F.avg_pool2d(rgb, 12).reshape(b, t, -1)
    diff = torch.diff(small, dim=1, prepend=small[:, :1])
    return torch.cat((bc.context(model, images), small, diff, cursor), dim=-1)


def network(width, outputs):
    return nn.Sequential(nn.Linear(width, 768), nn.LayerNorm(768), nn.GELU(),
                         nn.Linear(768, 512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512, outputs))


@torch.no_grad()
def replay_window(model, policy, checkpoint, images, cursor):
    features = visual_features(model, images, cursor)
    standardized = ((features - checkpoint["mean"]) / checkpoint["std"]).clamp(-8, 8)
    pred = policy(standardized)
    size = 3 * len(checkpoint["channels"])
    actions = pred[..., :size] > checkpoint["threshold"]
    motion = pred[..., size:].sinh() * pred.new_tensor([10, 10, 1, 1])
    return actions, motion


def load_sets(root, manifest):
    model = bc.train_bc.prepare_model().eval().requires_grad_(False)
    sets = {k: [] for k in ("train", "validation", "external")}
    for r in manifest["shards"]:
        with np.load(root / r["file"]) as a:
            images = torch.from_numpy(a["images"]).view(-1, 8, 192, 192, 3).permute(0, 1, 4, 2, 3)
            cursor = torch.from_numpy(a["cursor"]).view(-1, 8, 3)
            x = torch.cat([visual_features(model, im.cuda(), cur.cuda()).flatten(0, 1).cpu()
                           for im, cur in zip(images.split(4), cursor.split(4))])
            y = torch.from_numpy(np.concatenate([a[k] for k in ("held", "press", "release")], axis=1)).float()
            mask = torch.ones_like(y)
            mask[:, :a["known"].shape[1]] = torch.from_numpy(a["known"])
            motion = torch.asinh(torch.from_numpy(a["motion"]) / torch.tensor([10, 10, 1, 1]))
            sets[r["split"]].append((x, y, mask, motion))
    return {k: bc.stack(v) for k, v in sets.items()}


@torch.no_grad()
def thresholds(scores, y, mask):
    cuts = scores.new_full((y.shape[1],), torch.finfo(scores.dtype).max)
    for i in range(y.shape[1]):
        valid = mask[:, i].bool()
        if y[valid, i].any():
            cuts[i] = torch.quantile(scores[valid, i], 1 - y[valid, i].mean())
    return cuts


def score(metrics):
    return sum(metrics[k]["f1"] for k in ("wasd", "press", "fire_press")) / 3


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((args.data / "manifest.json").read_bytes())
    assert manifest["format"] == "match-bc/1" and manifest["window"] == 8
    channels = manifest["channels"]
    sets = load_sets(args.data, manifest)
    x, y, mask, motion = sets["train"]
    std, mean = torch.std_mean(x, dim=0)
    std = std.clamp_min(.02)
    for features, *_ in sets.values():
        features.sub_(mean).div_(std).clamp_(-8, 8)
    torch.manual_seed(42)
    net = network(x.shape[1], y.shape[1]+4).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.0005)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=.00004)
    pos = ((mask*(1-y)).sum(0)/(mask*y).sum(0).clamp_min(1)).clamp(1,32)
    best = {"validation": -1., "training_fit": -1.}
    hist = []
    for step in range(1, args.steps+1):
        idx = torch.randint(len(x), (256,), device="cuda")
        loss = bc.loss(net(x[idx]), y[idx], mask[idx], motion[idx], pos)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 250 and step != args.steps:
            continue
        with torch.no_grad():
            cuts = thresholds(net(x)[:, :y.shape[1]], y, mask)
            row = {"step": step}
            for name, split in (("validation","validation"), ("training_fit","train")):
                s = score(bc.evaluate(net, sets[split], pos, channels, cuts))
                row[name] = s
                if s > best[name]:
                    best[name] = s
                    torch.save(dict(format="match-visual/1", network=net.state_dict(),
                                    step=step, mean=mean, std=std, channels=channels,
                                    threshold=cuts, window=8, step_us=manifest["step_us"],
                                    base_sha256=bc.train_bc.runtime.CHECKPOINT_SHA256), args.output / (name+".pt"))
            hist.append(row)
            if step % 1000 == 0:
                print(row, flush=True)
    report = {"curve": hist, "selection": "mean F1 of wasd, press and fire_press", "candidates": {}}
    for name in best:
        cp = torch.load(args.output / (name+".pt"), weights_only=True)
        net.load_state_dict(cp["network"])
        report["candidates"][name] = {"step": cp["step"], "sets": {
            k: bc.evaluate(net, v, pos, channels, cp["threshold"]) for k,v in sets.items()}}
    (args.output/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=6000)
    run(parser.parse_args())
