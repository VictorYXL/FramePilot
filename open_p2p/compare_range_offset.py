"""Fit an offline spatial probe and compare to deployed BC on identical histories."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import rollout_trace_bc as rt


def histories(windows):
    history = []
    previous = None
    for window in sorted(windows, key=lambda w: (w["episode_id"], w["cells"][0]["step"])):
        for cell in window["cells"]:
            key = window["path"], window["episode_id"], cell["step"]
            if previous != (key[0], key[1], key[2] - 1):
                history = []
            history = (history + [cell])[-8:]
            previous = key
            if len(history) == 8:
                yield dict(window, cells=history)


def probe():
    return nn.Sequential(nn.Conv2d(6, 24, 5, 2, 2), nn.ReLU(), nn.Conv2d(24, 32, 3, 2, 1),
                         nn.ReLU(), nn.Conv2d(32, 32, 5, padding=2), nn.ReLU(),
                         nn.Conv2d(32, 24, 5, padding=2), nn.ReLU(), nn.Conv2d(24, 1, 1))


def dataset(windows):
    frames = rt.train_trace_bc.load_frames({0: windows}, "center")
    keys = list(frames)
    index = {k: i for i, k in enumerate(keys)}
    images = torch.from_numpy(np.stack([frames[k] for k in keys])).permute(0, 3, 1, 2).to("cuda")
    traces = {p: {r["step"]: r for r in map(json.loads, (Path(p) / "trace.jsonl").read_text().splitlines())}
              for p in {w["path"] for w in windows}}
    seq, labels = [], []
    for w in windows:
        seq.append([index[w["path"], c["frame_index"]] for c in w["cells"]])
        r = traces[w["path"]][w["cells"][-1]["step"]]
        labels.append(r["crosshair_error_px"] if r["selected_target"] is not None else [np.nan, np.nan])
    return frames, images, torch.tensor(seq, device="cuda"), np.array(labels, dtype=float)


def inputs(images, seq):
    history = images[seq].float().div_(255)
    return torch.cat((history[:, -1], history[:, :-1].mean(1)), dim=1)


def main(run, output):
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42)
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["view"] == "center"
    train = list(histories(manifest["training_windows"]["single"]))
    root = rt.train_bc.runtime.DATA
    reserved, session, _ = rt.trace_bc_data.load_source_windows(root, root / "single_front_merged_with_new",
                                                               "single_front_new_2", "test_reserved")
    assert session not in {w["source_session_id"] for w in train}
    test = list(histories(reserved))
    _, images, seq, labels = dataset(train)
    valid = np.flatnonzero(((labels >= -320) & (labels < 320)).all(1))
    ids = torch.tensor(valid, device="cuda")
    targets = torch.tensor(np.floor((labels[valid] + 320) * 48 / 640), device="cuda", dtype=torch.long)
    model = probe().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    for _step in range(600):
        i = torch.randint(len(ids), (24,), device="cuda")
        logits = model(inputs(images, seq[ids[i]])).flatten(1)
        loss = F.cross_entropy(logits, targets[i, 1] * 48 + targets[i, 0])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    torch.save(model.state_dict(), output / "offset_probe.pt")
    del images, seq
    frames, images, seq, labels = dataset(test)
    policy = rt.train_bc.prepare_model()
    ck = rt.train_trace_visual.load_checkpoint(policy, run / "best_visual.pt")
    counts = Counter()
    with (output / "paired.csv").open("x", newline="") as out, torch.inference_mode():
        writer = csv.writer(out)
        writer.writerow("episode step label target_x target_y probe_x probe_y teacher_dx teacher_dy bc_dx bc_dy bc_fire_prob".split())
        for start in range(0, len(test), 8):
            batch = test[start:start + 8]
            loc = model(inputs(images, seq[start:start + len(batch)])).flatten(1).argmax(1).tolist()
            fire, _, x, y, *_ = rt.rollout_batch(policy, batch, frames, ck["threshold"], ck["move_thresholds"], True)
            for j, (w, grid) in enumerate(zip(batch, loc)):
                c = w["cells"][-1]
                target = labels[start + j]
                kind = ("unknown" if not np.isfinite(target).all() else "in_crop"
                        if ((target >= -320) & (target < 320)).all() else "aimpoint_outside")
                counts[kind] += 1
                xy = [(k + .5) * 640 / 48 - 320 for k in (grid % 48, grid // 48)]
                bc = [rt.MOUSE_X_BIN_CENTERS[x[j, -1, 0]], rt.MOUSE_Y_BIN_CENTERS[y[j, -1, 0]]]
                writer.writerow([w["episode_id"], c["step"], kind, *target, *xy, c["dx"], c["dy"], *bc, fire[j, -1].item()])
    print(json.dumps({"train_histories": len(train), "supervised": len(valid), "test": dict(counts)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.run, args.output)
