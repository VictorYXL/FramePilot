"""Correct premature termination labels in recorded trajectories. Training only."""

import json
import numpy as np
from train_va12_context import WIN, data, pack_feedback


def extend(imgs, labels, folds):
    def add(im, seq, fold="train"):
        imgs.append(im)
        labels.append(seq)
        folds.append(fold)

    # Augment delayed feedback across changing backgrounds and multiple sampling phases.
    for fold, start, opened, after, end in data():
        for p, c in [(end, start), (end, end), (start, end)]:
            add(pack_feedback(["B"], p, c), "-cb", fold)
        add(pack_feedback(["B"], end, opened), "cb", fold)
        add(pack_feedback(["B", "click"], opened, after), "b", fold)
        add(pack_feedback(["click"], opened, after), "b", fold)
    # Reviewed input sequences. The two failed starts at 155733 #2 and #4
    # terminate before the transition is visible. Do not imitate that terminal decision.
    sessions = {
        "20261219_154554_483823": ["b-cb."] * 3,
        "20261219_155733_153078": [
            "b-cb.",
            "b-",
            "cb.",
            "b-",
            "cbbbb.",
            "b-cb.",
            "b-cb.",
            "b-cb..",
        ],
    }
    suffix = {"b": "bcb", "-": "-cb", "c": "cb", ".": ""}
    for folder, seqs in sessions.items():
        root = WIN / folder
        tasks = json.loads((root / "result.json").read_text())["tasks"]
        assert len(tasks) == len(seqs)
        for task, seq in zip(tasks, seqs):
            frames = np.load(root / task["input_trace"])
            assert len(seq) == len(frames) == len(task["plans"])
            for im, k, plan in zip(frames, seq, task["plans"]):
                label = "b" if k == "b" and "click" in plan["executed"] else suffix[k]
                for _ in range(10 if k == "-" else 4):
                    add(im, label)
    # Vary exposure and inter-frame contrast independently so that delayed
    # transitions transfer across light and dark scenes.
    import os

    if os.getenv("EXPOSURE") == "1":
        rng = np.random.default_rng(72)
        for im, seq, fold in list(zip(imgs, labels, folds)):
            if fold != "train" or rng.random() > (
                0.85 if seq.startswith("-") else 0.17
            ):
                continue
            sample = im.copy()
            rgb = im[72:, 128:].astype(float)
            rgb = rgb * rng.uniform(0.65, 1.55) + rng.uniform(-12, 46, size=(1, 1, 3))
            sample[72:, 128:] = np.clip(rgb, 0, 255)
            sample[72:, :128] = np.clip(im[72:, :128] * rng.uniform(0.5, 1.6), 0, 255)
            add(sample, seq)

    if os.getenv("TERMINAL") == "1":
        # Reviewed corrections only. Keep the other three sessions out of training.
        for session, index, step, target in [
            ("20261219_171332_759044", 1, 1, "b"),
            ("20261219_171332_759044", 3, 1, "b"),
            ("20261219_171454_677523", 7, 4, ""),
            ("20261219_171454_677523", 8, 2, "-"),
            ("20261219_171454_677523", 8, 3, ""),
        ]:
            root = WIN / session
            task = json.loads((root / "result.json").read_text())["tasks"][index - 1]
            frame = np.load(root / task["input_trace"])[step]
            for _ in range(8):
                add(frame, target)
