"""OpenP2P sliding-window policy and action decoding for the first single-buy pilot."""

import numpy as np
import torch
from pathlib import Path
from time import monotonic

LABELS = ("open", "aim", "click", "close", "done", "wait")


class Policy:
    def __init__(self, path):
        self.net = torch.jit.load(
            str(Path(path) / "policy.pt"), map_location="cuda"
        ).eval()
        self.predict([np.zeros((144, 256, 3), np.uint8)] * 4, [1, 2, 2, 0, 0, 0, 0])

    @torch.inference_mode()
    def predict(self, frames, goal):
        with torch.jit.optimized_execution(False):
            x = torch.from_numpy(np.stack(frames))[None].cuda()
            z = self.net(x, torch.tensor([goal], device="cuda"))[0].cpu().numpy()
        if (
            z.shape != (10, 8)
            or not np.isfinite(z).all()
            or not ((0 <= z) & (z <= 1)).all()
        ):
            raise ValueError("无效动作序列")
        return z.round(5).tolist()


class SingleBuy:
    """Bound one-shot events and reject old observations, without generating missing actions."""

    def __init__(self, device, log):
        self.device = device
        self.log = log
        self.events = log.setdefault("events", [])
        self.seen = set()
        self.last_tap = -float("inf")
        self.proposal = None
        self.last_move = -float("inf")
        self.aimed = False
        self.started = monotonic()

    def __call__(self, row, stamp, gen):
        if stamp <= self.last_tap:
            return False
        label = LABELS[int(np.argmax(row[:6]))]
        confidence = max(row[:6])
        x, y = row[6:]
        if self.proposal and (
            stamp - self.proposal[2] > 0.22
            or (self.proposal[0] != label and gen != self.proposal[1])
        ):
            self.proposal = None
        if confidence < 0.50 or label == "wait":
            return False
        if label == "done":
            if "close" in self.seen:
                self.events.append(
                    dict(op="done", generation=gen, elapsed=monotonic() - self.started)
                )
                return True
            return False
        if "close" in self.seen or label in self.seen:
            return False
        if label == "open" and (self.aimed or self.seen):
            return False
        if label in ("aim", "click"):
            if "click" in self.seen:
                return False
            if not self.device.move(x, y):
                self.last_move = monotonic()
                self.aimed = True
                self.events.append(
                    dict(
                        op="move",
                        generation=gen,
                        x=x,
                        y=y,
                        elapsed=monotonic() - self.started,
                    )
                )
                return False
            self.aimed = True
            if label == "aim" or stamp <= self.last_move:
                return False
        # Never execute a discrete action twice. Require fresh visual evidence.
        if confidence < 0.6:
            return False
        if (
            label == "close"
            and "click" not in self.seen
            and ("open" in self.seen or self.aimed)
        ):
            return False
        if self.proposal is None or self.proposal[0] != label:
            self.proposal = (label, gen, stamp)
            return False
        if self.proposal[1] == gen:
            return False
        self.device.tap("LB" if label == "click" else "B")
        self.seen.add(label)
        self.last_tap = monotonic()
        self.proposal = None
        self.events.append(
            dict(op=label, generation=gen, elapsed=self.last_tap - self.started)
        )
        return False
