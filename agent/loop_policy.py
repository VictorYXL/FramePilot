"""OpenP2P sliding-window policy and action decoding for the first single-buy pilot."""

from .memory import Memory, encode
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
        self.memory = None
        checkpoint = Path(path) / "memory.pt"
        if checkpoint.is_file():
            self.memory = Memory()
            self.memory.load_state_dict(
                torch.load(checkpoint, map_location="cpu", weights_only=True)
            )
            self.memory.cuda().eval()
        self.reset()
        self.predict([np.zeros((144, 256, 3), np.uint8)] * 4, [1, 2, 2, 0, 0, 0, 0])

        self.reset()

    def reset(self):
        self.hidden = None

    @torch.inference_mode()
    def predict(self, frames, goal):
        with torch.jit.optimized_execution(False):
            x = torch.from_numpy(np.stack(frames))[None].cuda()
            z = self.net(x, torch.tensor([goal], device="cuda"))
            if self.memory is not None:
                logits, self.hidden = self.memory(encode(x, z)[:, None], self.hidden)
                z = torch.cat([logits[:, 0].softmax(-1), z[:, :, 6:]], dim=-1)
            z = z[0].cpu().numpy()
        if (
            z.shape != (10, 8)
            or not np.isfinite(z).all()
            or not ((0 <= z) & (z <= 1)).all()
        ):
            raise ValueError("无效动作序列")
        return z.round(5).tolist()


class ActionDecoder:
    """Translate each prediction directly. No confidence, sequence or retry policy."""

    def __init__(self, device, log):
        self.device = device
        self.events = log.setdefault("events", [])
        self.started = monotonic()

    def __call__(self, row, stamp, gen):
        label = LABELS[int(np.argmax(row[:6]))]
        if label == "wait":
            return False
        event = dict(op=label, generation=gen, elapsed=monotonic() - self.started)
        if label == "aim":
            x, y = row[6:]
            if self.device.move(x, y):
                return False
            event.update(op="move", x=x, y=y)
        elif label != "done":
            self.device.tap("LB" if label == "click" else "B")
        self.events.append(event)
        return label == "done"
