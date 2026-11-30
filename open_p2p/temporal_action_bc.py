"""Full-frame, learned temporal action policy; no target-to-action controller."""

from collections import deque
import math
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

KEYS = (*tuple("WASDRQECXFB"), "Space", "Shift", "Ctrl", "one", "two", "three", "four", "LB", "RB", "MB")
FORMAT = "temporal-action-bc/2"
HISTORY = 8
IMAGE_SIZE = (384, 216)


def image_tensor(image):
    return torch.from_numpy(np.array(image.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.HAMMING))).permute(2, 0, 1)


class ActionNetwork(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 5, padding=2), nn.ReLU(),
            nn.Conv2d(32, 24, 5, padding=2), nn.ReLU())
        self.spatial = nn.Conv2d(24, 16, 1)
        self.log_temperature = nn.Parameter(torch.tensor(math.log(10.)))
        self.visual = nn.Sequential(nn.Linear(16 * 3 + 24 * 6 * 10, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.temporal = nn.GRUCell(hidden + 2 + len(KEYS) * 2 + 2, hidden)
        self.direction = nn.Linear(hidden, 6)
        self.magnitude = nn.Linear(hidden, 2)
        self.keys = nn.Linear(hidden, len(KEYS))
        self.hidden = hidden

    def encode(self, images, return_spatial=False):
        features = self.encoder(images.float() / 255)
        spatial = self.spatial(features).flatten(2)
        weights = (spatial * self.log_temperature.clamp(max=6).exp()).softmax(-1)
        h, w = features.shape[-2:]
        y, x = torch.meshgrid(torch.linspace(-1, 1, h, device=images.device),
                              torch.linspace(-1, 1, w, device=images.device), indexing="ij")
        points = torch.stack((weights @ x.flatten(), weights @ y.flatten(), spatial.amax(-1)), -1)
        context = F.adaptive_avg_pool2d(features, (6, 10)).flatten(1)
        visual = self.visual(torch.cat((points.flatten(1), context), -1))
        return (visual, spatial[:, 0]) if return_spatial else visual

    def step(self, visual, previous, dt, valid, state=None):
        inp = torch.cat((visual, previous, torch.log1p(dt[:, None]), valid[:, None]), -1)
        state = self.temporal(inp, state)
        return (self.direction(state).reshape(-1, 2, 3),
                F.softplus(self.magnitude(state)), self.keys(state)), state

    def sequence(self, visual, previous, dt, valid):
        state, outputs = None, []
        for i in range(visual.shape[1]):
            result, state = self.step(visual[:, i], previous[:, i], dt[:, i], valid[:, i], state)
            outputs.append(result)
        return tuple(torch.stack([v[j] for v in outputs], 1) for j in range(3))


def encode_action(mouse, keys, known):
    return torch.cat((torch.asinh(mouse / 10) / 4, keys * known, known), -1)


def decode(outputs, enabled):
    direction, magnitude, keys = outputs
    sign = direction.argmax(-1) - 1
    # The bound is the signed HID protocol limit, not a game-specific move gate.
    mouse = sign * torch.expm1(magnitude.clamp(max=math.log1p(32767))).round()
    pressed = (keys >= 0).float() * enabled
    return mouse, pressed


def loss(outputs, mouse, keys, known, direction_weights):
    direction, magnitude, key_logits = outputs
    target = mouse.sign().long() + 1
    axes = [F.cross_entropy(direction[..., j, :].flatten(0, -2), target[..., j].flatten(),
                            weight=direction_weights[j]) for j in range(2)]
    active = mouse != 0
    mag = F.smooth_l1_loss(magnitude[active], torch.log1p(mouse.abs())[active]) if active.any() else magnitude.sum() * 0
    key_loss = (F.binary_cross_entropy_with_logits(key_logits, keys, reduction="none") * known).sum() / known.sum().clamp_min(1)
    return (sum(axes) / 2 + mag + key_loss) / 3


class TemporalPolicy:
    def __init__(self, path):
        torch.set_num_threads(4)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["format"] != FORMAT or checkpoint["keys"] != list(KEYS):
            raise ValueError("Incompatible temporal action checkpoint")
        self.net = ActionNetwork(checkpoint["hidden"]).cuda().eval()
        self.net.load_state_dict(checkpoint["network"], strict=True)
        self.enabled = torch.tensor(checkpoint["enabled"], device="cuda", dtype=torch.float32)
        self.interval = checkpoint["interval_s"]
        self.duration_us = checkpoint["duration_us"]
        if self.enabled.shape != (len(KEYS),) or not torch.all((self.enabled == 0) | (self.enabled == 1)):
            raise ValueError("Invalid supported-action mask")
        if not math.isfinite(self.interval) or self.interval <= 0 or self.duration_us <= 0:
            raise ValueError("Invalid action timing")
        self.frames = deque(maxlen=HISTORY)
        self.previous = torch.zeros(2 + 2 * len(KEYS), device="cuda")
        self.last_time = None

    @torch.inference_mode()
    def predict(self, history):
        from actions import ActionStep

        now = time.perf_counter()
        dt = 0 if self.last_time is None else now - self.last_time
        visual = self.net.encode(image_tensor(history[-1])[None].cuda())[0]
        self.frames.append((visual, self.previous, dt, float(self.last_time is not None)))
        features = torch.stack([x[0] for x in self.frames])[None]
        previous = torch.stack([x[1] for x in self.frames])[None]
        elapsed = torch.tensor([[x[2] for x in self.frames]], device="cuda")
        valid = torch.tensor([[x[3] for x in self.frames]], device="cuda")
        outputs = tuple(x[:, -1] for x in self.net.sequence(features, previous, elapsed, valid))
        mouse, keys = decode(outputs, self.enabled)
        self.previous = encode_action(mouse, keys, self.enabled[None])[0]
        self.last_time = now
        dx, dy = mouse[0].int().tolist()
        held = tuple(k for k, down in zip(KEYS, keys[0].tolist()) if down)
        return (ActionStep(self.duration_us, held, dx, dy),), {
            "dx": dx, "dy": dy, "fire": "LB" in held,
            "held_keys": held, "elapsed_s": dt,
            "fire_probability": outputs[2][0, KEYS.index("LB")].sigmoid().item()}
