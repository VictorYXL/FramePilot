"""Adapt the official P2P weights, retaining its visual, temporal and action networks."""

from collections import deque
import math
import time

import torch
from torch import nn
from torch.nn import functional as F

import train_bc
from elefant.data.action_mapping import StructuredAction, MOUSE_X_BIN_CENTERS, MOUSE_Y_BIN_CENTERS
from temporal_action_bc import image_tensor

FORMAT = "p2p-pretrained-bc/1"
SIZE = train_bc.bc_data.WINDOW_SIZE


class FullFrameTokenizer(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        self.pretrained = pretrained
        self.time_embedding = nn.Linear(1, pretrained.embed_dim)
        nn.init.zeros_(self.time_embedding.weight)
        nn.init.zeros_(self.time_embedding.bias)
        self.elapsed = None
        self.last_features = None

    def get_n_img_tokens(self):
        return self.pretrained.get_n_img_tokens()

    def forward(self, image):
        b, t, c, h, w = image.shape
        features = self.pretrained.efficientnet_preprocess(image.reshape(b*t, c, h, w))
        self.last_features = features
        pooled = F.adaptive_avg_pool2d(features, (self.pretrained.n_sections, self.pretrained.n_sections))
        tokens = self.pretrained.mlp(pooled.flatten(1)).reshape(b, t, self.get_n_img_tokens(), -1)
        if self.elapsed is None or self.elapsed.shape != (b, t):
            raise ValueError("Missing causal frame intervals")
        return tokens + self.time_embedding(torch.log1p(self.elapsed[..., None])).unsqueeze(2)


def build_model():
    model = train_bc.prepare_model()
    tokenizer = FullFrameTokenizer(model.image_tokenizer)
    model.image_tokenizer = tokenizer
    model.bc_transformer.image_tokenizer = tokenizer
    width = model.config.policy_model.action_decoder.embed_dim
    model.mouse_residual_x = nn.Linear(width, model.n_mouse_x_bins)
    model.mouse_residual_y = nn.Linear(width, model.n_mouse_y_bins)
    for head in (model.mouse_residual_x, model.mouse_residual_y):
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
    model.location_aux = nn.Conv2d(112, 3, 1)
    model = model.cuda().float().eval()
    model.requires_grad_(True)
    # These channels have no supervision in this dataset; retain their original weights.
    model.keyboard_out_logits.requires_grad_(False)
    model.key_action_embedding.requires_grad_(False)
    model.mouse_button_embedding.requires_grad_(False)
    return model


def structured(model, mouse, fire):
    b, t, _ = mouse.shape
    keys = torch.zeros(b, t, model.n_keyboard_actions, device=mouse.device, dtype=torch.long)
    buttons = torch.zeros(b, t, model.n_mouse_button_actions, device=mouse.device, dtype=torch.long)
    buttons[..., 0] = fire.long()
    x = torch.bucketize(mouse[..., 0].contiguous(), model.action_mapping._mouse_delta_x_edges.to(mouse.device))
    y = torch.bucketize(mouse[..., 1].contiguous(), model.action_mapping._mouse_delta_y_edges.to(mouse.device))
    return StructuredAction(keys, buttons, x[..., None], y[..., None])


def embeddings(model, actions, known):
    embedded = model.action_in_to_tokens(actions)
    mask = torch.zeros(embedded.shape[:-1], device=embedded.device)
    k = model.n_keyboard_actions
    m = k + model.n_mouse_button_actions
    mask[..., k] = known[..., 0]
    mask[..., m:m+2] = known[..., 1:]
    return embedded * mask[..., None]


def logits(model, features):
    k, m = model.n_keyboard_actions, model.n_keyboard_actions + model.n_mouse_button_actions
    f = features.float()
    return (model.mouse_button_out_logits(f[..., k, :])[..., :2],
            model.mouse_delta_x_out_logits(f[..., m, :]), model.mouse_delta_y_out_logits(f[..., m+1, :]),
            model.mouse_residual_x(f[..., m, :]), model.mouse_residual_y(f[..., m+1, :]))


def forward(model, images, mouse, fire, known, dt, decoder_known=None):
    actions = structured(model, mouse, fire)
    model.image_tokenizer.elapsed = dt
    text = torch.zeros(*images.shape[:2], 1, model._get_text_embedding_dim(), device=images.device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        features, context, *_ = model.bc_transformer(model._normalize_frames(images), embeddings(model, actions, known), text)
        if decoder_known is not None:
            features = model.bc_transformer.action_decoder(context, embeddings(model, actions, decoder_known))
    return logits(model, features), context


def within_bin(edges, centers, residual, bins):
    edges = edges.to(residual.device).float()
    centers = torch.tensor(centers, device=residual.device, dtype=torch.float32)
    low = torch.cat((edges.new_tensor([-32767]), edges))
    high = torch.cat((edges, edges.new_tensor([32767])))
    fraction = ((centers-low)/(high-low)).clamp(1e-6, 1-1e-6)
    delta = residual.gather(-1, bins[..., None]).squeeze(-1)
    value = low[bins] + (high[bins]-low[bins]) * torch.sigmoid(torch.logit(fraction[bins]) + delta)
    value = value.clamp(min=low[bins], max=high[bins])
    return torch.where(centers[bins] == 0, torch.zeros_like(value), value)


def mouse_values(model, outputs, bins=None):
    bx, by = (outputs[1].argmax(-1), outputs[2].argmax(-1)) if bins is None else bins
    return torch.stack((within_bin(model.action_mapping._mouse_delta_x_edges, MOUSE_X_BIN_CENTERS, outputs[3], bx),
                        within_bin(model.action_mapping._mouse_delta_y_edges, MOUSE_Y_BIN_CENTERS, outputs[4], by)), -1)


def bc_loss(model, outputs, mouse, fire):
    actions = structured(model, mouse, fire)
    targets = (fire.long(), actions.mouse_delta_x[..., 0], actions.mouse_delta_y[..., 0])
    ce = []
    for i, (output, target) in enumerate(zip(outputs, targets)):
        per_item = F.cross_entropy(output.flatten(0, -2), target.flatten(), reduction="none")
        weight = torch.ones_like(per_item) if i == 0 else torch.where(mouse[..., i-1].flatten() != 0, 3., 1.)
        ce.append((per_item * weight).sum() / weight.sum() / math.log(output.shape[-1]))
    continuous = mouse_values(model, outputs, targets[1:])
    active = mouse != 0
    regression = (F.smooth_l1_loss(torch.asinh(continuous[active]/10), torch.asinh(mouse[active]/10))
                  if active.any() else continuous.sum()*0)
    return sum(ce) / 3 + .3 * regression


def auxiliary_loss(model, targets):
    output = model.location_aux(model.image_tokenizer.last_features.float())
    known = targets >= 0
    if not known.any():
        return output.sum()*0
    output, targets = output[known], targets[known]
    h, w = output.shape[-2:]
    xy = torch.stack(((targets % 96 + .5) / 96 * w, (targets // 96 + .5) / 54 * h), -1)
    ij = xy.floor().long()
    n = torch.arange(len(targets), device=targets.device)
    return (F.cross_entropy(output[:, 0].flatten(1), ij[:, 1]*w+ij[:, 0]) +
            F.smooth_l1_loss(output[n, 1:, ij[:, 1], ij[:, 0]], xy-ij-.5))


@torch.no_grad()
def predict_last(model, images, mouse, fire, known, dt):
    _, context = forward(model, images, mouse, fire, known, dt)
    context = context[:, -1:]
    current_mouse = torch.zeros_like(mouse[:, -1:])
    current_fire = torch.zeros_like(fire[:, -1:])
    current_known = torch.ones_like(known[:, -1:])

    def decode():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            features = model.bc_transformer.action_decoder(context, embeddings(model, structured(model, current_mouse, current_fire), current_known))
        return logits(model, features)

    out = decode()
    current_fire = out[0].argmax(-1)
    out = decode()
    current_mouse[..., 0] = mouse_values(model, out)[..., 0].round()
    out = decode()
    current_mouse[..., 1] = mouse_values(model, out)[..., 1].round()
    return current_mouse[:, 0], current_fire[:, 0], out[0][:, 0].softmax(-1)[:, 1]


def load_model(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["format"] != FORMAT or state["base_sha256"] != train_bc.runtime.CHECKPOINT_SHA256:
        raise ValueError("Incompatible pretrained P2P BC checkpoint")
    model = build_model()
    model.load_state_dict(state["network"], strict=True)
    model.requires_grad_(False)
    return model.eval(), state


class P2PPolicy:
    def __init__(self, path):
        torch.set_num_threads(4)
        self.model, state = load_model(path)
        self.interval = state["interval_s"]
        self.past = deque([(0, 0, 0, False)] * (SIZE-1), maxlen=SIZE-1)

    def preprocess(self, image):
        return image_tensor(image), time.perf_counter()

    @torch.inference_mode()
    def predict(self, history):
        from actions import ActionStep

        images = torch.stack([x[0] for x in history])[None].cuda()
        stamps = [x[1] for x in history]
        dt = torch.tensor([[0., *[b-a for a,b in zip(stamps, stamps[1:])]]], device="cuda")
        actions = [*self.past, (0, 0, 0, False)]
        mouse = torch.tensor([[[r[0],r[1]] for r in actions]], device="cuda", dtype=torch.float32)
        fire = torch.tensor([[r[2] for r in actions]], device="cuda")
        known = torch.tensor([[[float(r[3])]*3 for r in actions]], device="cuda")
        predicted, button, probability = predict_last(self.model, images, mouse, fire, known, dt)
        dx, dy = predicted[0].int().tolist()
        down = bool(button[0])
        self.past.append((dx, dy, int(down), True))
        return (ActionStep(50_000, ("LB",) if down else (), dx, dy),), {
            "dx": dx, "dy": dy, "fire": down, "fire_probability": probability[0].item()}
