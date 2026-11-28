import base64
import re
from collections import deque
from pathlib import Path

import httpx

from .base_client import BaseClient


PROMPT = """You are playing Valorant from a first-person view. Predict the next 200 ms
of keyboard and mouse input. W/A/S/D move, Space jumps, R reloads, and LB/RB are
mouse buttons. Output <|action_start|>X Y Z ; g1 ; g2 ; g3 ; g4 ; g5 ; g6<|action_end|>.
X and Y are relative mouse motion in thousandths of screen width and height;
Z is scroll notches. Each group lists keys held during one 33 ms step.
An empty group holds no keys. Output the action directly."""

RANGE_PROMPT = (Path(__file__).with_name("prompts") / "gamescaling_system.txt").read_text(
    encoding="utf-8").rstrip("\n").format(
        GAME_NAME="VALORANT",
        GAME_RULES="""You are in the single-player practice range, not a match against human players.
Practice is already active and stationary training robots have spawned.
Your objective is to aim at and shoot the training robots. The crosshair is at
the center of the screen. Move the mouse to align it with a visible robot's head,
then press LB to fire. Stop moving while firing for accuracy. Use the subsequent
screen to check the aim and correct it. Do not operate the practice console.
Mouse X and Y are relative displacement in thousandths of screen width and height.
Positive X turns right; positive Y looks down. Scroll is unavailable; set Z to 0.""",
        KEY_BINDINGS="""W/A/S/D: move; mouse X/Y: aim; LB: fire; RB: alternate fire/aim.
R: reload; Space: jump; Shift: walk; Ctrl: crouch.
one/two/three: primary weapon/sidearm/melee; four: spike.
Q/E/C/X: abilities; F: interact; B: buy.""")


class VLLMClient(BaseClient):
    def __init__(self, http: httpx.Client, model: str = "gamescaling", *,
                 prompt: str = PROMPT, history_len: int = 0, temperature: float = 0,
                 action_prefix: bool = False, reasoning: bool = False,
                 max_tokens: int | None = None):
        if reasoning and action_prefix:
            raise ValueError("Reasoning cannot be combined with a prefilled action block.")
        self.http = http
        self.model = model
        self.prompt = prompt
        self.temperature = temperature
        self.action_prefix = action_prefix
        self.reasoning = reasoning
        self.max_tokens = max_tokens if max_tokens is not None else (96 if action_prefix else 256)
        self.history = deque(maxlen=history_len)
        self.last_metadata = {}
        self._previous_history = None

    def reset(self) -> None:
        self.history.clear()
        self.last_metadata = {}
        self._previous_history = None

    def discard_last_prediction(self) -> None:
        if self._previous_history is not None:
            self.history.clear()
            self.history.extend(self._previous_history)
            self._previous_history = None

    def configuration(self) -> dict:
        return dict(model=self.model, prompt=self.prompt, history_len=self.history.maxlen,
                    temperature=self.temperature, reasoning=self.reasoning,
                    action_prefix=self.action_prefix, max_tokens=self.max_tokens)

    def predict(self, jpeg: bytes) -> str:
        prefix = "<|action_start|>" if self.action_prefix else ""
        prefill = "<think>" if self.reasoning else "<think>\n\n</think>" + ("\n" + prefix if prefix else "")
        self._previous_history = None
        uri = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
        current = {"role": "user", "content": [
            {"type": "text", "text": "current game screen"},
            {"type": "image_url", "image_url": {"url": uri}},
        ]}
        response = self.http.post(
            "chat/completions",
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": self.prompt},
                    *(message for pair in self.history for message in pair),
                    current,
                    {"role": "assistant", "content": prefill},
                ],
                "add_generation_prompt": False,
                "continue_final_message": True,
                "skip_special_tokens": False,
                "stop": ["<|action_end|>"],
                "include_stop_str_in_output": True,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            },
        )
        response.raise_for_status()
        payload = response.json()
        choice = payload["choices"][0]
        content = choice["message"]["content"]
        if not isinstance(content, str):
            raise ValueError("Expected a text completion from vLLM.")
        self.last_metadata = dict(finish_reason=choice.get("finish_reason"), usage=payload.get("usage"))
        if self.reasoning:
            if not content.lstrip().startswith("<think>"):
                content = prefill + content
        else:
            content = prefix + content
        if self.history.maxlen:
            from gamescaling_policy import parse_action

            try:
                parse_action(content)
            except ValueError:
                pass  # The policy reports this invalid reply; never insert it into history.
            else:
                tail = content.rsplit("</think>", 1)[-1]
                action = re.search(r"<\|action_start\|>[^<>]*<\|action_end\|>", tail)[0]
                self._previous_history = tuple(self.history)
                self.history.append((current, {"role": "assistant", "content": action}))
        return content