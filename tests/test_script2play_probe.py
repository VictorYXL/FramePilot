import io
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from script2play_probe import build_request, encode_image, parse_action, system_prompt
from script2play_live import action_chunk


class Script2PlayProbeTests(unittest.TestCase):
    def test_native_mouse_units_and_four_step_keys(self):
        action = parse_action("-20 10 0 ; LB ; LB W ; ;")
        self.assertEqual(action["mouse_units"], [-20, 10])
        self.assertEqual(action["reference_turn_degrees"], [-3., 1.5])
        self.assertEqual(action["held_keys"], [["LB"], ["LB", "W"], [], []])
        self.assertEqual(parse_action("<|action_start|>0 0 0 ; ; ; ;<|action_end|>")["mouse_units"], [0, 0])

    def test_rejects_bad_outputs_instead_of_fabricating_idle(self):
        for raw in ("", "I should fire", "0 0 0 ; ; ; ; ; ;", "1.5 0 0 ; ; ; ;",
                    "0 0 0 ; unsupported ; ; ;", "0 0 0 ; W A S D LB ; ; ;"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_action(raw)

    def test_request_has_no_history_or_forced_action_prefill(self):
        body = build_request(b"jpeg", system_prompt("Roblox doom", "shoot the enemies"), [100, 200], 2)
        self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])
        self.assertEqual([x["type"] for x in body["messages"][1]["content"]], ["image_url"])
        self.assertEqual(body["stop_token_ids"], [100, 200])
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertTrue(body["messages"][0]["content"].endswith("Shoot the enemies."))

    def test_image_preserves_aspect_ratio_at_reference_width(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "frame.png"
            Image.new("RGB", (1920, 1080), "white").save(path)
            with Image.open(io.BytesIO(encode_image(path))) as frame:
                self.assertEqual(frame.size, (832, 468))

    def test_live_action_converts_units_and_spreads_motion_over_four_steps(self):
        action = parse_action("10 -10 0 ; LB ; ; ;")
        chunk = action_chunk(action)
        self.assertEqual(len(chunk), 4)
        self.assertEqual([step.dx for step in chunk], [7, 7, 7, 7])
        self.assertEqual([step.dy for step in chunk], [-7, -7, -7, -7])
        self.assertEqual(chunk[0].held_keys, ("LB",))
        self.assertTrue(all(step.duration_us == 50_000 for step in chunk))

    def test_live_action_caps_each_mouse_report(self):
        action = parse_action("1000 -1000 0 ; ; ; ;")
        chunk = action_chunk(action)
        self.assertTrue(all(abs(step.dx) <= 127 and abs(step.dy) <= 127 for step in chunk))
        self.assertEqual(sum(step.dx for step in chunk), 508)
        self.assertEqual(sum(step.dy for step in chunk), -508)
