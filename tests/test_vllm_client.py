import json
import sys
import unittest
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gamescaling_policy import parse_action
from llm_client.vllm_client import RANGE_PROMPT, VLLMClient


ACTION = "<|action_start|>-4 2 0 ; ; LB ; LB ; ; ;<|action_end|>"


class ReasoningClientTests(unittest.TestCase):
    def test_request_and_history_preserve_actions_without_reasoning(self):
        requests = []

        def respond(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "Aim at the target.</think>" + ACTION},
                             "finish_reason": "stop"}],
                "usage": {"completion_tokens": 40}})

        with httpx.Client(base_url="http://local/", transport=httpx.MockTransport(respond)) as http:
            client = VLLMClient(http, prompt=RANGE_PROMPT, history_len=5,
                                reasoning=True, temperature=1, max_tokens=2048)
            for i in range(7):
                reply = client.predict(f"frame-{i}".encode())
                self.assertEqual(parse_action(reply)["held_keys"][1], ["LB"])
            body = requests[-1]
            self.assertEqual(body["messages"][-1], {"role": "assistant", "content": "<think>"})
            past = body["messages"][1:-2]
            self.assertEqual(len(past), 10)
            self.assertTrue(all(m["content"] == ACTION for m in past if m["role"] == "assistant"))
            self.assertEqual(body["max_tokens"], 2048)
            self.assertTrue(body["continue_final_message"])
            self.assertEqual(client.last_metadata["usage"]["completion_tokens"], 40)
            client.discard_last_prediction()
            self.assertEqual(len(client.history), 5)
            self.assertEqual(client.history[0][0], requests[1]["messages"][-2])
            client.reset()
            self.assertEqual(len(client.history), 0)

    def test_truncated_reasoning_cannot_execute_an_action_mentioned_inside_it(self):
        def respond(request):
            return httpx.Response(200, json={"choices": [{
                "message": {"content": "Perhaps try " + ACTION}, "finish_reason": "length"}]})

        with httpx.Client(base_url="http://local/", transport=httpx.MockTransport(respond)) as http:
            client = VLLMClient(http, history_len=5, reasoning=True, max_tokens=2048)
            with self.assertRaisesRegex(ValueError, "Incomplete thinking"):
                parse_action(client.predict(b"frame"))
            self.assertEqual(len(client.history), 0)

    def test_action_in_thinking_is_not_the_final_action(self):
        final = "<|action_start|>0 0 0 ; W ; ; ; ; ;<|action_end|>"
        parsed = parse_action("<think>Consider " + ACTION + "</think>" + final)
        self.assertEqual(parsed["held_keys"][0], ["W"])
