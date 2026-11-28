import io
import json
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

if sys.platform != "win32":
    raise unittest.SkipTest("Windows live runner")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from PIL import Image
from actions import ActionStep
import live


class PicoOnlyTests(unittest.TestCase):
    def test_execution_requires_explicit_port_before_opening_hardware(self):
        with patch.object(sys, "argv", ["live.py", "--window", "test", "--execute"]), \
                patch.object(live.PicoExecutor, "open") as pico, redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as exc:
                live.main()
            self.assertEqual(exc.exception.code, 2)
            pico.assert_not_called()

    def test_preview_does_not_open_pico(self):
        with patch.object(sys, "argv", ["live.py", "--window", "test"]), ExitStack() as stack:
            stack.enter_context(patch.object(live, "thread_dpi", return_value=True))
            stack.enter_context(patch.object(live, "find", return_value=123))
            client = stack.enter_context(patch.object(live, "open_client"))
            client.return_value.__enter__.return_value.configuration.return_value = {}
            client.return_value.__enter__.return_value.last_metadata = {}
            capture = stack.enter_context(patch.object(live, "window_frames"))
            capture.return_value.__enter__.return_value = lambda: Image.new("RGB", (16, 16))
            policy = stack.enter_context(patch.object(live, "GameScalingPolicy"))
            policy.return_value.act.return_value = (ActionStep(1),)
            policy.return_value.last_raw = "prediction"
            pico = stack.enter_context(patch.object(live.PicoExecutor, "open"))
            with redirect_stdout(io.StringIO()):
                live.main()
            pico.assert_not_called()

    def test_serial_open_failure_aborts_before_inference(self):
        argv = ["live.py", "--window", "test", "--execute", "--port", "COM4",
                "--practice-range", "--ready-key"]
        with patch.object(sys, "argv", argv), ExitStack() as stack:
            for name in ("thread_dpi", "find", "check_input_integrity", "open_client", "window_frames"):
                stack.enter_context(patch.object(live, name))
            policy = stack.enter_context(patch.object(live, "GameScalingPolicy"))
            stack.enter_context(patch.object(live.PicoExecutor, "open", side_effect=OSError("port unavailable")))
            with self.assertRaisesRegex(OSError, "port unavailable"):
                live.main()
            policy.return_value.act.assert_not_called()


class DurationTests(unittest.TestCase):
    def run_live(self, inference_seconds, execution_seconds):
        clock = [0.]
        actions = []
        policy = Mock(last_raw="prediction")

        def act(*args):
            clock[0] += inference_seconds
            return (ActionStep(200_000, ("W",)),)

        def execute(chunk, guard):
            guard()
            actions.append(chunk)
            clock[0] += execution_seconds
            guard()

        def ready(*args):
            clock[0] = 1000.

        policy.act.side_effect = act
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            output = Path(temp) / "record"
            argv = ["live.py", "--window", "test", "--execute", "--practice-range",
                    "--ready-key", "--port", "COM4", "--duration", "30", "--record-dir", str(output)]
            stack.enter_context(patch.object(sys, "argv", argv))
            stack.enter_context(patch.object(live.time, "monotonic", side_effect=lambda: clock[0]))
            for name, value in (("thread_dpi", True), ("find", 123), ("foreground", 123),
                                ("key_state", 0), ("check_input_integrity", None)):
                stack.enter_context(patch.object(live, name, return_value=value))
            stack.enter_context(patch.object(live, "Thread"))
            stack.enter_context(patch.object(live, "wait_for_range_start", side_effect=ready))
            stack.enter_context(patch.object(live, "GameScalingPolicy", return_value=policy))
            pico = stack.enter_context(patch.object(live.PicoExecutor, "open"))
            pico.return_value.__enter__.return_value.execute.side_effect = execute
            client = stack.enter_context(patch.object(live, "open_client"))
            client.return_value.__enter__.return_value.configuration.return_value = {}
            client.return_value.__enter__.return_value.last_metadata = {}
            capture = stack.enter_context(patch.object(live, "window_frames"))
            capture.return_value.__enter__.return_value = lambda: Image.new("RGB", (16, 16))
            with redirect_stdout(io.StringIO()):
                live.main()
            pico.assert_called_once()
            rows = [json.loads(line) for line in (output / "trace.jsonl").read_text().splitlines()]
            self.assertTrue((output / "final.jpg").is_file())
            return rows, actions, clock[0]

    def test_late_prediction_is_recorded_but_never_executed(self):
        rows, actions, _ = self.run_live(31, 0)
        self.assertEqual(actions, [])
        self.assertEqual(len(rows), 1)
        self.assertFalse(rows[0]["executed"])
        self.assertFalse(rows[0]["execution_interrupted"])
        self.assertIn("Duration reached", rows[0]["stop_reason"])

    def test_deadline_interrupts_chunk_without_reporting_completion(self):
        rows, actions, _ = self.run_live(29, 2)
        self.assertEqual(len(actions), 1)
        self.assertFalse(rows[0]["executed"])
        self.assertTrue(rows[0]["execution_interrupted"])

    def test_duration_starts_after_ready_and_includes_inference(self):
        rows, actions, end = self.run_live(2, 1)
        self.assertEqual(end, 1030)
        self.assertEqual(len(rows), 10)
        self.assertEqual(len(actions), 10)
        self.assertTrue(all(row["executed"] for row in rows[:-1]))
