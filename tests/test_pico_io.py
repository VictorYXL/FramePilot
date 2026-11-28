import sys
import unittest
from pathlib import Path

if sys.platform != "win32":
    raise unittest.SkipTest("Windows Pico adapter")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from actions import ActionStep
from pico_io import PicoExecutor, UnsupportedPicoAction


class Protocol:
    @staticmethod
    def encode_key_down(name):
        return f"down:{name}".encode()

    @staticmethod
    def encode_key_up(name):
        return f"up:{name}".encode()

    @staticmethod
    def encode_mouse_move(dx, dy):
        return f"move:{dx},{dy}".encode()

    @staticmethod
    def encode_mouse_btn(button, down):
        return f"button:{button},{down}".encode()

    @staticmethod
    def encode_release_all():
        return b"release"


class Serial:
    def __init__(self, response=b"OK\n"):
        self.frames = []
        self.response = response
        self.pending = b""
        self.closed = False

    def write(self, frame):
        self.frames.append(frame)
        self.pending = self.response

    def read(self):
        if not self.pending:
            return b""
        byte, self.pending = self.pending[:1], self.pending[1:]
        return byte

    def close(self):
        self.closed = True


class PicoTests(unittest.TestCase):
    def test_chunk_transitions_and_signed_motion(self):
        serial = Serial()
        pico = PicoExecutor(serial, Protocol)
        pico.execute((ActionStep(1, ("three", "LB"), -17, 37),
                      ActionStep(1, ("LB",), 5, -9)), lambda: None)
        self.assertEqual(serial.frames,
                         [b"button:left,True", b"down:3", b"move:-17,37", b"up:3",
                          b"move:5,-9", b"button:left,False", b"release"])

    def test_scroll_rejects_entire_chunk_before_input(self):
        serial = Serial()
        with self.assertRaises(UnsupportedPicoAction):
            PicoExecutor(serial, Protocol).execute(
                (ActionStep(1, ("W",)), ActionStep(1, scroll_notches=1)), lambda: None)
        self.assertEqual(serial.frames, [])

    def test_unknown_key_or_large_motion_rejects_chunk_before_input(self):
        for step in (ActionStep(1, ("unknown",)), ActionStep(1, dx=32768)):
            with self.subTest(step=step):
                serial = Serial()
                with self.assertRaises(UnsupportedPicoAction):
                    PicoExecutor(serial, Protocol).execute((ActionStep(1, ("W",)), step), lambda: None)
                self.assertEqual(serial.frames, [])

    def test_held_keys_are_not_repeated_and_all_buttons_release(self):
        serial = Serial()
        PicoExecutor(serial, Protocol).execute(
            (ActionStep(1, ("W", "RB", "MB")), ActionStep(1, ("W",))), lambda: None)
        self.assertEqual(serial.frames, [
            b"button:middle,True", b"button:right,True", b"down:W",
            b"button:middle,False", b"button:right,False", b"up:W", b"release"])

    def test_focus_loss_releases_inputs(self):
        serial = Serial()

        def guard():
            if serial.frames:
                raise RuntimeError("focus lost")

        with self.assertRaisesRegex(RuntimeError, "focus lost"):
            PicoExecutor(serial, Protocol).execute((ActionStep(1, ("W",)),), guard)
        self.assertEqual(serial.frames, [b"down:W", b"up:W", b"release"])

    def test_error_or_missing_ack_stops_without_retry(self):
        for reply in (b"ERR\n", b""):
            with self.subTest(reply=reply):
                serial = Serial(reply)
                pico = PicoExecutor(serial, Protocol, timeout=.01)
                with self.assertRaises(OSError):
                    pico.request(b"motion")
                with self.assertRaisesRegex(OSError, "faulted"):
                    pico.request(b"another-motion")
                self.assertEqual(serial.frames, [b"motion"])
                with self.assertRaisesRegex(OSError, "without confirmation"):
                    with pico:
                        pass
                self.assertEqual(serial.frames, [b"motion", b"release"])
                self.assertTrue(serial.closed)
