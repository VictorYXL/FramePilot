"""Acknowledged adapter for the partner's existing Pico serial protocol."""

import sys
import time
from pathlib import Path

from actions import ActionChunk


KEYS = {name: name for name in (*"WASDRQECXFB", "Space", "Shift", "Ctrl")}
KEYS.update(one="1", two="2", three="3", four="4")
BUTTONS = {"LB": "left", "RB": "right", "MB": "middle"}


class UnsupportedPicoAction(ValueError):
    pass


class PicoExecutor:
    def __init__(self, serial, protocol, *, timeout=.5):
        self.serial = serial
        self.protocol = protocol
        self.timeout = timeout
        self.failed = False
        self.rx = b""

    @classmethod
    def open(cls, port: str, sdk: Path):
        sdk = sdk.resolve()
        if not all((sdk / name).is_file() for name in ("backend_hid.py", "protocol.py")):
            raise FileNotFoundError(f"Partner Pico SDK not found: {sdk}")
        sys.path.insert(0, str(sdk))
        try:
            from backend_hid import WinSerial
            import protocol
        finally:
            sys.path.remove(str(sdk))
        device = cls(WinSerial(port), protocol)
        try:
            device.request(protocol.encode_ping(), b"PONG", timeout=2)
            device.release_all()
        except BaseException:
            device.serial.close()
            raise
        return device

    def request(self, frame: bytes, expected=b"OK", *, timeout=None):
        if self.failed:
            raise OSError("Pico connection is faulted; reconnect before sending more actions.")
        try:
            self.serial.write(frame)
            deadline = time.monotonic() + (self.timeout if timeout is None else timeout)
            while time.monotonic() < deadline:
                self.rx += self.serial.read()
                while b"\n" in self.rx:
                    line, self.rx = self.rx.split(b"\n", 1)
                    line = line.strip()
                    if not line or line == b"VA-HID-READY":
                        continue
                    if line == expected:
                        return
                    raise OSError(f"Unexpected Pico response: {line!r}; expected {expected!r}")
                if len(self.rx) > 4096:
                    raise OSError("Pico response exceeded the protocol buffer limit.")
                time.sleep(.001)
            raise TimeoutError(f"Pico did not acknowledge command {frame[1]:#x}.")
        except OSError:
            self.failed = True
            raise

    def release_all(self):
        frame = self.protocol.encode_release_all()
        if self.failed:
            # A late ACK cannot be matched after a timeout; never report release as confirmed.
            self.serial.write(frame)
            raise OSError("Pico release sent without confirmation. Disconnect the board if input remains held.")
        self.request(frame)

    def send_key(self, name, down):
        p = self.protocol
        if name in BUTTONS:
            frame = p.encode_mouse_btn(BUTTONS[name], down)
        else:
            encode = p.encode_key_down if down else p.encode_key_up
            frame = encode(KEYS[name])
        self.request(frame)

    def execute(self, chunk: ActionChunk, guard, on_action=None):
        unknown = {key for step in chunk for key in step.held_keys} - KEYS.keys() - BUTTONS.keys()
        if unknown:
            raise UnsupportedPicoAction(f"Unsupported keys: {sorted(unknown)}")
        if any(s.scroll_notches for s in chunk):
            raise UnsupportedPicoAction("Partner firmware has no scroll command; entire chunk skipped.")
        if any(abs(s.dx) > 32767 or abs(s.dy) > 32767 for s in chunk):
            raise UnsupportedPicoAction("Mouse displacement exceeds the Pico protocol range.")

        def guarded_sleep(seconds):
            end = time.monotonic() + seconds
            while True:
                guard()
                remaining = end - time.monotonic()
                if remaining <= 0:
                    return
                time.sleep(min(.01, remaining))

        def send(action, command):
            started_ns = time.monotonic_ns()
            sent_qpc_ns = time.perf_counter_ns()
            command()
            ack_qpc_ns = time.perf_counter_ns()
            if on_action is not None:
                on_action({**action, "sent_monotonic_ns": started_ns,
                           "ack_monotonic_ns": time.monotonic_ns(),
                           "sent_qpc_ns": sent_qpc_ns, "ack_qpc_ns": ack_qpc_ns})

        held = set()
        try:
            for step in chunk:
                wanted = set(step.held_keys)
                guard()
                for name in sorted(held-wanted):
                    send({"type": "button_up" if name in BUTTONS else "key_up", "key": name},
                         lambda: self.send_key(name, False))
                    held.remove(name)
                for name in sorted(wanted-held):
                    guard()
                    send({"type": "button_down" if name in BUTTONS else "key_down", "key": name},
                         lambda: self.send_key(name, True))
                    held.add(name)
                if step.dx or step.dy:
                    guard()
                    send({"type": "mouse_move", "dx": step.dx, "dy": step.dy, "unit": "pico_count"},
                         lambda: self.request(self.protocol.encode_mouse_move(step.dx, step.dy)))
                guarded_sleep(step.duration_us/1_000_000)
        finally:
            try:
                failures = []
                for name in sorted(held):
                    try:
                        send({"type": "button_up" if name in BUTTONS else "key_up", "key": name},
                             lambda: self.send_key(name, False))
                    except OSError as exc:
                        failures.append(exc)
                if failures:
                    raise ExceptionGroup("Could not release all held inputs", failures)
            finally:
                self.release_all()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        try:
            self.release_all()
        finally:
            self.serial.close()
