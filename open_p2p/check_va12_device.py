import sys, time, threading, torch, ctypes, hashlib, json, numpy as np
from pathlib import Path
from unittest.mock import Mock, patch
from types import SimpleNamespace
from observer_policy import load_policy
import observer_runtime as rt
import tempfile
from train_va12_context import win_frames, BOX

sys.modules["windows_capture"] = Mock()
with patch.object(ctypes, "WinDLL", create=True, return_value=Mock()):
    import observer as o

    assert "va_v0.2" in o.AVAILABLE
    for n in ["va_e1", "va_v0.1", "va_v0.2"]:
        o.select_model(n)
        assert o.CATALOG["basket_limit"] == (3 if n == "va_e1" else 1)
        assert o.state["loop"] == (n == "va_v0.2")
        if o.PACKAGE.expected:
            assert (
                hashlib.file_digest(
                    (o.MODEL / "policy.pt").open("rb"), "sha256"
                ).hexdigest()
                == o.PACKAGE.expected
            )
p = load_policy(o.MODEL)
for task, views in win_frames("20261219_150613_397653"):

    class Source:
        def __init__(self, **kw):
            self.stop_event = threading.Event()

        def event(self, f):
            setattr(self, f.__name__, f)
            return f

        def start_free_threaded(self):
            def send():
                while not self.stop_event.wait(0.01):
                    rgb = views[2 if opened[0] else 0]
                    self.on_frame_arrived(
                        SimpleNamespace(
                            width=128,
                            height=72,
                            frame_buffer=np.dstack(
                                [rgb[:, :, ::-1], np.ones((72, 128), np.uint8) * 255]
                            ),
                        ),
                        self,
                    )

            threading.Thread(target=send, daemon=True).start()
            return self

        def stop(self):
            self.stop_event.set()

    opened = [False]
    cursor = [480, 270]
    click = []

    def key(k, down):
        if down:
            opened[0] = not opened[0]
            cursor[:] = [480, 270]

    def get_cursor(p):
        p._obj.x, p._obj.y = cursor
        return True

    def send(cmd):
        if cmd[0] == "move":
            cursor[0] += cmd[1]
            cursor[1] += cmd[2]
        elif cmd[1]:
            click.append((opened[0], *cursor))

    pico = Mock()
    pico.protocol.encode_mouse_move = lambda x, y: ("move", x, y)
    pico.protocol.encode_mouse_btn = lambda k, down: ("btn", down)
    pico.request = send
    pico.send_key = key
    u = Mock()
    u.GetForegroundWindow.return_value = 1
    u.GetCursorPos.side_effect = get_cursor
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.object(rt, "bounds", return_value=(0, 0, 960, 540)),
        patch.object(
            rt,
            "capture",
            return_value=SimpleNamespace(width=960, height=540, size=(960, 540)),
        ),
        patch.dict(
            sys.modules,
            windows_capture=SimpleNamespace(WindowsCapture=Source),
            pico_io=SimpleNamespace(PicoExecutor=SimpleNamespace(open=lambda *a: pico)),
        ),
    ):
        f = Path(tmp) / "va_v0.2"
        res = rt.session(
            f,
            dict(execute=True, loop=True, record=False),
            task["goal_ids"],
            u,
            1,
            threading.Event(),
            p,
        )
        name = task["goal"]["params"]["item_id"]
        l, t, r, b = BOX[name]
        print(name, res["ops"], click, res["error"])
        assert (
            len(click) == 1
            and click[0][0]
            and l < click[0][1] < r
            and t < click[0][2] < b
            and not opened[0]
            and not res["error"]
        )
