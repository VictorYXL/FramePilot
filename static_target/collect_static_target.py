import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime
from fractions import Fraction
import json
import math
import queue
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import av
from PIL import Image
from windows_capture import WindowsCapture


if sys.platform != "win32":
    raise SystemExit("This collector requires Windows.")


OUTPUT_ROOT = Path(__file__).resolve().parents[2] / "data" / datetime.now().strftime("%Y%m%d_static_target")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
POLICY_PYTHON = PROJECT_ROOT / ".venv-gamescaling" / "Scripts" / "python.exe"
POLICY_SCRIPT = Path(__file__).resolve().parents[1] / "src" / "yolo_rule_teacher.py"
TOOL_VERSION = "static-target-collector/0.3.0"
GAME_TITLE_TOKEN = "valorant"
RAW_INPUT = 0x10000003
RIDEV_INPUTSINK = 0x00000100
RIM_TYPEMOUSE = 0
RIM_TYPEKEYBOARD = 1
RI_KEY_BREAK = 0x0001
RI_KEY_E0 = 0x0002
RI_KEY_E1 = 0x0004
MOUSE_MOVE_ABSOLUTE = 0x0001
RI_MOUSE_LEFT_BUTTON_DOWN = 0x0001
RI_MOUSE_LEFT_BUTTON_UP = 0x0002
RI_MOUSE_RIGHT_BUTTON_DOWN = 0x0004
RI_MOUSE_RIGHT_BUTTON_UP = 0x0008
RI_MOUSE_MIDDLE_BUTTON_DOWN = 0x0010
RI_MOUSE_MIDDLE_BUTTON_UP = 0x0020
RI_MOUSE_BUTTON_4_DOWN = 0x0040
RI_MOUSE_BUTTON_4_UP = 0x0080
RI_MOUSE_BUTTON_5_DOWN = 0x0100
RI_MOUSE_BUTTON_5_UP = 0x0200
RI_MOUSE_WHEEL = 0x0400
RI_MOUSE_HWHEEL = 0x0800
WM_INPUT = 0x00FF
WM_QUIT = 0x0012
HWND_MESSAGE = ctypes.c_void_p(-3)

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
ENUM_WINDOWS_PROC = ctypes.WINFUNCTYPE(
    wintypes.BOOL, wintypes.HWND, wintypes.LPARAM
)


def _api(library, name, result, *args):
    function = getattr(library, name)
    function.restype = result
    function.argtypes = args
    return function


get_foreground_window = _api(user32, "GetForegroundWindow", wintypes.HWND)
is_window = _api(user32, "IsWindow", wintypes.BOOL, wintypes.HWND)
get_async_key_state = _api(user32, "GetAsyncKeyState", ctypes.c_short, ctypes.c_int)
is_iconic = _api(user32, "IsIconic", wintypes.BOOL, wintypes.HWND)
get_cursor_pos = _api(
    user32, "GetCursorPos", wintypes.BOOL, ctypes.POINTER(wintypes.POINT)
)
get_window_text_length = _api(
    user32, "GetWindowTextLengthW", ctypes.c_int, wintypes.HWND
)
get_window_text = _api(
    user32, "GetWindowTextW", ctypes.c_int, wintypes.HWND, wintypes.LPWSTR, ctypes.c_int
)
is_window_visible = _api(user32, "IsWindowVisible", wintypes.BOOL, wintypes.HWND)
enum_windows = _api(
    user32,
    "EnumWindows",
    wintypes.BOOL,
    ENUM_WINDOWS_PROC,
    wintypes.LPARAM,
)
get_client_rect = _api(
    user32,
    "GetClientRect",
    wintypes.BOOL,
    wintypes.HWND,
    ctypes.POINTER(wintypes.RECT),
)
get_window_rect = _api(
    user32,
    "GetWindowRect",
    wintypes.BOOL,
    wintypes.HWND,
    ctypes.POINTER(wintypes.RECT),
)
client_to_screen = _api(
    user32,
    "ClientToScreen",
    wintypes.BOOL,
    wintypes.HWND,
    ctypes.POINTER(wintypes.POINT),
)
query_performance_counter = _api(
    kernel32, "QueryPerformanceCounter", wintypes.BOOL, ctypes.POINTER(ctypes.c_longlong)
)
query_performance_frequency = _api(
    kernel32, "QueryPerformanceFrequency", wintypes.BOOL, ctypes.POINTER(ctypes.c_longlong)
)


class Clock:
    def __init__(self):
        frequency = ctypes.c_longlong()
        if not query_performance_frequency(ctypes.byref(frequency)) or frequency.value <= 0:
            raise ctypes.WinError(ctypes.get_last_error())
        self.frequency = frequency.value
        self.start_counter = None

    def counter(self):
        counter = ctypes.c_longlong()
        if not query_performance_counter(ctypes.byref(counter)):
            raise ctypes.WinError(ctypes.get_last_error())
        return counter.value

    def start(self):
        self.start_counter = self.counter()

    def stamp(self):
        counter = self.counter()
        if self.start_counter is None:
            raise RuntimeError("Capture clock has not started.")
        qpc_ns = counter * 1_000_000_000 // self.frequency
        t_us = (counter - self.start_counter) * 1_000_000 // self.frequency
        return t_us, qpc_ns


class RawInputHeader(ctypes.Structure):
    _fields_ = [
        ("dwType", wintypes.DWORD),
        ("dwSize", wintypes.DWORD),
        ("hDevice", wintypes.HANDLE),
        ("wParam", wintypes.WPARAM),
    ]


class RawMouseButtonsDetail(ctypes.Structure):
    _fields_ = [
        ("usButtonFlags", wintypes.USHORT),
        ("usButtonData", wintypes.USHORT),
    ]


class RawMouseButtons(ctypes.Union):
    _fields_ = [
        ("ulButtons", wintypes.ULONG),
        ("detail", RawMouseButtonsDetail),
    ]


class RawMouse(ctypes.Structure):
    _fields_ = [
        ("usFlags", wintypes.USHORT),
        ("buttons", RawMouseButtons),
        ("ulRawButtons", wintypes.ULONG),
        ("lLastX", wintypes.LONG),
        ("lLastY", wintypes.LONG),
        ("ulExtraInformation", wintypes.ULONG),
    ]


class RawKeyboard(ctypes.Structure):
    _fields_ = [
        ("MakeCode", wintypes.USHORT),
        ("Flags", wintypes.USHORT),
        ("Reserved", wintypes.USHORT),
        ("VKey", wintypes.USHORT),
        ("Message", wintypes.UINT),
        ("ExtraInformation", wintypes.ULONG),
    ]


class RawInputData(ctypes.Union):
    _fields_ = [("mouse", RawMouse), ("keyboard", RawKeyboard)]


class RawInput(ctypes.Structure):
    _fields_ = [("header", RawInputHeader), ("data", RawInputData)]


class RawInputDevice(ctypes.Structure):
    _fields_ = [
        ("usUsagePage", wintypes.USHORT),
        ("usUsage", wintypes.USHORT),
        ("dwFlags", wintypes.DWORD),
        ("hwndTarget", wintypes.HWND),
    ]


class WindowClassEx(ctypes.Structure):
    pass


LRESULT = ctypes.c_ssize_t
WPARAM = ctypes.c_size_t
LPARAM = ctypes.c_ssize_t
WNDPROC = ctypes.WINFUNCTYPE(
    LRESULT, wintypes.HWND, wintypes.UINT, WPARAM, LPARAM
)
WindowClassEx._fields_ = [
    ("cbSize", wintypes.UINT),
    ("style", wintypes.UINT),
    ("lpfnWndProc", WNDPROC),
    ("cbClsExtra", ctypes.c_int),
    ("cbWndExtra", ctypes.c_int),
    ("hInstance", wintypes.HINSTANCE),
    ("hIcon", wintypes.HICON),
    ("hCursor", wintypes.HANDLE),
    ("hbrBackground", wintypes.HBRUSH),
    ("lpszMenuName", wintypes.LPCWSTR),
    ("lpszClassName", wintypes.LPCWSTR),
    ("hIconSm", wintypes.HICON),
]


class Message(ctypes.Structure):
    _fields_ = [
        ("hwnd", wintypes.HWND),
        ("message", wintypes.UINT),
        ("wParam", WPARAM),
        ("lParam", LPARAM),
        ("time", wintypes.DWORD),
        ("pt", wintypes.POINT),
    ]


get_raw_input_data = _api(
    user32,
    "GetRawInputData",
    wintypes.UINT,
    wintypes.HANDLE,
    wintypes.UINT,
    ctypes.c_void_p,
    ctypes.POINTER(wintypes.UINT),
    wintypes.UINT,
)
register_raw_input_devices = _api(
    user32,
    "RegisterRawInputDevices",
    wintypes.BOOL,
    ctypes.POINTER(RawInputDevice),
    wintypes.UINT,
    wintypes.UINT,
)
register_class_ex = _api(
    user32, "RegisterClassExW", wintypes.ATOM, ctypes.POINTER(WindowClassEx)
)
create_window_ex = _api(
    user32,
    "CreateWindowExW",
    wintypes.HWND,
    wintypes.DWORD,
    wintypes.LPCWSTR,
    wintypes.LPCWSTR,
    wintypes.DWORD,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    wintypes.HWND,
    wintypes.HMENU,
    wintypes.HINSTANCE,
    ctypes.c_void_p,
)
get_module_handle = _api(kernel32, "GetModuleHandleW", wintypes.HINSTANCE, wintypes.LPCWSTR)
get_message = _api(
    user32,
    "GetMessageW",
    ctypes.c_int,
    ctypes.POINTER(Message),
    wintypes.HWND,
    wintypes.UINT,
    wintypes.UINT,
)
translate_message = _api(user32, "TranslateMessage", wintypes.BOOL, ctypes.POINTER(Message))
dispatch_message = _api(user32, "DispatchMessageW", LRESULT, ctypes.POINTER(Message))
def_window_proc = _api(
    user32, "DefWindowProcW", LRESULT, wintypes.HWND, wintypes.UINT, WPARAM, LPARAM
)
post_thread_message = _api(
    user32, "PostThreadMessageW", wintypes.BOOL, wintypes.DWORD, wintypes.UINT, WPARAM, LPARAM
)
get_current_thread_id = _api(kernel32, "GetCurrentThreadId", wintypes.DWORD)
destroy_window = _api(user32, "DestroyWindow", wintypes.BOOL, wintypes.HWND)
unregister_class = _api(
    user32, "UnregisterClassW", wintypes.BOOL, wintypes.LPCWSTR, wintypes.HINSTANCE
)
set_thread_dpi_context = _api(
    user32, "SetThreadDpiAwarenessContext", wintypes.HANDLE, wintypes.HANDLE
)


def find_game_window():
    matches = []

    @ENUM_WINDOWS_PROC
    def visit(hwnd, _):
        if not is_window_visible(hwnd):
            return True
        length = get_window_text_length(hwnd)
        if length <= 0:
            return True
        title = ctypes.create_unicode_buffer(length + 1)
        get_window_text(hwnd, title, len(title))
        if GAME_TITLE_TOKEN in title.value.lower():
            matches.append((int(hwnd), title.value))
        return True

    if not enum_windows(visit, 0):
        raise ctypes.WinError(ctypes.get_last_error())
    if len(matches) != 1:
        found = ", ".join(title for _, title in matches) or "none"
        raise RuntimeError(
            f"Expected exactly one visible VALORANT window; found {len(matches)} ({found})."
        )
    return matches[0]


def game_is_foreground(hwnd):
    foreground = get_foreground_window()
    return bool(foreground and int(foreground) == hwnd and not is_iconic(hwnd))


def key_pressed(vk):
    return bool(get_async_key_state(vk) & 0x8000)


def wait_for_start(hwnd, process=None):
    was_down = key_pressed(0x77)
    while True:
        if process is not None and process.poll() is not None:
            raise RuntimeError("YOLO policy stopped while waiting for F8; see policy.log.")
        if key_pressed(0x7B) or not is_window(hwnd):
            return False
        down = key_pressed(0x77)
        if down and not was_down and game_is_foreground(hwnd):
            return True
        was_down = down
        time.sleep(0.015)


class WindowGeometry:
    def __init__(self, hwnd):
        client = wintypes.RECT()
        window = wintypes.RECT()
        origin = wintypes.POINT()
        if not (
            get_client_rect(hwnd, ctypes.byref(client))
            and get_window_rect(hwnd, ctypes.byref(window))
            and client_to_screen(hwnd, ctypes.byref(origin))
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        self.native_width = client.right - client.left
        self.native_height = client.bottom - client.top
        self.stored_width = self.native_width - self.native_width % 2
        self.stored_height = self.native_height - self.native_height % 2
        if self.stored_width <= 0 or self.stored_height <= 0:
            raise RuntimeError("The VALORANT client window has invalid dimensions.")
        self.crop_x = origin.x - window.left
        self.crop_y = origin.y - window.top
        self.window_size = (window.right - window.left, window.bottom - window.top)
        self.capture_rect = {
            "x": origin.x,
            "y": origin.y,
            "width": self.stored_width,
            "height": self.stored_height,
        }

    def image(self, frame):
        image = Image.frombytes(
            "RGB",
            (frame.width, frame.height),
            frame.frame_buffer.tobytes(),
            "raw",
            "BGRX",
        )
        if image.size == (self.native_width, self.native_height):
            pass
        elif image.size == self.window_size:
            image = image.crop(
                (
                    self.crop_x,
                    self.crop_y,
                    self.crop_x + self.native_width,
                    self.crop_y + self.native_height,
                )
            )
        elif (
            self.crop_x == 0 and self.crop_y == 0
            and self.window_size == (self.native_width, self.native_height)
            and abs(image.width - self.native_width) <= 1
            and abs(image.height - self.native_height) <= 1
        ):
            source_width, source_height = image.size
            normalized = Image.new("RGB", (self.stored_width, self.stored_height))
            normalized.paste(image.crop((0, 0, min(source_width, self.stored_width),
                                         min(source_height, self.stored_height))), (0, 0))
            normalized.info["capture_adjustment"] = {
                "source_width": source_width,
                "source_height": source_height,
                "pad_right": max(0, self.stored_width - source_width),
                "pad_bottom": max(0, self.stored_height - source_height),
                "crop_right": max(0, source_width - self.stored_width),
                "crop_bottom": max(0, source_height - self.stored_height),
                "origin": "assumed_unchanged",
            }
            return normalized
        else:
            raise RuntimeError(
                f"Unexpected capture dimensions {image.size}; client is "
                f"{self.native_width}x{self.native_height}."
            )
        if image.size != (self.stored_width, self.stored_height):
            image = image.crop((0, 0, self.stored_width, self.stored_height))
        return image


def wait_for_stable_geometry(hwnd):
    last = None
    stable_since = None
    deadline = None
    while True:
        if key_pressed(0x7B) or not is_window(hwnd):
            return None
        now = time.monotonic()
        if not game_is_foreground(hwnd):
            last = stable_since = deadline = None
        else:
            if deadline is None:
                deadline = now + 5
            geometry = WindowGeometry(hwnd)
            current = (
                geometry.native_width, geometry.native_height, geometry.window_size,
                geometry.crop_x, geometry.crop_y, geometry.capture_rect["x"],
                geometry.capture_rect["y"],
            )
            if current != last:
                last, stable_since = current, now
            elif now - stable_since >= 0.3:
                return geometry
            if now >= deadline:
                raise RuntimeError("Game window dimensions did not stabilize within 5 seconds.")
        time.sleep(0.05)


class FocusTimeline:
    def __init__(self):
        self.lock = threading.Lock()
        self.active = True
        self.part = 1
        self.segments = [
            {
                "part": 1,
                "start_t_us": 0,
                "end_t_us": None,
                "keys_down": None,
                "buttons_down": None,
            }
        ]
        self.pauses = []
        self.pause_start_t_us = None
        self.last_t_us = 0

    def update(self, active, t_us):
        with self.lock:
            if t_us < self.last_t_us:
                return None
            self.last_t_us = t_us
            if active == self.active:
                return self.part if active else None
            if self.active:
                self.segments[-1]["end_t_us"] = t_us
                self.pause_start_t_us = t_us
            else:
                self.pauses.append(
                    {
                        "start_t_us": self.pause_start_t_us,
                        "end_t_us": t_us,
                        "reason": "target_window_not_foreground",
                    }
                )
                self.part += 1
                self.segments.append(
                    {
                        "part": self.part,
                        "start_t_us": t_us,
                        "end_t_us": None,
                        "keys_down": None,
                        "buttons_down": None,
                    }
                )
            self.active = active
            return self.part if active else None

    def finish(self, t_us):
        with self.lock:
            if self.active and self.segments[-1]["end_t_us"] is None:
                self.segments[-1]["end_t_us"] = t_us
            elif not self.active and self.pause_start_t_us is not None:
                self.pauses.append(
                    {
                        "start_t_us": self.pause_start_t_us,
                        "end_t_us": t_us,
                        "reason": "target_window_not_foreground",
                    }
                )


class JsonlSink:
    def __init__(self, path):
        self.path = path
        self.items = queue.SimpleQueue()
        self.error = None
        self.thread = threading.Thread(target=self._write, daemon=True)
        self.thread.start()

    def put(self, item):
        self.items.put(item)

    def close(self):
        self.items.put(None)
        self.thread.join()
        if self.error:
            raise RuntimeError(f"Could not write {self.path}: {self.error}") from self.error

    def _write(self):
        try:
            with self.path.open("w", encoding="utf-8", newline="\n") as output:
                while True:
                    item = self.items.get()
                    if item is None:
                        return
                    output.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")))
                    output.write("\n")
        except Exception as exc:
            self.error = exc


class VideoSink:
    def __init__(self, path, width, height, max_queue=12):
        self.path = path
        self.width = width
        self.height = height
        self.frames = queue.Queue(maxsize=max_queue)
        self.error = None
        self.thread = threading.Thread(target=self._write, daemon=True)
        self.thread.start()

    def submit(self, frame):
        try:
            self.frames.put_nowait(frame)
            return True
        except queue.Full:
            return False

    def close(self):
        while self.thread.is_alive():
            try:
                self.frames.put(None, timeout=0.1)
                break
            except queue.Full:
                continue
        self.thread.join()
        if self.error:
            raise RuntimeError(f"Could not encode {self.path}: {self.error}") from self.error

    def _write(self):
        container = None
        try:
            container = av.open(str(self.path), mode="w", format="mp4")
            stream = container.add_stream("libx264", rate=60)
            stream.width = self.width
            stream.height = self.height
            stream.pix_fmt = "yuv420p"
            stream.time_base = Fraction(1, 1_000_000)
            stream.codec_context.time_base = Fraction(1, 1_000_000)
            stream.codec_context.max_b_frames = 0
            stream.options = {"preset": "veryfast", "crf": "20"}
            first_t_us = None
            while True:
                item = self.frames.get()
                if item is None:
                    break
                image, t_us = item
                if first_t_us is None:
                    first_t_us = t_us
                video_frame = av.VideoFrame.from_image(image)
                video_frame.pts = t_us - first_t_us
                video_frame.time_base = Fraction(1, 1_000_000)
                for packet in stream.encode(video_frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        except Exception as exc:
            self.error = exc
        finally:
            if container is not None:
                container.close()


def key_label(vk, scan, e0):
    if 0x41 <= vk <= 0x5A:
        return chr(vk).lower()
    if 0x30 <= vk <= 0x39:
        return chr(vk)
    if 0x70 <= vk <= 0x87:
        return f"f{vk - 0x6F}"
    if vk == 0x10:
        return "right_shift" if scan == 0x36 else "left_shift"
    if vk == 0x11:
        return "right_ctrl" if e0 else "left_ctrl"
    if vk == 0x12:
        return "right_alt" if e0 else "left_alt"
    names = {
        0x08: "backspace",
        0x09: "tab",
        0x0D: "enter",
        0x1B: "escape",
        0x20: "space",
        0x21: "page_up",
        0x22: "page_down",
        0x23: "end",
        0x24: "home",
        0x25: "left",
        0x26: "up",
        0x27: "right",
        0x28: "down",
        0x2D: "insert",
        0x2E: "delete",
        0x5B: "left_win",
        0x5C: "right_win",
        0x60: "numpad_0",
        0x61: "numpad_1",
        0x62: "numpad_2",
        0x63: "numpad_3",
        0x64: "numpad_4",
        0x65: "numpad_5",
        0x66: "numpad_6",
        0x67: "numpad_7",
        0x68: "numpad_8",
        0x69: "numpad_9",
    }
    return names.get(vk, f"vk_0x{vk:02x}")


class RawInputListener:
    def __init__(self, hwnd, clock, output_path):
        self.hwnd = hwnd
        self.clock = clock
        self.events = JsonlSink(output_path)
        self.error = None
        self.ready = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread_id = None
        self.window = None
        self.class_name = f"FramePilotRawInput_{uuid.uuid4().hex}"
        self.instance = None
        self.wndproc_ref = None
        self.sequence = 0
        self.down_keys = set()
        self.state_lock = threading.Lock()

    def start(self):
        self.thread.start()
        if not self.ready.wait(10):
            raise TimeoutError("Raw Input listener did not initialize within 10 seconds.")
        if self.error:
            raise RuntimeError(f"Could not initialize Raw Input listener: {self.error}") from self.error

    def stop(self):
        if self.thread_id and self.thread.is_alive():
            post_thread_message(self.thread_id, WM_QUIT, 0, 0)
        if self.thread.ident is not None:
            self.thread.join(timeout=10)
        if self.thread.is_alive():
            raise TimeoutError("Raw Input listener did not stop.")
        self.events.close()
        if self.error:
            raise RuntimeError(f"Raw Input listener failed: {self.error}") from self.error

    def _run(self):
        try:
            self.thread_id = get_current_thread_id()
            self.instance = get_module_handle(None)
            self.wndproc_ref = WNDPROC(self._window_proc)
            window_class = WindowClassEx()
            window_class.cbSize = ctypes.sizeof(WindowClassEx)
            window_class.lpfnWndProc = self.wndproc_ref
            window_class.hInstance = self.instance
            window_class.lpszClassName = self.class_name
            if not register_class_ex(ctypes.byref(window_class)):
                raise ctypes.WinError(ctypes.get_last_error())
            self.window = create_window_ex(
                0,
                self.class_name,
                self.class_name,
                0,
                0,
                0,
                0,
                0,
                HWND_MESSAGE,
                None,
                self.instance,
                None,
            )
            if not self.window:
                raise ctypes.WinError(ctypes.get_last_error())
            devices = (RawInputDevice * 2)(
                RawInputDevice(0x01, 0x02, RIDEV_INPUTSINK, self.window),
                RawInputDevice(0x01, 0x06, RIDEV_INPUTSINK, self.window),
            )
            if not register_raw_input_devices(
                devices, len(devices), ctypes.sizeof(RawInputDevice)
            ):
                raise ctypes.WinError(ctypes.get_last_error())
            self.ready.set()
            message = Message()
            while True:
                result = get_message(ctypes.byref(message), None, 0, 0)
                if result == -1:
                    raise ctypes.WinError(ctypes.get_last_error())
                if result == 0:
                    break
                translate_message(ctypes.byref(message))
                dispatch_message(ctypes.byref(message))
        except Exception as exc:
            self.error = exc
            self.ready.set()
        finally:
            if self.window:
                destroy_window(self.window)
            if self.instance:
                unregister_class(self.class_name, self.instance)

    def _window_proc(self, hwnd, message, wparam, lparam):
        if message == WM_INPUT:
            try:
                self._handle_input(lparam)
            except Exception as exc:
                self.error = exc
            return def_window_proc(hwnd, message, wparam, lparam)
        return def_window_proc(hwnd, message, wparam, lparam)

    def _handle_input(self, raw_handle):
        size = wintypes.UINT()
        header_size = ctypes.sizeof(RawInputHeader)
        result = get_raw_input_data(
            wintypes.HANDLE(raw_handle),
            RAW_INPUT,
            None,
            ctypes.byref(size),
            header_size,
        )
        if result == 0xFFFFFFFF:
            raise ctypes.WinError(ctypes.get_last_error())
        buffer = ctypes.create_string_buffer(size.value)
        result = get_raw_input_data(
            wintypes.HANDLE(raw_handle),
            RAW_INPUT,
            ctypes.cast(buffer, ctypes.c_void_p),
            ctypes.byref(size),
            header_size,
        )
        if result == 0xFFFFFFFF:
            raise ctypes.WinError(ctypes.get_last_error())
        raw = ctypes.cast(buffer, ctypes.POINTER(RawInput)).contents
        if not game_is_foreground(self.hwnd):
            self.reset_keys()
            return
        t_us, qpc_ns = self.clock.stamp()
        if raw.header.dwType == RIM_TYPEMOUSE:
            self._mouse_events(raw.data.mouse, t_us, qpc_ns)
        elif raw.header.dwType == RIM_TYPEKEYBOARD:
            self._keyboard_event(raw.data.keyboard, t_us, qpc_ns)

    def _emit(self, t_us, qpc_ns, event_type, **fields):
        row = {
            "seq": self.sequence,
            "t_us": t_us,
            "qpc_ns": qpc_ns,
            "type": event_type,
        }
        row.update(fields)
        self.sequence += 1
        self.events.put(row)

    def reset_keys(self):
        with self.state_lock:
            self.down_keys.clear()

    def _mouse_events(self, mouse, t_us, qpc_ns):
        if mouse.usFlags & MOUSE_MOVE_ABSOLUTE:
            raise RuntimeError("Absolute mouse input cannot be represented as raw relative counts.")
        if not mouse.usFlags & MOUSE_MOVE_ABSOLUTE and (mouse.lLastX or mouse.lLastY):
            self._emit(
                t_us,
                qpc_ns,
                "mouse_move",
                dx=int(mouse.lLastX),
                dy=int(mouse.lLastY),
                unit="raw_count",
            )
        flags = mouse.buttons.detail.usButtonFlags
        buttons = (
            (RI_MOUSE_LEFT_BUTTON_DOWN, "mouse_down", "left"),
            (RI_MOUSE_LEFT_BUTTON_UP, "mouse_up", "left"),
            (RI_MOUSE_RIGHT_BUTTON_DOWN, "mouse_down", "right"),
            (RI_MOUSE_RIGHT_BUTTON_UP, "mouse_up", "right"),
            (RI_MOUSE_MIDDLE_BUTTON_DOWN, "mouse_down", "middle"),
            (RI_MOUSE_MIDDLE_BUTTON_UP, "mouse_up", "middle"),
            (RI_MOUSE_BUTTON_4_DOWN, "mouse_down", "x1"),
            (RI_MOUSE_BUTTON_4_UP, "mouse_up", "x1"),
            (RI_MOUSE_BUTTON_5_DOWN, "mouse_down", "x2"),
            (RI_MOUSE_BUTTON_5_UP, "mouse_up", "x2"),
        )
        for mask, event_type, button in buttons:
            if flags & mask:
                self._emit(t_us, qpc_ns, event_type, button=button)
        if flags & (RI_MOUSE_WHEEL | RI_MOUSE_HWHEEL):
            value = ctypes.c_short(mouse.buttons.detail.usButtonData).value
            self._emit(
                t_us,
                qpc_ns,
                "wheel",
                axis="vertical" if flags & RI_MOUSE_WHEEL else "horizontal",
                delta=value,
                unit="wheel_delta",
            )

    def _keyboard_event(self, keyboard, t_us, qpc_ns):
        vk = int(keyboard.VKey)
        if vk in (0x77, 0x7B):
            return
        scan = int(keyboard.MakeCode)
        flags = int(keyboard.Flags)
        e0 = bool(flags & RI_KEY_E0)
        e1 = bool(flags & RI_KEY_E1)
        identity = (vk, scan, e0, e1)
        released = bool(flags & RI_KEY_BREAK)
        with self.state_lock:
            repeat = not released and identity in self.down_keys
            if released:
                self.down_keys.discard(identity)
            else:
                self.down_keys.add(identity)
        self._emit(
            t_us,
            qpc_ns,
            "key_up" if released else "key_down",
            key=key_label(vk, scan, e0),
            vk=vk,
            scan=scan,
            e0=e0,
            e1=e1,
            repeat=repeat,
        )


class FrameCollector:
    def __init__(self, hwnd, geometry, clock, timeline, video_path):
        self.hwnd = hwnd
        self.geometry = geometry
        self.clock = clock
        self.timeline = timeline
        self.video = VideoSink(video_path, geometry.stored_width, geometry.stored_height)
        self.frames = []
        self.frame_lock = threading.Lock()
        self.dropped_frames = 0
        self.error = None
        self.closed = threading.Event()

    def start(self):
        self.source = WindowsCapture(
            window_hwnd=self.hwnd,
            cursor_capture=False,
        )

        @self.source.event
        def on_frame_arrived(frame, control):
            try:
                set_thread_dpi_context(wintypes.HANDLE(-4))
                t_us, _ = self.clock.stamp()
                active = game_is_foreground(self.hwnd)
                part = self.timeline.update(active, t_us)
                if part is None:
                    return
                image = self.geometry.image(frame)
                if not image.getbbox():
                    raise RuntimeError("Captured a black frame; check the game window and display mode.")
                cursor = wintypes.POINT()
                if not get_cursor_pos(ctypes.byref(cursor)):
                    raise ctypes.WinError(ctypes.get_last_error())
                cursor_t_us, _ = self.clock.stamp()
                with self.frame_lock:
                    frame_index = len(self.frames)
                    if not self.video.submit((image, t_us)):
                        self.dropped_frames += 1
                        return
                    self.frames.append(
                        {
                            "frame_index": frame_index,
                            "part": part,
                            "t_us": t_us,
                            "cursor_x": int(cursor.x),
                            "cursor_y": int(cursor.y),
                            "cursor_t_us": cursor_t_us,
                            "capture_adjustment": image.info.get("capture_adjustment"),
                        }
                    )
            except Exception as exc:
                self.error = exc
                self.closed.set()

        @self.source.event
        def on_closed():
            self.closed.set()

        self.control = self.source.start_free_threaded()

    def stop(self):
        if hasattr(self, "control"):
            self.control.stop()
        stopped_t_us, _ = self.clock.stamp()
        self.video.close()
        if self.error:
            raise RuntimeError(f"Frame capture failed: {self.error}") from self.error
        return stopped_t_us


def decode_video_pts(video_path):
    pts_us = []
    with av.open(str(video_path), mode="r") as container:
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            if frame.pts is None:
                raise RuntimeError("Encoded video contains a frame without a presentation timestamp.")
            time_base = frame.time_base or stream.time_base
            pts_us.append(round(float(frame.pts * time_base) * 1_000_000))
    return pts_us


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            output.write("\n")


def build_metadata(session_id, title, geometry, clock, timeline, frames, duration_minutes, status, dropped_frames):
    active_us = sum(s["end_t_us"] - s["start_t_us"] for s in timeline.segments)
    average_fps = (len(frames) * 1_000_000 / active_us) if active_us else None
    return {
        "format": "gameskill-capture/2.0",
        "session_id": session_id,
        "match_id": None,
        "operator_id": None,
        "game": "valorant",
        "game_version": None,
        "mode": None,
        "map": None,
        "agent": None,
        "rank": None,
        "tool_version": TOOL_VERSION,
        "capture_task": {
            "task": "static_target_kill",
            "intended_scenario": "official_practice_range",
            "scenario_verified": False,
            "capture_mode": "automated",
            "action_source": "yolo_rule_teacher_pico",
            "requested_active_duration_minutes": duration_minutes,
            "result_annotation": "not_run",
            "target_window_title": title,
            "raw_input_scope": "system input while VALORANT is foreground; device source not verified",
            "policy_command_log": "policy/command_events.jsonl: acknowledged Pico commands, not verified game input",
            "excluded_control_keys": ["F8", "F12"],
            "audio_capture": "not_run",
        },
        "native_resolution": {
            "width": geometry.native_width,
            "height": geometry.native_height,
        },
        "stored_resolution": {
            "width": geometry.stored_width,
            "height": geometry.stored_height,
        },
        "window_mode": None,
        "capture_rect": geometry.capture_rect,
        "capture_adjustments": "Per-frame capture_adjustment records one-pixel edge padding/cropping; the top-left origin is assumed unchanged.",
        "settings_fps": None,
        "actual_average_fps": round(average_fps, 4) if average_fps is not None else None,
        "dropped_frames_due_to_encoder_queue": dropped_frames,
        "mp4": {
            "codec": "h264",
            "pix_fmt": "yuv420p",
            "audio": {
                "source": "not_captured",
                "codec": None,
                "sample_rate_hz": None,
                "channel_layout": None,
                "first_sample_t_us": None,
            },
        },
        "timestamps": {
            "t_us": "QueryPerformanceCounter at capture/input callback receipt, relative to collector start",
            "start_qpc_ns": clock.start_counter * 1_000_000_000 // clock.frequency,
            "policy_command_clock": "sent_qpc_ns and ack_qpc_ns use Windows QueryPerformanceCounter via Python time.perf_counter_ns, immediately before sending and after serial acknowledgement; legacy *_monotonic_ns may use a different clock",
            "policy_trace_clock": "frame_received_qpc_ns and decision_qpc_ns use Windows QueryPerformanceCounter via Python time.perf_counter_ns; frame receipt is not display time",
            "pts_us": "decoded presentation timestamp from gameplay.mp4",
            "cursor": "GetCursorPos desktop coordinates sampled per captured frame; cursor_t_us records the independent sample time",
        },
        "settings": {
            "dpi": None,
            "polling_rate_hz": None,
            "sensitivity": None,
            "ads_multiplier": None,
            "scope_multiplier": None,
            "keybindings": None,
            "source": None,
        },
        "match_start_t_us": None,
        "match_end_t_us": None,
        "segments": timeline.segments,
        "pauses": timeline.pauses,
        "ocr": {
            "processing": "not_run",
            "source_result_frames": None,
            "exported_frame_indices": None,
        },
        "detections": {
            "processing": "not_run",
            "source_result_frames": None,
            "exported_frame_indices": None,
        },
        "counts": {
            "frames": len(frames),
            "input_events": None,
            "ocr": None,
            "detections": None,
        },
        "collector_status": status,
    }


def stop_policy(process, policy_log, stop_file):
    try:
        try:
            stop_file.write_text("stop\n", encoding="utf-8")
        except OSError as exc:
            process.terminate()
            process.wait(timeout=5)
            raise RuntimeError("Could not signal the YOLO policy to stop; it was terminated. Pico input release is not guaranteed; disconnect Pico if input remains held.") from exc
        try:
            return process.wait(timeout=15)
        except subprocess.TimeoutExpired as exc:
            process.terminate()
            process.wait(timeout=5)
            raise RuntimeError("YOLO policy did not stop; terminated. Pico input release is not guaranteed; disconnect Pico if input remains held.") from exc
    finally:
        policy_log.close()


def wait_for_policy_ready(process, ready_file, hwnd):
    deadline = time.monotonic() + 90
    while not ready_file.is_file():
        if key_pressed(0x7B) or not is_window(hwnd):
            return False
        exit_code = process.poll()
        if exit_code is not None:
            raise RuntimeError(f"YOLO initialization failed (exit {exit_code}); see policy.log.")
        if time.monotonic() >= deadline:
            raise TimeoutError("YOLO initialization did not finish in 90 seconds; see policy.log.")
        time.sleep(0.05)
    if process.poll() is not None:
        raise RuntimeError("YOLO policy exited after initialization; see policy.log.")
    return True


def output_directory_name(value):
    if (not value or value in (".", "..") or value[-1] in (" ", ".")
            or any(ord(char) < 32 or char in '<>:"/\\|?*' for char in value)
            or Path(value).is_reserved()):
        raise argparse.ArgumentTypeError("--output must be a valid single directory name, not a path.")
    return value


def collect(duration_minutes, output_name=None):
    set_thread_dpi_context(wintypes.HANDLE(-4))
    hwnd, title = find_game_window()
    print(f"Found target window: {title}")
    print("Official practice range only. YOLO controls the mouse and fires through Pico COM4.", flush=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_id = f"static_target_{timestamp}_{uuid.uuid4().hex[:6]}"
    session_dir = OUTPUT_ROOT / (output_name or session_id)
    try:
        session_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(f"Output directory already exists: {session_dir}. Choose another --output name.") from exc
    stop_file = session_dir / "stop.request"
    start_file = session_dir / "start.request"
    ready_file = session_dir / "policy.ready"
    if not POLICY_PYTHON.is_file() or not POLICY_SCRIPT.is_file():
        raise FileNotFoundError(f"Policy executable or script not found: {POLICY_PYTHON}; {POLICY_SCRIPT}")
    policy_log = (session_dir / "policy.log").open("w", encoding="utf-8")
    command = [
        str(POLICY_PYTHON), str(POLICY_SCRIPT), "--window", title,
        "--duration", str(duration_minutes * 60), "--record-dir", str(session_dir / "policy"),
        "--external-stop-file", str(stop_file), "--external-start-file", str(start_file),
        "--external-ready-file", str(ready_file), "--log-commands", "--filter-crosshair-artifacts", "--continuous-collection", "--execute", "--practice-range",
        "--fire-until-lost", "--port", "COM4", "--aim-point", "body",
        "--confidence-threshold", "0.1", "--nms-iou-threshold", "0.5",
    ]
    try:
        process = subprocess.Popen(command, stdout=policy_log, stderr=subprocess.STDOUT)
    except Exception:
        policy_log.close()
        raise
    try:
        print("Preparing YOLO (640/960); no input is sent. F12 cancels.", flush=True)
        if not wait_for_policy_ready(process, ready_file, hwnd):
            print("Cancelled before recording.", flush=True)
            stop_policy(process, policy_log, stop_file)
            return
        print("READY: focus VALORANT and tap F8. F12 or losing focus stops.", flush=True)
        if not wait_for_start(hwnd, process):
            print("Cancelled before recording.", flush=True)
            stop_policy(process, policy_log, stop_file)
            return
        print("Initializing capture; please keep the game focused.", flush=True)
        geometry = wait_for_stable_geometry(hwnd)
        if geometry is None:
            print("Cancelled before recording.", flush=True)
            stop_policy(process, policy_log, stop_file)
            return
    except BaseException:
        if not policy_log.closed:
            stop_policy(process, policy_log, stop_file)
        print(f"Policy log: {session_dir / 'policy.log'}", flush=True)
        raise

    try:
        clock = Clock()
        clock.start()
        timeline = FocusTimeline()
        raw_listener = RawInputListener(
            hwnd, clock, session_dir / "input_events.jsonl"
        )
        frames = FrameCollector(
            hwnd, geometry, clock, timeline, session_dir / "gameplay.mp4"
        )
    except BaseException:
        stop_policy(process, policy_log, stop_file)
        raise
    status = "incomplete"
    failure = None
    policy_exit_code = None
    try:
        raw_listener.start()
        frames.start()
        capture_deadline = time.monotonic() + 10
        while not frames.frames:
            if key_pressed(0x7B) or not game_is_foreground(hwnd):
                raise RuntimeError("Stopped before policy start: F12 pressed or game lost focus.")
            if frames.error or frames.video.error or frames.closed.is_set():
                raise RuntimeError(f"Capture initialization failed: {frames.error or frames.video.error or 'capture closed'}")
            if time.monotonic() >= capture_deadline:
                raise RuntimeError("No game frames received within 10 seconds.")
            time.sleep(0.02)
        if process.poll() is not None:
            raise RuntimeError("YOLO policy exited before capture started; see policy.log.")
        start_file.write_text("start\n", encoding="utf-8")
        active_seconds = 0.0
        previous = time.perf_counter()
        duration_seconds = duration_minutes * 60
        print(f"Recording for up to {duration_minutes:g} minutes of focused game time; F12 stops.", flush=True)
        while active_seconds < duration_seconds:
            now = time.perf_counter()
            active = game_is_foreground(hwnd)
            t_us, _ = clock.stamp()
            timeline.update(active, t_us)
            if not active:
                status = "stopped"
                print("Game lost focus; stopping policy and recording.", flush=True)
                break
            if active:
                active_seconds += now - previous
            previous = now
            if frames.error:
                raise RuntimeError(f"Frame capture failed: {frames.error}") from frames.error
            if frames.video.error:
                raise RuntimeError(f"Video encoder failed: {frames.video.error}") from frames.video.error
            if active_seconds > 10 and not frames.frames:
                raise RuntimeError("No game frames received within 10 seconds.")
            if frames.closed.is_set():
                raise RuntimeError("The Windows capture session closed unexpectedly.")
            if raw_listener.error:
                raise RuntimeError(
                    f"Raw Input listener failed: {raw_listener.error}"
                ) from raw_listener.error
            if raw_listener.events.error:
                raise RuntimeError(
                    f"Input event writer failed: {raw_listener.events.error}"
                ) from raw_listener.events.error
            if key_pressed(0x7B):
                status = "stopped"
                print("F12 pressed; saving the session.", flush=True)
                break
            policy_exit_code = process.poll()
            if policy_exit_code is not None:
                if policy_exit_code != 0:
                    raise RuntimeError(f"YOLO policy exited with code {policy_exit_code}; see policy.log.")
                status = "stopped"
                print("YOLO policy stopped early; saving the session. See policy.log.", flush=True)
                break
            time.sleep(0.02)
        else:
            status = "complete"
            print("Capture duration reached.")
    except KeyboardInterrupt:
        status = "interrupted"
        print("Capture interrupted; saving the partial session.")
    except Exception as exc:
        failure = exc
        print(f"Capture failed; saving any available data: {exc}", file=sys.stderr)
    finally:
        try:
            policy_exit_code = stop_policy(process, policy_log, stop_file)
        except Exception as exc:
            failure = failure or exc
        try:
            raw_listener.stop()
        except Exception as exc:
            failure = failure or exc
        try:
            end_t_us = frames.stop()
        except Exception as exc:
            failure = failure or exc
            end_t_us, _ = clock.stamp()
        timeline.finish(end_t_us)

    if failure:
        status = "failed"

    pts_us = []
    try:
        if frames.frames:
            pts_us = decode_video_pts(session_dir / "gameplay.mp4")
            if len(pts_us) != len(frames.frames):
                raise RuntimeError(
                    f"Video/index frame count mismatch: {len(pts_us)} video frames, "
                    f"{len(frames.frames)} captured frame records."
                )
        elif not failure:
            raise RuntimeError("No frames were recorded.")
    except Exception as exc:
        failure = failure or exc
        status = "failed"
    frame_rows = []
    for frame, pts in zip(frames.frames, pts_us):
        frame_row = {
                "video_file": "gameplay.mp4",
                "frame_index": frame["frame_index"],
                "part": frame["part"],
                "pts_us": pts,
                "t_us": frame["t_us"],
                "cursor_x": frame["cursor_x"],
                "cursor_y": frame["cursor_y"],
                "cursor_t_us": frame["cursor_t_us"],
            }
        if frame.get("capture_adjustment") is not None:
            frame_row["capture_adjustment"] = frame["capture_adjustment"]
        frame_rows.append(frame_row)
    write_jsonl(session_dir / "frames.jsonl", frame_rows)
    metadata = build_metadata(
        session_id,
        title,
        geometry,
        clock,
        timeline,
        frames.frames,
        duration_minutes,
        status,
        frames.dropped_frames,
    )
    metadata["counts"]["input_events"] = raw_listener.sequence
    commands_path = session_dir / "policy" / "command_events.jsonl"
    if commands_path.is_file():
        with commands_path.open(encoding="utf-8") as commands:
            command_count = sum(1 for line in commands if line.strip())
    else:
        command_count = None
    metadata["counts"]["policy_commands"] = command_count
    metadata["policy_commands_status"] = "available" if command_count is not None else "unavailable"
    metadata["policy_exit_code"] = policy_exit_code
    metadata["collector_error"] = str(failure) if failure else None
    (session_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Capture package: {session_dir}")
    print(
        f"Frames: {len(frame_rows)}; input events: {raw_listener.sequence}; "
        f"Pico commands: {command_count if command_count is not None else 'unavailable'}; "
        f"encoder queue drops: {frames.dropped_frames}"
    )
    if not command_count:
        print("No acknowledged Pico commands were recorded; check policy.log.", flush=True)
    elif not raw_listener.sequence:
        print("No system input events were captured; Pico command acknowledgements are not verified game inputs.", flush=True)
    if failure:
        raise RuntimeError(f"Capture failed; partial data: {session_dir}") from failure


def main():
    parser = argparse.ArgumentParser(
        description="Collect static-target practice data with the YOLO/Pico rule policy."
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=5,
        metavar="MINUTES",
        help="focused recording duration in minutes (default: 5)",
    )
    parser.add_argument(
        "--output", type=output_directory_name, metavar="NAME",
        help="new directory name under data\\YYYYMMDD_static_target (default: generated session name)",
    )
    args = parser.parse_args()
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be greater than zero.")
    collect(args.duration, args.output)


if __name__ == "__main__":
    main()
