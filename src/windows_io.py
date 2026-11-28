import ctypes as c
from ctypes import wintypes as w
from contextlib import contextmanager
from threading import Condition
import os

from PIL import Image


user = c.WinDLL("user32", use_last_error=True)


def api(name, result, *args):
    return _api(user, name, result, *args)


def _api(library, name, result, *args):
    func = getattr(library, name)
    func.restype, func.argtypes = result, args
    return func


find = api("FindWindowW", w.HWND, w.LPCWSTR, w.LPCWSTR)
foreground = api("GetForegroundWindow", w.HWND)
minimized = api("IsIconic", w.BOOL, w.HWND)
client_rect = api("GetClientRect", w.BOOL, w.HWND, c.POINTER(w.RECT))
window_rect = api("GetWindowRect", w.BOOL, w.HWND, c.POINTER(w.RECT))
to_screen = api("ClientToScreen", w.BOOL, w.HWND, c.POINTER(w.POINT))
key_state = api("GetAsyncKeyState", c.c_short, c.c_int)
thread_dpi = api("SetThreadDpiAwarenessContext", w.HANDLE, w.HANDLE)
window_pid = api("GetWindowThreadProcessId", w.DWORD, w.HWND, c.POINTER(w.DWORD))


class EmptyCaptureError(RuntimeError):
    pass


def _integrity(pid):
    kernel = c.WinDLL("kernel32", use_last_error=True)
    security = c.WinDLL("advapi32", use_last_error=True)
    open_process = _api(kernel, "OpenProcess", w.HANDLE, w.DWORD, w.BOOL, w.DWORD)
    close = _api(kernel, "CloseHandle", w.BOOL, w.HANDLE)
    open_token = _api(security, "OpenProcessToken", w.BOOL, w.HANDLE, w.DWORD, c.POINTER(w.HANDLE))
    token_info = _api(security, "GetTokenInformation", w.BOOL, w.HANDLE, c.c_int,
                      c.c_void_p, w.DWORD, c.POINTER(w.DWORD))
    count = _api(security, "GetSidSubAuthorityCount", c.POINTER(c.c_ubyte), c.c_void_p)
    part = _api(security, "GetSidSubAuthority", c.POINTER(w.DWORD), c.c_void_p, w.DWORD)
    process = open_process(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not process:
        raise c.WinError(c.get_last_error())
    token, size = w.HANDLE(), w.DWORD()
    try:
        if not open_token(process, 8, c.byref(token)):  # TOKEN_QUERY
            raise c.WinError(c.get_last_error())
        token_info(token, 25, None, 0, c.byref(size))  # TokenIntegrityLevel
        if not size.value:
            raise c.WinError(c.get_last_error())
        label = c.create_string_buffer(size.value)
        if not token_info(token, 25, label, size, c.byref(size)):
            raise c.WinError(c.get_last_error())
        sid = c.c_void_p.from_buffer(label).value
        return part(sid, count(sid)[0] - 1)[0]
    finally:
        if token:
            close(token)
        close(process)


def check_input_integrity(hwnd):
    pid = w.DWORD()
    if not window_pid(hwnd, c.byref(pid)):
        raise c.WinError(c.get_last_error())
    source, target = _integrity(os.getpid()), _integrity(pid.value)
    if target > source:
        raise RuntimeError(f"Input not armed: target integrity {target:#x} exceeds "
                           f"executor integrity {source:#x}. Read-only preview is available.")


def _client_image(hwnd, image):
    client, window, origin = w.RECT(), w.RECT(), w.POINT()
    if not (client_rect(hwnd, client) and window_rect(hwnd, window) and to_screen(hwnd, origin)):
        raise c.WinError(c.get_last_error())
    size = client.right, client.bottom
    if image.size != size:
        if image.size != (window.right-window.left, window.bottom-window.top):
            raise RuntimeError(f"Unexpected window capture dimensions: {image.size}.")
        x, y = origin.x-window.left, origin.y-window.top
        image = image.crop((x, y, x+size[0], y+size[1]))
    if not image.getbbox():
        raise EmptyCaptureError(
            "Empty or black capture. Check the target window and display mode."
        )
    return image


@contextmanager
def window_frames(hwnd):
    from windows_capture import WindowsCapture

    if not hwnd or minimized(hwnd):
        raise RuntimeError("Select a restored target window before capture.")
    source = WindowsCapture(window_hwnd=hwnd, cursor_capture=False)
    condition = Condition()
    waiting = closed = False
    image = None

    @source.event
    def on_frame_arrived(frame, control):
        nonlocal image, waiting
        with condition:
            if waiting:
                image = Image.frombytes("RGB", (frame.width, frame.height),
                                        frame.frame_buffer.tobytes(), "raw", "BGRX")
                waiting = False
                condition.notify_all()

    @source.event
    def on_closed():
        nonlocal closed
        with condition:
            closed = True
            condition.notify_all()

    def grab():
        nonlocal waiting
        if minimized(hwnd):
            raise RuntimeError("Restore the target window before capture.")
        with condition:
            waiting = True
            if not condition.wait_for(lambda: closed or not waiting, timeout=5):
                raise TimeoutError("No fresh Windows Graphics Capture frame within 5 seconds.")
            if closed:
                raise RuntimeError("The target capture session closed.")
            return _client_image(hwnd, image)

    control = source.start_free_threaded()
    try:
        yield grab
    finally:
        control.stop()
