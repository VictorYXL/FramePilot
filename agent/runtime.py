"""Bounded, latest-only asynchronous control. All timestamps use a monotonic clock."""

import threading
from collections import deque
from dataclasses import dataclass
from time import monotonic, sleep


@dataclass(frozen=True)
class Timing:
    history: tuple = (0.180, 0.120, 0.060, 0.0)
    slot: float = 0.020  # Model time axis only; never a scheduling period.
    timeout: float = 6.0
    stall: float = 0.8


def run(capture, infer, act, guard, cancel, log, timing=Timing()):
    """infer(history) -> a chunk. act(row, observation_time, generation) returns True on completion."""
    start = monotonic()
    stop = threading.Event()
    cond = threading.Condition()
    frames = deque()
    errors = []
    latest = None
    ready = threading.Event()
    plans = log.setdefault("plans", [])
    log["ticks"] = []

    def worker(fn):
        try:
            fn()
        except Exception as exc:
            with cond:
                errors.append(exc)
                ready.set()
                stop.set()
                cond.notify_all()

    def camera():
        while not stop.is_set():
            begin = monotonic()
            guard()
            frame = capture()
            guard()
            with cond:
                frames.append((begin, frame))
                while len(frames) > 1 and frames[1][0] <= begin - max(timing.history):
                    frames.popleft()
                cond.notify_all()
            sleep(0)  # Yield to the consumer even for a nonblocking capture source.

    def policy():
        nonlocal latest
        previous = -1.0
        while not stop.is_set():
            with cond:
                cond.wait_for(
                    lambda: stop.is_set() or (frames and frames[-1][0] > previous),
                    timeout=0.05,
                )
                if stop.is_set():
                    return
                if not frames or frames[-1][0] <= previous:
                    continue
                previous = frames[-1][0]
                selected = [
                    next(
                        (x for x in reversed(frames) if x[0] <= previous - delay),
                        frames[0],
                    )
                    for delay in timing.history
                ]
            begin = monotonic()
            chunk = infer([x[1] for x in selected])
            end = monotonic()
            if not len(chunk):
                raise ValueError("Empty action chunk")
            with cond:
                plans.append(
                    dict(
                        observed=previous - start,
                        ms=(end - begin) * 1000,
                        ready=end - start,
                        history=[x[0] - start for x in selected],
                        chunk=chunk,
                    )
                )
                latest = (len(plans), previous, chunk)
                cond.notify_all()
                ready.set()

    threads = [
        threading.Thread(target=worker, args=(fn,), daemon=True)
        for fn in (camera, policy)
    ]
    for t in threads:
        t.start()
    try:
        deadline = start + timing.timeout
        last = 0
        while True:
            ready.wait(0.01)
            if cancel.is_set():
                raise InterruptedError("已取消")
            guard()
            with cond:
                if errors:
                    raise errors[0]
                ready.clear()
                plan = latest
            now = monotonic()
            if now >= deadline:
                raise TimeoutError("任务超时，停止发送")
            if now - (plan[1] if plan else start) > timing.stall:
                raise TimeoutError("采集或推理超时")
            if plan is None or plan[0] == last:
                continue
            last, stamp, chunk = plan
            i = int((now - stamp) / timing.slot)
            if 0 <= i < len(chunk):
                log["ticks"].append([now - start, last, i])
                if act(chunk[i], stamp, last):
                    return
    finally:
        stop.set()
        with cond:
            cond.notify_all()
        for t in threads:
            t.join()
        log["runtime_s"] = monotonic() - start
