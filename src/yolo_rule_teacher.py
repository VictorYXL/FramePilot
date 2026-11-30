import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math
import tempfile
from pathlib import Path
import time

from PIL import Image, ImageDraw

from actions import ActionStep
from pico_io import PicoExecutor
from windows_io import (
    EmptyCaptureError, check_input_integrity, find, foreground, key_state,
    thread_dpi, window_frames,
)

HEAD_POINT_FRACTION = .12
HEAD_POINT_X_FRACTION = .48
BODY_POINT_FRACTION = .34
PX_PER_MOUSE_COUNT_X = 1.156
PX_PER_MOUSE_COUNT_Y = 1.03
YOLO_IMAGE_SIZE = 640
DEFAULT_CONFIDENCE_THRESHOLD = .25
DEFAULT_NMS_IOU_THRESHOLD = .7
HIGH_CONFIDENCE_THRESHOLD = .25
FALLBACK_IMAGE_SIZE = 960
FALLBACK_CONFIDENCE_THRESHOLD = .03
LOW_CONFIDENCE_RESCUE_DISTANCE_PX = 80
LOW_CONFIDENCE_CONFIRMATION_FRAMES = 2
LOW_CONFIDENCE_MATCH_RADIUS_PX = 48
FIRE_ALIGNMENT_TOLERANCE_PX = 10


@dataclass(frozen=True)
class PersonBox:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float

    @property
    def center(self):
        return (self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2

    @property
    def aim_point(self):
        return self.aim_point_at(HEAD_POINT_FRACTION, HEAD_POINT_X_FRACTION)

    def aim_point_at(self, fraction, x_fraction=.5):
        return (
            self.x1 + x_fraction * (self.x2 - self.x1),
            self.y1 + fraction * (self.y2 - self.y1),
        )

    @property
    def width(self):
        return self.x2 - self.x1

    @property
    def height(self):
        return self.y2 - self.y1


def filter_detections(detections, width, height, *, exclude_crosshair_artifacts=False):
    eligible = []
    for box in detections:
        area = box.width * box.height
        if (box.width <= 0 or box.height <= 0
                or box.width / width > .12
                or box.height / height > .25
                or area / (width * height) > .03
                or box.center[1] / height < .2
                or box.center[1] / height > .75):
            continue
        if (exclude_crosshair_artifacts and box.confidence < .1
                and box.width <= width * .022 and box.height <= height * .055
                and box.x1 <= width / 2 <= box.x2
                and box.y1 <= height / 2 <= box.y2):
            continue
        eligible.append(box)
    return eligible


def nearest_target(detections, crosshair, aim_point_fraction, aim_point_x_fraction):
    if not detections:
        return None
    return min(
        detections,
        key=lambda box: math.dist(
            box.aim_point_at(aim_point_fraction, aim_point_x_fraction), crosshair
        ),
    )


def select_target_candidate(
    primary_detections, rescue_detections, fallback_detections,
    crosshair, aim_point_fraction, aim_point_x_fraction,
):
    primary_target = nearest_target(
        primary_detections, crosshair, aim_point_fraction, aim_point_x_fraction
    )
    if (
        primary_target is not None
        and math.dist(
            primary_target.aim_point_at(aim_point_fraction, aim_point_x_fraction),
            crosshair,
        ) <= LOW_CONFIDENCE_RESCUE_DISTANCE_PX
    ):
        return (
            primary_target,
            primary_detections,
            "primary_640",
        )

    candidates = list(dict.fromkeys(
        (*primary_detections, *rescue_detections, *fallback_detections)
    ))
    target = nearest_target(
        candidates, crosshair, aim_point_fraction, aim_point_x_fraction
    )
    if target is None:
        return None, [], "none"
    if target in primary_detections:
        source = "primary_640"
    elif target in rescue_detections:
        source = "rescue_640_low_confidence"
    else:
        source = "fallback_960"
    return target, candidates, source


class LowConfidenceTargetGate:
    def __init__(
        self,
        confirmation_frames=LOW_CONFIDENCE_CONFIRMATION_FRAMES,
        match_radius_px=LOW_CONFIDENCE_MATCH_RADIUS_PX,
        missing_frames=2,
        confirm_across_sources=False,
    ):
        self.confirmation_frames = confirmation_frames
        self.match_radius_px = match_radius_px
        self.missing_frames = missing_frames
        self.confirm_across_sources = confirm_across_sources
        self.pending_target = None
        self.pending_frames = 0
        self.pending_source = None
        self.active = False
        self.active_source = None
        self.active_target = None
        self.missing = 0

    def reset(self):
        self.pending_target = None
        self.pending_frames = 0
        self.pending_source = None
        self.active = False
        self.active_source = None
        self.active_target = None
        self.missing = 0

    def observe(
        self, target, aim_point_fraction=HEAD_POINT_FRACTION,
        aim_point_x_fraction=HEAD_POINT_X_FRACTION, source=None,
    ):
        if target is None:
            self.pending_target = None
            self.pending_frames = 0
            self.pending_source = None
            if self.active:
                self.missing += 1
                if self.missing >= self.missing_frames:
                    self.reset()
            return None, "missing"

        self.missing = 0
        if self.active:
            same_location = (
                self.active_target is not None
                and math.dist(
                    self.active_target.aim_point_at(aim_point_fraction, aim_point_x_fraction),
                    target.aim_point_at(aim_point_fraction, aim_point_x_fraction),
                ) <= self.match_radius_px
            )
            if source == self.active_source or (self.confirm_across_sources and same_location):
                self.active_source = source
                self.active_target = target
                return target, "confirmed"
            self.active = False
            self.pending_target = None
            self.pending_frames = 0
            self.pending_source = None

        if (
            self.pending_target is not None
            and (source == self.pending_source or self.confirm_across_sources)
            and math.dist(
                self.pending_target.aim_point_at(
                    aim_point_fraction, aim_point_x_fraction
                ),
                target.aim_point_at(aim_point_fraction, aim_point_x_fraction),
            ) <= self.match_radius_px
        ):
            self.pending_frames += 1
        else:
            self.pending_target = target
            self.pending_frames = 1
            self.pending_source = source

        if self.pending_frames >= self.confirmation_frames:
            self.active = True
            self.active_source = source
            self.active_target = target
            self.pending_target = None
            self.pending_frames = 0
            self.pending_source = None
            return target, "confirmed"
        return None, "confirming"


def aim_within_fire_tolerance(error_x, error_y):
    return (
        error_x is not None
        and error_y is not None
        and abs(error_x) <= FIRE_ALIGNMENT_TOLERANCE_PX
        and abs(error_y) <= FIRE_ALIGNMENT_TOLERANCE_PX
    )


class ContinuousFireGate:
    def __init__(self, *, missing_frames=3, retry_interval=.5):
        self.missing_frames = missing_frames
        self.retry_interval = retry_interval
        self.shots_fired = 0
        self.missing = 0
        self.target_loss_events = 0
        self.next_fire_at = 0

    def observe(self, target_visible, now):
        if not target_visible:
            self.missing += 1
            if self.missing == self.missing_frames:
                self.target_loss_events += 1
                return "target_not_detected"
            if self.missing > self.missing_frames:
                return "searching"
            return "aiming"
        self.missing = 0
        return "fire" if now >= self.next_fire_at else "cooldown"

    def register_fire(self, now):
        self.shots_fired += 1
        self.next_fire_at = now + self.retry_interval


class SearchSweep:
    def __init__(self, step_counts=120, right_steps=8, left_steps=16, *, repeat=False, retry_interval=2.0):
        self.step_counts = step_counts
        self.deltas = (step_counts,) * right_steps + (-step_counts,) * left_steps
        if repeat:
            balance = right_steps - left_steps
            self.deltas += ((-step_counts if balance > 0 else step_counts),) * abs(balance)
        self.repeat = repeat
        self.retry_interval = retry_interval
        self.index = 0
        self.retry_at = None

    def reset(self):
        self.index = 0
        self.retry_at = None

    def next_delta(self, now=None):
        if self.index >= len(self.deltas):
            if not self.repeat:
                return None
            if now is None:
                now = time.monotonic()
            if self.retry_at is None:
                self.retry_at = now + self.retry_interval
            if now < self.retry_at:
                return 0
            self.reset()
        delta = self.deltas[self.index]
        self.index += 1
        return delta


def proportional_delta(error_px, px_per_count, gain=1.0, max_counts=2000, deadband_px=5):
    if abs(error_px) <= deadband_px:
        return 0
    raw = gain * error_px / px_per_count
    return max(-max_counts, min(max_counts, round(raw)))


def horizontal_calibration_matches(size):
    return size[0] == 1920 and abs(size[1] - 1080) <= 1


def grab_nonempty_frame(grab, attempts=3, retry_delay=.05):
    for attempt in range(attempts):
        try:
            return grab()
        except EmptyCaptureError as exc:
            if attempt + 1 == attempts:
                raise RuntimeError(
                    f"Capture remained empty or black after {attempts} fresh frames. "
                    "Restore the game, keep it focused, and use windowed or borderless mode."
                ) from exc
            print("Black capture; waiting for the next game frame.", flush=True)
            time.sleep(retry_delay)
    raise AssertionError("Capture retry loop ended unexpectedly.")


def wait_for_range_start(hwnd, title):
    was_down = bool(key_state(0x77) & 0x8000)
    print("READY: confirm you are in the practice range, then tap F8. Hold F12 to cancel.", flush=True)
    while True:
        if key_state(0x7B) & 0x8000 or find(None, title) != hwnd:
            raise RuntimeError("Cancelled before start: F12 held or target window changed.")
        is_down = bool(key_state(0x77) & 0x8000)
        if is_down and not was_down and foreground() == hwnd:
            return
        was_down = is_down
        time.sleep(.015)


def prepare_external_policy(model, start_file, ready_file, stop_file, hwnd, title,
                            confidence, nms_iou):
    image = Image.new("RGB", (1920, 1080))
    print("Warming YOLO at 640 and 960 before F8; no input is sent.", flush=True)
    for size, threshold in ((YOLO_IMAGE_SIZE, confidence),
                            (FALLBACK_IMAGE_SIZE, FALLBACK_CONFIDENCE_THRESHOLD)):
        model.predict(image, conf=threshold, imgsz=size, iou=nms_iou, classes=[0], verbose=False)
    ready_file.write_text("ready\n", encoding="utf-8")
    while not start_file.exists():
        if stop_file.exists() or key_state(0x7B) & 0x8000 or find(None, title) != hwnd:
            print("Policy preparation cancelled.", flush=True)
            return False
        time.sleep(.015)
    _guard(hwnd, title, stop_file)
    return True


def save_overlay(
    image, detections, target, center, path,
    aim_fraction=HEAD_POINT_FRACTION, aim_x_fraction=HEAD_POINT_X_FRACTION,
):
    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)
    sx, sy = image.width / max(1, center[0] * 2), image.height / max(1, center[1] * 2)
    for box in detections:
        color = "lime" if box is target else "yellow"
        rect = (box.x1 * sx, box.y1 * sy, box.x2 * sx, box.y2 * sy)
        draw.rectangle(rect, outline=color, width=2)
        point = box.aim_point_at(aim_fraction, aim_x_fraction)
        px, py = point[0] * sx, point[1] * sy
        draw.ellipse((px - 4, py - 4, px + 4, py + 4), outline=color, width=2)
    cx, cy = center
    draw.line((cx - 10, cy, cx + 10, cy), fill="red", width=2)
    draw.line((cx, cy - 10, cx, cy + 10), fill="red", width=2)
    overlay.save(path, format="JPEG", quality=90)


def main():
    parser = argparse.ArgumentParser(
        description="Preview or run bounded 2D YOLO corrections in the VALORANT practice range."
    )
    parser.add_argument("--window", default="VALORANT  ", help="Exact top-level window title")
    parser.add_argument("--weights", type=Path,
                        default=Path(__file__).resolve().parents[2] / "models" / "YOLO" / "yolo11n.pt")
    parser.add_argument("--record-dir", type=Path)
    parser.add_argument("--external-stop-file", type=Path,
                        help="Stop when this file appears")
    parser.add_argument("--external-start-file", type=Path)
    parser.add_argument("--external-ready-file", type=Path)
    parser.add_argument("--log-commands", action="store_true",
                        help="Record acknowledged Pico commands and their timestamps")
    parser.add_argument("--filter-crosshair-artifacts", action="store_true",
                        help="Reject small low-confidence detections around the crosshair")
    parser.add_argument("--continuous-collection", action="store_true",
                        help="Pause search to confirm candidates and retry empty sweeps until stopped")
    parser.add_argument("--duration", type=float, help="Required for execution; preview defaults to 10 seconds")
    parser.add_argument("--execute", action="store_true", help="Send bounded 2D Pico movements")
    parser.add_argument("--practice-range", action="store_true",
                        help="Acknowledge this is the official practice range, not a live match")
    parser.add_argument("--fire-until-lost", action="store_true",
                        help="Keep firing at a visible target until it is lost")
    parser.add_argument("--aim-point", choices=("head", "body"), default="head",
                        help="Aim at the estimated head point or person-box center")
    parser.add_argument("--confidence-threshold", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD,
                        help="YOLO confidence threshold (0-1; default: 0.25)")
    parser.add_argument("--nms-iou-threshold", type=float, default=DEFAULT_NMS_IOU_THRESHOLD,
                        help="YOLO NMS IoU threshold (0-1; default: 0.7)")
    parser.add_argument("--port", help="Pico serial port, e.g. COM4")
    parser.add_argument("--pico-sdk", type=Path,
                        default=Path(__file__).resolve().parents[2] / "tools" / "partner" / "va-input-sim-for-rd")
    args = parser.parse_args()

    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration must be finite and positive")
    if not math.isfinite(args.confidence_threshold) or not 0 < args.confidence_threshold <= 1:
        parser.error("--confidence-threshold must be in (0, 1]")
    if not math.isfinite(args.nms_iou_threshold) or not 0 < args.nms_iou_threshold <= 1:
        parser.error("--nms-iou-threshold must be in (0, 1]")
    if args.fire_until_lost and not args.execute:
        parser.error("--fire-until-lost requires --execute")
    if args.continuous_collection and not args.fire_until_lost:
        parser.error("--continuous-collection requires --fire-until-lost")
    if (args.external_stop_file or args.external_start_file or args.external_ready_file or args.log_commands) and not args.execute:
        parser.error("External controls and --log-commands require --execute")
    if bool(args.external_start_file) != bool(args.external_ready_file) or (args.external_start_file and not args.external_stop_file):
        parser.error("External start and ready files must be supplied together with a stop file")
    if args.execute:
        if not args.practice_range:
            parser.error("--execute requires --practice-range")
        if not args.port:
            parser.error("--execute requires --port")
        if args.duration is None:
            parser.error("--execute requires --duration")
        if args.duration > 60 and args.external_stop_file is None:
            parser.error("Live execution is capped at 60 seconds")
    elif args.duration is None:
        args.duration = 10
    if not args.weights.is_file():
        parser.error(f"YOLO weights not found: {args.weights}")
    if not thread_dpi(-4):
        parser.error("Cannot initialize per-monitor DPI handling")

    hwnd = find(None, args.window)
    if not hwnd:
        parser.error(f"Window not found: {args.window!r}")
    if args.execute:
        check_input_integrity(hwnd)

    record_dir = args.record_dir or (
        Path(tempfile.gettempdir()) / "FramePilot" / "yolo-rule-runs"
        / datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    record_dir.mkdir(parents=True, exist_ok=False)
    trace_path = record_dir / "trace.jsonl"
    config = {
        "mode": "horizontal-only preview" if not args.execute else "practice-range 2D correction",
        "window_title": args.window,
        "weights": str(args.weights.resolve()),
        "class_id": 0,
        "aim_point": args.aim_point,
        "aim_point_y_fraction": (
            HEAD_POINT_FRACTION if args.aim_point == "head" else BODY_POINT_FRACTION
        ),
        "aim_point_x_fraction": (
            HEAD_POINT_X_FRACTION if args.aim_point == "head" else .5
        ),
        "target_selection": (
            "nearest eligible 640 aim point every frame; confidence does not rank "
            "eligible candidates; no identity lock"
        ),
        "target_miss_tolerance_frames": 3,
        "confidence_threshold": args.confidence_threshold,
        "image_size": YOLO_IMAGE_SIZE,
        "high_confidence_threshold": HIGH_CONFIDENCE_THRESHOLD,
        "fallback_image_size": FALLBACK_IMAGE_SIZE,
        "fallback_confidence_threshold": FALLBACK_CONFIDENCE_THRESHOLD,
        "low_confidence_rescue_distance_px": LOW_CONFIDENCE_RESCUE_DISTANCE_PX,
        "low_confidence_confirmation_frames": LOW_CONFIDENCE_CONFIRMATION_FRAMES,
        "low_confidence_match_radius_px": LOW_CONFIDENCE_MATCH_RADIUS_PX,
        "confirm_low_confidence_across_sources": args.continuous_collection,
        "pause_search_for_confirmation": args.continuous_collection,
        "filter_crosshair_artifacts": args.filter_crosshair_artifacts,
        "timestamps": {
            "frame_received_qpc_ns": "QPC when the policy receives the frame, not its display time",
            "decision_qpc_ns": "QPC after inference and before action",
            "command_qpc_ns": "QPC immediately before sending and after serial acknowledgement",
            "timestamp_monotonic_ns": "legacy Python monotonic clock; not necessarily QPC",
        },
        "fallback_policy": (
            "when the nearest 640 candidate is missing or over 80px away, "
            "retry 640 at lower confidence; use 960 only if that candidate "
            "is still missing or over 80px away"
        ),
        "nms_iou_threshold": args.nms_iou_threshold,
        "px_per_mouse_count_x": PX_PER_MOUSE_COUNT_X,
        "px_per_mouse_count_y": PX_PER_MOUSE_COUNT_Y,
        "proportional_gain_x": 1.0,
        "proportional_gain_y": 1.0,
        "max_mouse_step_counts_x": 2000,
        "max_mouse_step_counts_y": 2000,
        "deadband_px_x": 5,
        "deadband_px_y": 5,
        "decision_period_ms": 100,
        "fire_alignment_frames": 1,
        "fire_alignment_tolerance_px": FIRE_ALIGNMENT_TOLERANCE_PX,
        "vertical_control_enabled": True,
        "fire_enabled": args.fire_until_lost,
        "fire_policy": (
            "select nearest qualified target every frame; lower 640 confidence "
            "when no nearby candidate exists, then use 960 if still needed; "
            "confirm low-confidence candidates "
            "across two frames; reobserve after movement and fire within aim tolerance"
        ),
        "retry_interval_seconds": .5,
        "search_sweep_counts": [120] * 8 + [-120] * 16 + ([120] * 8 if args.continuous_collection else []),
        "stop_after_empty_sweep": not args.continuous_collection,
        "empty_sweep_retry_seconds": 2.0 if args.continuous_collection else None,
        "execution_enabled": args.execute,
        "duration_seconds": args.duration,
    }
    (record_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    if args.external_start_file and not prepare_external_policy(
        model, args.external_start_file, args.external_ready_file, args.external_stop_file,
        hwnd, args.window, args.confidence_threshold, args.nms_iou_threshold,
    ):
        return
    commands = (record_dir / "command_events.jsonl").open("x", encoding="utf-8") if args.log_commands else nullcontext(None)
    with trace_path.open("x", encoding="utf-8") as trace, window_frames(hwnd) as grab, commands as command_trace:
        pico = PicoExecutor.open(args.port, args.pico_sdk) if args.execute else None
        try:
            if args.execute and args.external_stop_file is None:
                wait_for_range_start(hwnd, args.window)
            if args.execute:
                _guard(hwnd, args.window, args.external_stop_file)
            image = grab_nonempty_frame(grab)
            if args.execute and not horizontal_calibration_matches(image.size):
                raise RuntimeError(
                    f"Horizontal calibration is for 1920x1080; current capture is {image.width}x{image.height}."
                )
            deadline = time.monotonic() + args.duration
            aim_fraction = HEAD_POINT_FRACTION if args.aim_point == "head" else BODY_POINT_FRACTION
            aim_x_fraction = HEAD_POINT_X_FRACTION if args.aim_point == "head" else .5
            fire_gate = (
                ContinuousFireGate() if args.fire_until_lost else None
            )
            low_confidence_gate = LowConfidenceTargetGate(
                confirm_across_sources=args.continuous_collection
            )
            search_sweep = SearchSweep(repeat=args.continuous_collection)
            step = 0
            fire_msg = (
                "; choose the nearest target every frame and fire when aligned"
                if args.fire_until_lost else "; fire is disabled"
            )
            print(f"Recording to {record_dir}; duration={args.duration:g}s{fire_msg}.", flush=True)
            while time.monotonic() < deadline:
                started = time.monotonic()
                if args.execute and (
                    key_state(0x7B) & 0x8000
                    or find(None, args.window) != hwnd
                    or foreground() != hwnd
                    or (args.external_stop_file is not None and args.external_stop_file.exists())
                ):
                    print("Stopped: F12 held, target changed, or game lost focus.", flush=True)
                    break

                image = grab_nonempty_frame(grab)
                frame_received_qpc_ns = time.perf_counter_ns()
                width, height = image.size
                center = (width / 2, height / 2)
                inference_start = time.perf_counter()
                result = model.predict(
                    image,
                    conf=args.confidence_threshold,
                    imgsz=YOLO_IMAGE_SIZE,
                    iou=args.nms_iou_threshold,
                    classes=[0],
                    verbose=False,
                )[0]
                detections = [
                    PersonBox(*map(float, box.xyxy[0].tolist()), float(box.conf[0]))
                    for box in result.boxes
                ]
                primary_eligible = filter_detections(
                    detections, width, height, exclude_crosshair_artifacts=args.filter_crosshair_artifacts
                )
                primary_target = nearest_target(
                    primary_eligible, center, aim_fraction, aim_x_fraction
                )
                primary_distance = (
                    math.dist(
                        primary_target.aim_point_at(aim_fraction, aim_x_fraction),
                        center,
                    )
                    if primary_target is not None else None
                )
                rescue_640_attempted = (
                    primary_distance is None
                    or primary_distance > LOW_CONFIDENCE_RESCUE_DISTANCE_PX
                )
                rescue_640_detections = []
                rescue_640_eligible = []
                rescue_640_inference_ms = 0
                if rescue_640_attempted:
                    rescue_start = time.perf_counter()
                    rescue_result = model.predict(
                        image,
                        conf=FALLBACK_CONFIDENCE_THRESHOLD,
                        imgsz=YOLO_IMAGE_SIZE,
                        iou=args.nms_iou_threshold,
                        classes=[0],
                        verbose=False,
                    )[0]
                    rescue_640_detections = [
                        PersonBox(*map(float, box.xyxy[0].tolist()), float(box.conf[0]))
                        for box in rescue_result.boxes
                    ]
                    rescue_640_eligible = filter_detections(
                        rescue_640_detections, width, height,
                        exclude_crosshair_artifacts=args.filter_crosshair_artifacts,
                    )
                    rescue_640_inference_ms = (
                        time.perf_counter() - rescue_start
                    ) * 1000
                rescue_target = nearest_target(
                    rescue_640_eligible, center, aim_fraction, aim_x_fraction
                )
                rescue_distance = (
                    math.dist(
                        rescue_target.aim_point_at(aim_fraction, aim_x_fraction),
                        center,
                    )
                    if rescue_target is not None else None
                )
                fallback_detections = []
                fallback_eligible = []
                fallback_inference_ms = 0
                fallback_attempted = (
                    rescue_640_attempted
                    and (
                        rescue_distance is None
                        or rescue_distance > LOW_CONFIDENCE_RESCUE_DISTANCE_PX
                    )
                )
                if fallback_attempted:
                    fallback_start = time.perf_counter()
                    fallback_result = model.predict(
                        image,
                        conf=FALLBACK_CONFIDENCE_THRESHOLD,
                        imgsz=FALLBACK_IMAGE_SIZE,
                        iou=args.nms_iou_threshold,
                        classes=[0],
                        verbose=False,
                    )[0]
                    fallback_detections = [
                        PersonBox(*map(float, box.xyxy[0].tolist()), float(box.conf[0]))
                        for box in fallback_result.boxes
                    ]
                    fallback_eligible = filter_detections(
                        fallback_detections, width, height,
                        exclude_crosshair_artifacts=args.filter_crosshair_artifacts,
                    )
                    fallback_inference_ms = (
                        time.perf_counter() - fallback_start
                    ) * 1000
                candidate, eligible, candidate_source = select_target_candidate(
                    primary_eligible,
                    rescue_640_eligible,
                    fallback_eligible,
                    center,
                    aim_fraction,
                    aim_x_fraction,
                )
                if candidate is not None and candidate.confidence >= HIGH_CONFIDENCE_THRESHOLD:
                    target = candidate
                    low_confidence_gate.reset()
                    low_confidence_status = "high_confidence"
                else:
                    target, low_confidence_status = low_confidence_gate.observe(
                        candidate, aim_fraction, aim_x_fraction, candidate_source
                    )
                if target is not None:
                    search_sweep.reset()
                inference_ms = (time.perf_counter() - inference_start) * 1000
                if target:
                    aim_x, aim_y = target.aim_point_at(aim_fraction, aim_x_fraction)
                    error_x, error_y = aim_x - center[0], aim_y - center[1]
                    dx = proportional_delta(error_x, PX_PER_MOUSE_COUNT_X)
                    dy = proportional_delta(error_y, PX_PER_MOUSE_COUNT_Y)
                    if aim_within_fire_tolerance(error_x, error_y):
                        dx = dy = 0
                else:
                    aim_x = aim_y = error_x = error_y = None
                    dx = dy = 0
                fire_state = None
                confirming_candidate = args.continuous_collection and low_confidence_status == "confirming"
                if fire_gate is not None:
                    fire_state = ("confirming" if confirming_candidate else
                                  fire_gate.observe(target is not None, time.monotonic()))
                searching = False
                search_exhausted = False
                search_waiting = False
                if (args.execute and fire_gate is not None and target is None
                        and not confirming_candidate
                        and fire_gate.missing >= fire_gate.missing_frames):
                    search_dx = search_sweep.next_delta()
                    if search_dx is None:
                        search_exhausted = True
                    elif search_dx == 0:
                        search_waiting = True
                    else:
                        dx = search_dx
                        searching = True
                fire_deferred_for_alignment = (
                    fire_state == "fire" and not aim_within_fire_tolerance(error_x, error_y)
                )
                fire_ready = fire_state == "fire" and not fire_deferred_for_alignment
                if fire_deferred_for_alignment:
                    fire_state = "aiming"
                if fire_ready:
                    dx = dy = 0

                frame_path = record_dir / f"{step:06d}.jpg"
                overlay_path = record_dir / f"{step:06d}_overlay.jpg"
                image.save(frame_path, format="JPEG", quality=90)
                save_overlay(
                    image, eligible, target, center, overlay_path, aim_fraction, aim_x_fraction
                )
                record = {
                    "step": step,
                    "timestamp_monotonic_ns": time.monotonic_ns(),
                    "frame_received_qpc_ns": frame_received_qpc_ns,
                    "decision_qpc_ns": time.perf_counter_ns(),
                    "frame": frame_path.name,
                    "overlay": overlay_path.name,
                    "image_size": [width, height],
                    "inference_ms": round(inference_ms, 2),
                    "primary_inference_ms": round(
                        inference_ms - rescue_640_inference_ms - fallback_inference_ms,
                        2,
                    ),
                    "rescue_640_inference_ms": round(rescue_640_inference_ms, 2),
                    "fallback_inference_ms": round(fallback_inference_ms, 2),
                    "detections": [asdict(box) for box in detections],
                    "rescue_640_detections": [
                        asdict(box) for box in rescue_640_detections
                    ],
                    "fallback_detections": [
                        asdict(box) for box in fallback_detections
                    ],
                    "eligible_count": len(eligible),
                    "primary_eligible_count": len(primary_eligible),
                    "rescue_640_eligible_count": len(rescue_640_eligible),
                    "fallback_eligible_count": len(fallback_eligible),
                    "rescue_640_attempted": rescue_640_attempted,
                    "fallback_attempted": fallback_attempted,
                    "candidate_source": candidate_source,
                    "candidate_target": asdict(candidate) if candidate else None,
                    "low_confidence_status": low_confidence_status,
                    "selected_target": asdict(target) if target else None,
                    "aim_point_px": [aim_x, aim_y] if target else None,
                    "crosshair_error_px": [error_x, error_y] if target else None,
                    "requested_mouse_counts": [dx, dy],
                    "executed": False,
                    "fire_enabled": args.fire_until_lost,
                    "fire_status": fire_state,
                    "fire_ready": fire_ready,
                    "fire_deferred_for_alignment": fire_deferred_for_alignment,
                    "shots_fired": fire_gate.shots_fired if fire_gate else 0,
                    "target_loss_events": fire_gate.target_loss_events if fire_gate else 0,
                    "searching": searching,
                    "search_waiting": search_waiting,
                    "search_sweep_step": search_sweep.index if searching else None,
                }
                actions = []
                if args.execute and (dx or dy):
                    actions.append(ActionStep(10_000, dx=dx, dy=dy))
                    record["executed"] = True
                if args.execute and fire_state == "fire":
                    actions.extend((
                        ActionStep(50_000, held_keys=("LB",)),
                        ActionStep(50_000),
                    ))
                if args.execute and actions:
                    def log_command(event):
                        command_trace.write(json.dumps(event) + "\n")
                        command_trace.flush()

                    pico.execute(tuple(actions), lambda: _guard(hwnd, args.window, args.external_stop_file),
                                 on_action=log_command if command_trace is not None else None)
                    record["input_sent"] = True

                stop_after_record = False
                if fire_state == "fire":
                    fire_gate.register_fire(time.monotonic())
                    record["fire_click_sent"] = True
                    record["shots_fired"] = fire_gate.shots_fired
                    print(
                        f"Sent short click ({fire_gate.shots_fired} total).",
                        flush=True,
                    )
                elif fire_state == "target_not_detected":
                    record["fire_result"] = "no target detected for three frames; searching"
                    print("No target detected for three frames; starting search.", flush=True)
                if search_exhausted:
                    record["search_result"] = "no target found after a left-right sweep"
                    print("No target found after a left-right sweep; stopping early.", flush=True)
                    stop_after_record = True
                line = json.dumps(record)
                print(line, flush=True)
                trace.write(line + "\n")
                trace.flush()
                step += 1
                if stop_after_record:
                    break

                remaining = .1 - (time.monotonic() - started)
                while remaining > 0:
                    if args.execute:
                        _guard(hwnd, args.window, args.external_stop_file)
                    time.sleep(min(.01, remaining))
                    remaining = .1 - (time.monotonic() - started)
        finally:
            if pico is not None:
                try:
                    pico.release_all()
                finally:
                    pico.serial.close()


def _guard(hwnd, title, stop_file=None):
    if (key_state(0x7B) & 0x8000 or find(None, title) != hwnd or foreground() != hwnd
            or (stop_file is not None and stop_file.exists())):
        raise RuntimeError("Stopped: F12 held, target changed, or game lost focus.")


if __name__ == "__main__":
    main()
