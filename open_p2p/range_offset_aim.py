"""Aim-only diagnostic for the 1920x1080 static-robot practice range."""

import math
import cv2
import numpy as np
import torch
from ultralytics import YOLO

from actions import ActionStep
from compare_range_offset import probe
from train_trace_bc import preprocess_frame
import yolo_rule_teacher as teacher


def has_range_outline(rgb, box):
    # This diagnostic is specific to the yellow-highlighted static robots.
    region = rgb[max(0, int(box.y1)):math.ceil(box.y2), max(0, int(box.x1)):math.ceil(box.x2)]
    if not region.size:
        return False
    hsv = cv2.cvtColor(region, cv2.COLOR_RGB2HSV)
    yellow = cv2.inRange(hsv, (24, 80, 140), (40, 255, 255))
    return cv2.countNonZero(yellow) >= max(6, .005 * yellow.size)


class OffsetAim:
    def __init__(self, path, root):
        self.net = probe().cuda().eval()
        self.net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        weights = root / "models" / "YOLO" / "yolo11n.pt"
        if not weights.is_file():
            raise FileNotFoundError(weights)
        self.detector = YOLO(str(weights))
        self.previous = None

    def predict(self, history):
        frame = history[-1]
        if not teacher.horizontal_calibration_matches(frame.size):
            raise ValueError(f"Uncalibrated game capture size: {frame.size}")
        w, h = frame.size
        result = self.detector.predict(frame, imgsz=960, conf=.03, classes=[0], verbose=False)[0]
        boxes = [teacher.PersonBox(*row[:5]) for row in result.boxes.data.tolist()]
        eligible = teacher.filter_detections(boxes, w, h, exclude_crosshair_artifacts=True)
        rgb = np.asarray(frame)
        eligible = [box for box in eligible if has_range_outline(rgb, box)]
        box = teacher.nearest_target(eligible, (w/2, h/2), teacher.BODY_POINT_FRACTION, .5)
        meta = {"fire": False, "dx": 0, "dy": 0}
        if box is None:
            self.previous = None
            return (), dict(meta, status="no_detection")
        x, y = box.aim_point_at(teacher.BODY_POINT_FRACTION)
        error = (x - w/2, y - h/2)
        confirmed = box.confidence >= .25 or (self.previous is not None and
                    math.dist(error, self.previous) <= teacher.LOW_CONFIDENCE_MATCH_RADIUS_PX)
        self.previous = error
        meta.update(detector_offset=error, confidence=box.confidence)
        if not confirmed:
            return (), dict(meta, status="unconfirmed")
        status = "acquire"
        if max(map(abs, error)) < 320:
            crops = np.stack([preprocess_frame(im, "center") for im in history])
            with torch.inference_mode():
                t = torch.from_numpy(crops).permute(0, 3, 1, 2).cuda().float() / 255
                grid = self.net(torch.cat((t[-1], t[:-1].mean(0))).unsqueeze(0)).flatten().argmax().item()
            xy = tuple((k + .5) * 640 / 48 - 320 for k in (grid % 48, grid // 48))
            meta["probe_offset"] = xy
            if not (box.x1 <= w/2+xy[0] <= box.x2 and box.y1 <= h/2+xy[1] <= box.y2):
                return (), dict(meta, status="disagree")
            error = xy
            status = "track"
        dx, dy = (teacher.proportional_delta(e, scale, gain=.45, max_counts=64, deadband_px=10)
                  for e, scale in zip(error, (teacher.PX_PER_MOUSE_COUNT_X, teacher.PX_PER_MOUSE_COUNT_Y)))
        return ((ActionStep(10_000, dx=dx, dy=dy),) if dx or dy else ()), dict(meta, status=status, dx=dx, dy=dy)
