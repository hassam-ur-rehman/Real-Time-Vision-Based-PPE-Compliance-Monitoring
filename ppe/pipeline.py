"""The pipeline: frame -> detect -> associate -> track -> violations (-> blur -> alert log). Every stage is timed.

Also here: config loading, the detector wrapper and the tracker wrapper (they are small).
"""
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from .association import AssociationResult, associate
from .privacy import AlertWriter, blur_frame
from .types import CLASS_NAMES, Alert, Detection, Event, PersonStatus, Track
from .violations import Zone, ViolationEngine


# ------------------------------------------------------------------ config
class ConfigError(ValueError):
    pass


NUMBERS = {   # key -> (min, max)
    "model.imgsz": (32, None), "model.conf": (0, 1), "model.iou": (0, 1),
    "timing.dwell_seconds": (0, None), "timing.grace_seconds": (0, None),
    "timing.smoothing_window_seconds": (0, None), "timing.track_ttl_seconds": (0, None),
    "tracker.buffer_seconds": (0, None), "tracker.high_thresh": (0, 1), "tracker.low_thresh": (0, 1),
    "association.min_overlap": (0, 1), "privacy.retention_days": (0, None),
}


def load_config(path="config.yaml") -> dict:
    """Read config.yaml and check the values that would silently break the system if they were wrong."""
    if not Path(path).exists():
        raise ConfigError(f"config file not found: {path}")
    cfg = yaml.safe_load(Path(path).read_text())
    for key, (lo, hi) in NUMBERS.items():
        cur = cfg
        for part in key.split("."):
            if not isinstance(cur, dict) or part not in cur:
                raise ConfigError(f"config is missing '{key}'")
            cur = cur[part]
        if isinstance(cur, bool) or not isinstance(cur, (int, float)) or (lo is not None and cur < lo) \
                or (hi is not None and cur > hi):
            raise ConfigError(f"'{key}' must be a number between {lo} and {hi}, got {cur!r}")
    poly = cfg["zone"]["polygon"]
    if len(poly) < 3 or any(not (0 <= x <= 1 and 0 <= y <= 1) for x, y in poly):
        raise ConfigError("'zone.polygon' needs >= 3 points, all normalised (0-1). Draw it with run.py --pick-zone")
    if cfg["association"]["unknown_policy"] not in ("ignore", "violation"):
        raise ConfigError("'association.unknown_policy' must be 'ignore' or 'violation'")
    for key in ("head_region", "torso_region"):
        top, bottom = cfg["association"][key]
        if not 0 <= top < bottom <= 1:
            raise ConfigError(f"'association.{key}' must be [top, bottom] with 0 <= top < bottom <= 1")
    return cfg


# ------------------------------------------------------------------ detector
class Detector:
    """Ultralytics model (.pt, ONNX, OpenVINO ...) behind one interface. The weights file is only needed when
    detect() is called, so the rest of the code and the tests work without it."""

    def __init__(self, cfg: dict):
        m = cfg["model"]
        self.weights, self.imgsz, self.conf, self.iou = str(m["weights"]), int(m["imgsz"]), float(m["conf"]), float(m["iou"])
        self.device = None if m["device"] == "auto" else m["device"]
        self.model = None
        self.last_ms = 0.0

    def _load(self):
        if not Path(self.weights).exists():
            raise FileNotFoundError(f"weights not found: {self.weights}. Copy your chosen best.pt there "
                                    "(weights are not stored in git) or change model.weights in config.yaml.")
        from ultralytics import YOLO          # YOLO() also opens RT-DETR checkpoints and exported models
        self.model = YOLO(self.weights)
        names = [self.model.names[i] for i in sorted(self.model.names)]
        if names != CLASS_NAMES:
            raise ValueError(f"model classes {names} do not match {CLASS_NAMES}")

    def detect(self, frame) -> List[Detection]:
        if self.model is None:
            self._load()
        t0 = time.perf_counter()
        res = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, iou=self.iou,
                                 device=self.device, verbose=False)[0]
        out = []
        if res.boxes is not None and len(res.boxes):
            for b, c, k in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(),
                               res.boxes.cls.cpu().numpy().astype(int)):
                out.append(Detection(CLASS_NAMES[k], float(c), tuple(float(v) for v in b)))
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        return out


# ------------------------------------------------------------------ tracker
class _Dets:
    """The small object BYTETracker wants: conf, cls, xywh (centre format) and indexing."""

    def __init__(self, xyxy, conf):
        self.xyxy = np.asarray(xyxy, float).reshape(-1, 4)
        self.conf = np.asarray(conf, float)
        self.cls = np.zeros(len(self.conf))

    @property
    def xywh(self):
        x = self.xyxy
        return np.stack([(x[:, 0] + x[:, 2]) / 2, (x[:, 1] + x[:, 3]) / 2, x[:, 2] - x[:, 0], x[:, 3] - x[:, 1]], 1)

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, i):
        o = _Dets.__new__(_Dets)
        o.xyxy, o.conf, o.cls = self.xyxy[i], self.conf[i], self.cls[i]
        return o


class Tracker:
    """ByteTrack (the Ultralytics implementation) on PERSON detections only. PPE status is attached per frame.

    The lost-track buffer is given in SECONDS in the config and converted to frames with the video fps, so
    the behaviour does not depend on the fps.
    """

    def __init__(self, cfg: dict, fps: float = 25.0):
        from ultralytics.trackers.byte_tracker import BYTETracker
        t = cfg["tracker"]
        args = SimpleNamespace(tracker_type="bytetrack", track_high_thresh=t["high_thresh"],
                               track_low_thresh=t["low_thresh"], new_track_thresh=t["new_track_thresh"],
                               track_buffer=max(1, int(round(t["buffer_seconds"] * fps))),
                               match_thresh=t["match_thresh"], fuse_score=True)
        self.bt = BYTETracker(args)
        self.first_seen: Dict[int, float] = {}

    def update(self, persons: List[Detection], timestamp: float) -> List[Tuple[Track, int]]:
        """Returns [(Track, index of the person detection it was matched to)] for this frame."""
        rows = self.bt.update(_Dets([p.xyxy for p in persons], [p.conf for p in persons]))
        out = []
        for x1, y1, x2, y2, tid, score, _, idx in rows:
            tid = int(tid)
            first = self.first_seen.setdefault(tid, timestamp)
            out.append((Track(tid, (float(x1), float(y1), float(x2), float(y2)), float(score), first, timestamp), int(idx)))
        return out


# ------------------------------------------------------------------ pipeline
@dataclass
class FrameResult:
    shown: object                                   # frame to display / save (blurred unless blur is off)
    tracked: List[Tuple[Track, PersonStatus]]
    association: AssociationResult
    events: List[Event]
    alerts: List[Alert]
    timings_ms: Dict[str, float] = field(default_factory=dict)


class Pipeline:
    def __init__(self, cfg: dict, detector, fps: float = 25.0, writer: Optional[AlertWriter] = None, blur: bool = True):
        self.cfg, self.detector, self.writer, self.blur = cfg, detector, writer, blur
        self.tracker = Tracker(cfg, fps)
        self.engine = ViolationEngine(cfg)

    def process(self, frame, timestamp: float, decode_s: float = 0.0) -> FrameResult:
        T = time.perf_counter
        h, w = frame.shape[:2]
        self.engine.set_frame_size(w, h)
        t0 = T()
        dets = self.detector.detect(frame)                         # any object with detect(frame): tests use a stub
        t1 = T()
        assoc = associate(dets, self.cfg)
        t2 = T()
        tracks = self.tracker.update([p.person for p in assoc.persons], timestamp)
        t3 = T()
        tracked = [(tr, assoc.persons[idx]) for tr, idx in tracks]
        events, alerts = self.engine.update(timestamp, tracked)
        t4 = T()
        blurred = blur_frame(frame, assoc.persons, self.cfg)       # snapshots are ALWAYS blurred
        if self.writer:
            for a in alerts:
                self.writer.write(a, blurred)
        t5 = T()
        timings = {"decode": decode_s * 1000, "detect": (t1 - t0) * 1000, "associate": (t2 - t1) * 1000,
                   "track": (t3 - t2) * 1000, "logic": (t4 - t3) * 1000, "blur_and_log": (t5 - t4) * 1000}
        timings["total"] = sum(timings.values())
        return FrameResult(blurred if self.blur else frame, tracked, assoc, events, alerts, timings)


# ------------------------------------------------------------------ drawing (demo video)
COL = {"ok": (60, 180, 60), "violation": (40, 40, 230)}


def draw(frame, result: FrameResult, zone: Zone, banner_text=None):
    img = frame.copy()
    h, w = img.shape[:2]
    cv2.polylines(img, [zone.pixels(w, h).astype(np.int32)], True, (0, 220, 255), 2)
    for track, ps in result.tracked:
        x1, y1, x2, y2 = (int(v) for v in track.box)
        col = COL["violation"] if "violation" in (ps.helmet_status, ps.vest_status) else COL["ok"]
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        cv2.putText(img, f"id{track.track_id} helmet:{ps.helmet_status} vest:{ps.vest_status}", (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    if banner_text:
        cv2.rectangle(img, (0, 0), (w, 36), (0, 0, 200), -1)
        cv2.putText(img, banner_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return img
