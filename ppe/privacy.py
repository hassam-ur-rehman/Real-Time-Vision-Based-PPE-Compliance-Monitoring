"""Privacy: face blur, the alert log (blurred snapshots only) and data retention.

Face blur runs BEFORE any image is shown outside the program or saved to disk. We do not run a separate face
detector; we use what the pipeline already knows about each person:
  - a no_helmet box matched to the person -> blur that box (a little enlarged: it is the bare head);
  - else a helmet box matched              -> blur the area directly BELOW the helmet (about 1.2 x helmet height,
                                              same width): the helmet stays visible, the face is hidden;
  - else                                   -> blur the top 20% of the person box.
The blur is pixelation followed by a Gaussian blur, so it cannot be undone. Limits: people lying down, faces
turned away and very small people may not be covered (see ETHICS_NOTE.md).

SAFETY RULE: AlertWriter only ever writes a frame that the caller already blurred. No raw frame is saved anywhere.
"""
import json
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .types import Alert, PersonStatus


# ------------------------------------------------------------------ blur
def _clip(box, w, h) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return max(0, int(round(x1))), max(0, int(round(y1))), min(w, int(round(x2))), min(h, int(round(y2)))


def _enlarge(box, k):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    hw, hh = (box[2] - box[0]) * k / 2, (box[3] - box[1]) * k / 2
    return (cx - hw, cy - hh, cx + hw, cy + hh)


def blur_boxes(people: List[PersonStatus], frame_shape, cfg: dict):
    """One pixel box per person: the region that will be blurred."""
    h, w = frame_shape[:2]
    b = cfg["privacy"]["blur"]
    boxes = []
    for p in people:
        if p.helmet_status == "violation" and p.helmet_det is not None:
            box = _enlarge(p.helmet_det.xyxy, b["enlarge"])
        elif p.helmet_status == "ok" and p.helmet_det is not None:
            x1, y1, x2, y2 = p.helmet_det.xyxy
            box = (x1, y2, x2, y2 + b["below_helmet_scale"] * (y2 - y1))
        else:
            x1, y1, x2, y2 = p.person.xyxy
            box = (x1, y1, x2, y1 + b["top_fraction"] * (y2 - y1))
        c = _clip(box, w, h)
        if c[2] - c[0] >= 2 and c[3] - c[1] >= 2:
            boxes.append(c)
    return boxes


def pixelate(roi: np.ndarray, blocks: int) -> np.ndarray:
    h, w = roi.shape[:2]
    small = cv2.resize(roi, (max(1, min(blocks, w)), max(1, min(int(round(blocks * h / w)), h))), interpolation=cv2.INTER_AREA)
    big = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    k = max(3, (min(w, h) // 3) | 1)
    return cv2.GaussianBlur(big, (k, k), 0)


def blur_frame(frame: np.ndarray, people: List[PersonStatus], cfg: dict) -> np.ndarray:
    """Return a blurred COPY. The input frame is never modified."""
    out = frame.copy()
    blocks = int(cfg["privacy"]["blur"]["blocks"])
    for x1, y1, x2, y2 in blur_boxes(people, frame.shape, cfg):
        out[y1:y2, x1:x2] = pixelate(out[y1:y2, x1:x2], blocks)
    return out


# ------------------------------------------------------------------ alert log
class AlertWriter:
    """alerts.jsonl (one JSON object per alert) + one BLURRED snapshot per alert."""

    def __init__(self, cfg: dict):
        self.dir = Path(cfg["alerts"]["dir"])
        self.jsonl = Path(cfg["alerts"]["jsonl"])
        self.dir.mkdir(parents=True, exist_ok=True)
        self.jsonl.parent.mkdir(parents=True, exist_ok=True)

    def write(self, alert: Alert, blurred_frame=None, wall_time: Optional[float] = None) -> dict:
        wall = time.time() if wall_time is None else wall_time
        if blurred_frame is not None:
            path = self.dir / f"alert_{int(wall * 1000)}_id{alert.track_id}_{alert.violation_type}.jpg"
            cv2.imwrite(str(path), blurred_frame)
            alert.snapshot = str(path)
        record = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(wall)), "epoch": round(wall, 3),
                  "video_time_s": round(alert.alert_time, 3), "track_id": alert.track_id,
                  "violation_type": alert.violation_type, "zone": alert.zone,
                  "violation_start_s": round(alert.violation_start, 3), "snapshot": alert.snapshot}
        with open(self.jsonl, "a") as f:
            f.write(json.dumps(record) + "\n")
        return record


def load_alerts(jsonl_path) -> List[dict]:
    """Read alerts.jsonl. Missing file -> empty list. Broken lines are skipped, never fatal."""
    p = Path(jsonl_path)
    rows = []
    for line in (p.read_text().splitlines() if p.exists() else []):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def filter_alerts(jsonl_path, types: Optional[Sequence[str]] = None, start: Optional[datetime] = None) -> List[dict]:
    """For the dashboard: alerts newest first, filtered by violation type and start time."""
    rows = []
    for r in load_alerts(jsonl_path):
        try:
            when = datetime.strptime(r["timestamp"], "%Y-%m-%dT%H:%M:%S")
        except (KeyError, ValueError):
            continue
        if (types and r.get("violation_type") not in types) or (start and when < start):
            continue
        snap = r.get("snapshot")
        rows.append({**r, "when": when, "snapshot_exists": bool(snap) and Path(snap).exists()})
    return sorted(rows, key=lambda r: r["when"], reverse=True)


# ------------------------------------------------------------------ retention
def retention_plan(jsonl_path, snapshot_dir, days: float, now: Optional[float] = None) -> dict:
    """What would be deleted: records older than `days` and their snapshots (plus orphan snapshot files)."""
    cutoff = (time.time() if now is None else now) - days * 86400
    old, kept, files = [], [], set()
    for r in load_alerts(jsonl_path):
        if r.get("epoch") is not None and r["epoch"] < cutoff:      # no time stored: never delete what we cannot date
            old.append(r)
            if r.get("snapshot"):
                files.add(Path(r["snapshot"]))
        else:
            kept.append(r)
    referenced = {Path(r["snapshot"]) for r in kept if r.get("snapshot")}
    if Path(snapshot_dir).exists():
        for p in Path(snapshot_dir).glob("*.jpg"):
            if p not in referenced and p not in files and p.stat().st_mtime < cutoff:
                files.add(p)
    return {"records": old, "files": sorted(files), "kept": kept}


def retention_apply(jsonl_path, plan: dict) -> int:
    """Delete the planned files and rewrite the jsonl with the kept records. Returns the number of files removed."""
    n = 0
    for p in plan["files"]:
        if Path(p).exists():
            Path(p).unlink()
            n += 1
    if Path(jsonl_path).exists():
        Path(jsonl_path).write_text("".join(json.dumps(r) + "\n" for r in plan["kept"]))
    return n
