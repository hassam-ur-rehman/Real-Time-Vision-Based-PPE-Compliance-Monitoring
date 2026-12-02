"""Small data types shared by every module. Class NAMES are used everywhere, never raw ids."""
from dataclasses import dataclass
from typing import Optional, Tuple

CLASS_NAMES = ["person", "helmet", "no_helmet", "vest", "no_vest"]
Box = Tuple[float, float, float, float]          # x1, y1, x2, y2 in pixels


@dataclass
class Detection:
    name: str
    conf: float
    xyxy: Box


@dataclass
class Track:
    track_id: int
    box: Box
    conf: float
    first_seen: float           # timestamp in seconds
    last_seen: float


@dataclass
class PersonStatus:
    """PPE state of one person in ONE frame. Status is ok / violation / unknown."""
    person: Detection
    helmet_status: str = "unknown"
    vest_status: str = "unknown"
    helmet_det: Optional[Detection] = None
    vest_det: Optional[Detection] = None


@dataclass
class Event:
    kind: str                   # violation_started, alert, cleared
    track_id: int
    violation_type: str         # missing_helmet or missing_vest
    time: float


@dataclass
class Alert:
    track_id: int
    violation_type: str
    zone: str
    violation_start: float
    alert_time: float
    snapshot: Optional[str] = None


def box_area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersection(a, b) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def iou(a, b) -> float:
    inter = intersection(a, b)
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0
