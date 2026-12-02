"""Turn per-frame PPE statuses of tracked workers into ONE alert per worker per violation.

Everything is in TIMESTAMPS (seconds), never frame counts, so the result does not depend on the fps.

For every (track, violation type) the engine does this each frame:
  1. smoothing  - majority vote of the statuses seen in the last smoothing_window_seconds.
                  "unknown" follows association.unknown_policy (ignore = no vote, violation = a bad vote).
  2. zone       - the worker is "in zone" when the foot point of the track box is inside the polygon.
  3. active     - the worker is in an active violation when the smoothed state is "violation", the
                  worker is in the zone and the CURRENT frame does not say "ok". (Without the last part
                  the smoothing window would keep the violation alive a little after it really ended.)
  4. dwell      - the time spent continuously "active". The alert fires once when it reaches dwell_seconds.
  5. grace      - a gap shorter than grace_seconds (flicker, missed detections) does NOT reset the dwell
                  timer; a longer one resets it and ends the episode ("cleared").
  6. one alert  - no second alert for the same track and type until the episode is cleared
                  (or realert_after_seconds, if it is set).
  7. lost track - the state is kept for track_ttl_seconds, then closed.

Known limitation: the smoothing needs a few frames of evidence to switch the state, so a violation that
starts in the middle of a video is seen up to half a smoothing window late. If the tracker gives a
worker a NEW id in the middle of a violation, the optional inheritance (timing.inherit_*) copies the
state of a track that vanished a moment ago in the same place. It is a heuristic: two workers that swap
places inside that time could inherit each other's state.
"""
from collections import deque
from typing import Dict, List, Tuple

import cv2
import numpy as np

from .types import Alert, Event, PersonStatus, Track, iou

class Zone:
    """Danger zone: a polygon in NORMALISED coordinates (0-1), tested with the worker's FOOT point.

    Why the foot point and not the box centre: the centre of a tall box can fall inside the zone while the
    worker stands outside it (upper body overlapping the zone in the image). The feet are where the worker
    actually stands, so that is the point we test.
    """

    def __init__(self, name, polygon_norm):
        self.name = name
        self.polygon_norm = [list(map(float, p)) for p in polygon_norm]

    @classmethod
    def from_config(cls, cfg):
        return cls(cfg["zone"]["name"], cfg["zone"]["polygon"])

    def pixels(self, width, height) -> np.ndarray:
        pts = np.asarray(self.polygon_norm, dtype=np.float32).copy()
        pts[:, 0] *= width
        pts[:, 1] *= height
        return pts

    def contains_foot(self, box, width, height) -> bool:
        foot = ((box[0] + box[2]) / 2.0, float(box[3]))
        poly = self.pixels(width, height).reshape(-1, 1, 2)
        return cv2.pointPolygonTest(poly, (float(foot[0]), float(foot[1])), False) >= 0   # edge counts as inside


TYPES = {"missing_helmet": "helmet_status", "missing_vest": "vest_status"}
EPS = 1e-6


class _State:
    def __init__(self, t):
        self.votes = deque()           # (time, 1 = violation, 0 = ok)
        self.smoothed_bad = False
        self.dwell = 0.0
        self.episode_start = None      # time the current episode began (violation_started)
        self.last_update = t
        self.last_active = False
        self.gap_start = None
        self.alerted = False
        self.alert_time = None


class ViolationEngine:
    def __init__(self, cfg: dict, frame_size: Tuple[int, int] = (1920, 1080)):
        t = cfg["timing"]
        self.dwell_s = t["dwell_seconds"]
        self.grace_s = t["grace_seconds"]
        self.window_s = t["smoothing_window_seconds"]
        self.ttl_s = t["track_ttl_seconds"]
        self.realert_s = t["realert_after_seconds"]
        self.inherit = t["inherit_enabled"]
        self.inherit_s = t["inherit_seconds"]
        self.inherit_iou = t["inherit_min_iou"]
        self.policy = cfg["association"]["unknown_policy"]
        self.zone = Zone.from_config(cfg)
        self.width, self.height = frame_size
        self.states: Dict[Tuple[int, str], _State] = {}
        self.boxes: Dict[int, tuple] = {}          # last box per track id (for inheritance)

    def set_frame_size(self, width, height):
        self.width, self.height = width, height

    # ---- helpers ----
    def _vote(self, status):
        if status == "violation":
            return 1
        if status == "ok":
            return 0
        return 1 if self.policy == "violation" else None

    def _smooth(self, st, t, vote):
        if vote is not None:
            st.votes.append((t, vote))
        while st.votes and t - st.votes[0][0] > self.window_s + EPS:
            st.votes.popleft()
        n = len(st.votes)
        bad = sum(v for _, v in st.votes)
        st.smoothed_bad = n > 0 and 2 * bad > n

    def _try_inherit(self, tid, box, t, present):
        """Give a brand new track id the state of a track that vanished a moment ago at the same place."""
        best, best_iou = None, self.inherit_iou
        for (old_id, _), st in self.states.items():
            if old_id == tid or old_id in present or old_id not in self.boxes:
                continue
            if t - st.last_update > self.inherit_s:
                continue
            o = iou(self.boxes[old_id], box)
            if o >= best_iou:
                best, best_iou = old_id, o
        if best is None:
            return
        for vt in TYPES:
            if (best, vt) in self.states:
                self.states[(tid, vt)] = self.states.pop((best, vt))
        self.boxes.pop(best, None)

    def _clear(self, key, st, t, events):
        if st.episode_start is not None:
            events.append(Event("cleared", key[0], key[1], t))
        st.dwell, st.episode_start, st.alerted, st.alert_time = 0.0, None, False, None
        st.gap_start = None

    # ---- main entry ----
    def update(self, t: float, tracked: List[Tuple[Track, PersonStatus]]):
        events: List[Event] = []
        alerts: List[Alert] = []
        present = {tr.track_id for tr, _ in tracked}
        updated = set()

        for tr, ps in tracked:
            if (tr.track_id, "missing_helmet") not in self.states and (tr.track_id, "missing_vest") not in self.states \
                    and self.inherit:
                self._try_inherit(tr.track_id, tr.box, t, present)
            self.boxes[tr.track_id] = tr.box
            in_zone = self.zone.contains_foot(tr.box, self.width, self.height)
            for vtype, attr in TYPES.items():
                key = (tr.track_id, vtype)
                st = self.states.setdefault(key, _State(t))
                status = getattr(ps, attr)
                self._smooth(st, t, self._vote(status))
                active = st.smoothed_bad and in_zone and status != "ok"
                updated.add(key)
                if active:
                    if st.episode_start is None:
                        st.episode_start = t
                        events.append(Event("violation_started", key[0], vtype, t))
                    elif st.last_active:
                        st.dwell += t - st.last_update
                    st.gap_start = None
                    if not st.alerted and st.dwell >= self.dwell_s - EPS:
                        st.alerted, st.alert_time = True, t
                        events.append(Event("alert", key[0], vtype, t))
                        alerts.append(Alert(key[0], vtype, self.zone.name, st.episode_start, t))
                    elif (st.alerted and self.realert_s is not None
                          and t - st.alert_time >= self.realert_s - EPS):
                        st.alert_time = t
                        events.append(Event("alert", key[0], vtype, t))
                        alerts.append(Alert(key[0], vtype, self.zone.name, st.episode_start, t))
                else:
                    if st.last_active and st.gap_start is None:
                        st.gap_start = st.last_update
                    if st.gap_start is not None and t - st.gap_start >= self.grace_s - EPS:
                        self._clear(key, st, t, events)
                st.last_active = active
                st.last_update = t

        # tracks that were not seen this frame: their gap keeps growing, and old states are dropped
        for key in list(self.states):
            if key in updated:
                continue
            st = self.states[key]
            if st.last_active:
                st.last_active, st.gap_start = False, st.last_update
            if st.gap_start is not None and t - st.gap_start >= self.grace_s - EPS:
                self._clear(key, st, t, events)
            if t - st.last_update > self.ttl_s:
                self._clear(key, st, t, events)
                del self.states[key]
        live = {k[0] for k in self.states}
        self.boxes = {k: v for k, v in self.boxes.items() if k in live}
        return events, alerts
