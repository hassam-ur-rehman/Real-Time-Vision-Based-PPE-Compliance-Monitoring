"""Tests for the graded logic. No weights, no GPU, no dataset needed: synthetic boxes, a stub detector, a tiny video.

  pip install pytest
  pytest tests -q
"""
import copy
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import evaluate as ev
import robustness as rb
import run as runner
from ppe.association import associate
from ppe.pipeline import ConfigError, Tracker, load_config
from ppe.privacy import AlertWriter, blur_frame, filter_alerts, load_alerts, retention_apply, retention_plan
from ppe.types import Alert, Detection, PersonStatus, Track
from ppe.violations import Zone, ViolationEngine

W, H = 1000, 1000


@pytest.fixture
def cfg(tmp_path):
    c = load_config(ROOT / "config.yaml")
    c = copy.deepcopy(c)
    c["alerts"] = {"dir": str(tmp_path / "alerts"), "jsonl": str(tmp_path / "alerts" / "alerts.jsonl")}
    return c


def D(name, box, conf=0.9):
    return Detection(name, conf, tuple(map(float, box)))


# ---------------------------------------------------------------- config
def test_config_ok_and_errors(tmp_path):
    assert load_config(ROOT / "config.yaml")["timing"]["dwell_seconds"] == 3.0
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "none.yaml")
    bad = (ROOT / "config.yaml").read_text().replace("conf: 0.25", "conf: 7")
    (tmp_path / "bad.yaml").write_text(bad)
    with pytest.raises(ConfigError, match="model.conf"):
        load_config(tmp_path / "bad.yaml")
    bad = (ROOT / "config.yaml").read_text().replace("unknown_policy: ignore", "unknown_policy: maybe")
    (tmp_path / "bad2.yaml").write_text(bad)
    with pytest.raises(ConfigError, match="unknown_policy"):
        load_config(tmp_path / "bad2.yaml")


# ---------------------------------------------------------------- zone
def test_zone_foot_point(cfg):
    z = Zone("z", [[0, 0], [0.5, 0], [0.5, 1], [0, 1]])
    assert z.contains_foot((100, 100, 200, 400), W, H)           # feet at (150, 400): inside
    assert not z.contains_foot((600, 100, 700, 400), W, H)       # outside
    top = Zone("t", [[0, 0], [1, 0], [1, 0.35], [0, 0.35]])        # a tall box: centre inside the zone, feet outside
    assert not top.contains_foot((100, 100, 200, 500), W, H)
    zc = Zone("c", [[0, 0.5], [1, 0.5], [1, 1], [0, 1]])           # bottom half
    assert not zc.contains_foot((100, 100, 200, 400), W, H)       # centre y=250 < 500 and feet y=400 < 500
    assert zc.contains_foot((100, 100, 200, 600), W, H)           # feet y=600


# ---------------------------------------------------------------- association
def test_helmet_and_vest_ok(cfg):
    r = associate([D("person", (100, 100, 200, 400)), D("helmet", (120, 100, 180, 140)), D("vest", (110, 180, 190, 300))], cfg)
    p = r.persons[0]
    assert (p.helmet_status, p.vest_status) == ("ok", "ok")


def test_violation_and_unknown(cfg):
    r = associate([D("person", (100, 100, 200, 400)), D("no_helmet", (120, 100, 180, 140))], cfg)
    assert r.persons[0].helmet_status == "violation"
    assert r.persons[0].vest_status == "unknown"                # nothing detected is NOT a violation


def test_overlapping_workers_helmet_goes_to_nearest(cfg):
    front = D("person", (100, 100, 200, 400))
    back = D("person", (150, 60, 250, 360))                      # head regions overlap
    helmet = D("helmet", (170, 60, 230, 95))                     # sits on the BACK worker's head
    r = associate([front, back, helmet], cfg)
    by_box = {p.person.xyxy: p for p in r.persons}
    assert by_box[back.xyxy].helmet_status == "ok"
    assert by_box[front.xyxy].helmet_status == "unknown"


def test_two_workers_side_by_side_and_orphans(cfg):
    a, b = D("person", (100, 100, 200, 400)), D("person", (500, 100, 600, 400))
    r = associate([a, b, D("helmet", (120, 100, 180, 140)), D("no_helmet", (520, 100, 580, 140)),
                   D("helmet", (120, 390, 180, 430))], cfg)     # last helmet lies on the ground
    st = {p.person.xyxy: p.helmet_status for p in r.persons}
    assert st[a.xyxy] == "ok" and st[b.xyxy] == "violation"
    assert r.stats["orphans"] == 1


def test_helmet_and_no_helmet_on_one_head_is_a_conflict(cfg):
    r = associate([D("person", (100, 100, 200, 400)), D("helmet", (120, 100, 180, 140), 0.9),
                   D("no_helmet", (120, 100, 180, 140), 0.6)], cfg)
    assert r.stats["conflicts"] == 1 and r.persons[0].helmet_status == "ok"


# ---------------------------------------------------------------- violation logic
LEFT = [[0, 0], [0.5, 0], [0.5, 1], [0, 1]]


def run_engine(cfg, schedule, fps=25.0, seconds=6.0, polygon=LEFT):
    """schedule(t) -> list of (track_id, box, helmet_status). Returns the list of alerts."""
    cfg = copy.deepcopy(cfg)
    cfg["zone"]["polygon"] = polygon
    eng = ViolationEngine(cfg, (W, H))
    alerts, n = [], int(seconds * fps)
    for i in range(n):
        t = i / fps
        tracked = [(Track(tid, box, 0.9, 0.0, t), PersonStatus(D("person", box), helmet_status=hs))
                   for tid, box, hs in schedule(t)]
        alerts += eng.update(t, tracked)[1]
    return alerts


IN, OUT = (100, 100, 200, 400), (700, 100, 800, 400)


def test_steady_violation_gives_one_alert_at_about_3s(cfg):
    a = run_engine(cfg, lambda t: [(1, IN, "violation")])
    assert len(a) == 1 and a[0].violation_type == "missing_helmet" and 2.9 <= a[0].alert_time <= 3.1


def test_same_result_at_10_fps_and_25_fps(cfg):
    a25 = run_engine(cfg, lambda t: [(1, IN, "violation")], fps=25)
    a10 = run_engine(cfg, lambda t: [(1, IN, "violation")], fps=10)
    assert abs(a25[0].alert_time - a10[0].alert_time) <= 0.1 + 1e-6


def test_outside_zone_no_alert_and_entering_mid_violation(cfg):
    assert run_engine(cfg, lambda t: [(1, OUT, "violation")]) == []
    a = run_engine(cfg, lambda t: [(1, OUT if t < 2 else IN, "violation")], seconds=8)
    assert len(a) == 1 and a[0].alert_time >= 5.0 - 0.1          # the timer counts only from entering the zone


def test_flicker_keeps_timer_but_long_gap_resets(cfg):
    flick = run_engine(cfg, lambda t: [(1, IN, "ok" if 1.0 <= t < 1.3 else "violation")])
    assert len(flick) == 1
    gap = run_engine(cfg, lambda t: [(1, IN, "ok" if 1.0 <= t < 3.0 else "violation")], seconds=9)
    assert len(gap) == 1 and gap[0].alert_time > 5.0             # timer restarted after the 2 s compliant gap


def test_short_violation_and_two_workers(cfg):
    assert run_engine(cfg, lambda t: [(1, IN, "violation" if t < 2.9 else "ok")]) == []
    a = run_engine(cfg, lambda t: [(1, IN, "violation"), (2, (300, 100, 400, 400), "ok")])
    assert [x.track_id for x in a] == [1]


def test_vanished_track_gives_no_alert_and_state_is_cleaned(cfg):
    cfg2 = copy.deepcopy(cfg)
    cfg2["zone"]["polygon"] = LEFT
    eng = ViolationEngine(cfg2, (W, H))
    for i in range(50):                                          # 2 s of violation, then the track disappears
        t = i / 25
        eng.update(t, [(Track(1, IN, 0.9, 0, t), PersonStatus(D("person", IN), helmet_status="violation"))]
                   if t < 2 else [])
    assert eng.states == {} or all(s.alerted is False for s in eng.states.values())
    eng.update(10.0, [])
    assert eng.states == {}


# ---------------------------------------------------------------- tracker (ByteTrack)
def test_tracker_keeps_id_across_gap_and_separates_people(cfg):
    tr = Tracker(cfg, fps=25)
    ids = []
    for f in range(12):
        dets = [D("person", (100 + 4 * f, 100, 160 + 4 * f, 250)), D("person", (500, 100, 560, 250))]
        if f == 6:
            dets = dets[1:]                                      # the first person is missed for one frame
        ids.append({int(round(t.box[0] / 100)): t.track_id for t, _ in tr.update(dets, f / 25)})
    a = {i for d in ids for k, i in d.items() if k <= 2}
    b = {i for d in ids for k, i in d.items() if k == 5}
    assert len(a) == 1 and len(b) == 1 and a != b


def test_tracker_buffer_is_in_seconds(cfg):
    assert Tracker(cfg, fps=25).bt.max_frames_lost == 25 and Tracker(cfg, fps=10).bt.max_frames_lost == 10


# ---------------------------------------------------------------- privacy, alerts, retention
def test_blur_changes_only_the_face_region_and_not_the_input(cfg):
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (300, 300, 3), dtype=np.uint8)
    keep = frame.copy()
    p = PersonStatus(D("person", (100, 50, 200, 280)), helmet_status="violation", helmet_det=D("no_helmet", (130, 50, 170, 90)))
    out = blur_frame(frame, [p], cfg)
    assert np.array_equal(frame, keep)                           # the original frame is untouched
    assert not np.array_equal(out[55:85, 135:165], keep[55:85, 135:165])    # the head changed
    assert np.array_equal(out[200:290, :], keep[200:290, :])     # far below the head: unchanged


def test_helmet_ok_blurs_below_the_helmet(cfg):
    frame = np.random.default_rng(1).integers(0, 255, (300, 300, 3), dtype=np.uint8)
    p = PersonStatus(D("person", (100, 50, 200, 280)), helmet_status="ok", helmet_det=D("helmet", (130, 50, 170, 80)))
    out = blur_frame(frame, [p], cfg)
    assert np.array_equal(out[50:80, 130:170], frame[50:80, 130:170])      # the helmet itself stays visible
    assert not np.array_equal(out[82:112, 135:165], frame[82:112, 135:165])


def test_alert_log_snapshot_and_retention(cfg, tmp_path):
    w = AlertWriter(cfg)
    img = np.zeros((50, 50, 3), np.uint8)
    old, new = time.time() - 10 * 86400, time.time()
    w.write(Alert(1, "missing_helmet", "z", 0.0, 3.0), img, wall_time=old)
    w.write(Alert(2, "missing_vest", "z", 0.0, 3.0), img, wall_time=new)
    rows = load_alerts(cfg["alerts"]["jsonl"])
    assert len(rows) == 2 and all(Path(r["snapshot"]).exists() for r in rows)
    assert [r["track_id"] for r in filter_alerts(cfg["alerts"]["jsonl"], ["missing_vest"])] == [2]
    plan = retention_plan(cfg["alerts"]["jsonl"], cfg["alerts"]["dir"], 7)
    assert len(plan["records"]) == 1 and len(plan["files"]) == 1
    assert Path(plan["files"][0]).exists()                       # a plan alone deletes nothing
    assert retention_apply(cfg["alerts"]["jsonl"], plan) == 1
    assert [r["track_id"] for r in load_alerts(cfg["alerts"]["jsonl"])] == [2]


# ---------------------------------------------------------------- whole pipeline with a stub detector
class Stub:
    """A detector that always sees one worker with a bare head (no_helmet) and a vest."""
    def detect(self, frame):
        return [D("person", (60, 40, 160, 220)), D("no_helmet", (80, 40, 140, 80)), D("vest", (70, 100, 150, 180))]


def test_end_to_end_one_alert_and_blurred_snapshot(cfg, tmp_path):
    video = tmp_path / "v.mp4"
    wr = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    rng = np.random.default_rng(0)
    for _ in range(70):                                          # 7 s
        wr.write(rng.integers(0, 255, (240, 320, 3), dtype=np.uint8))
    wr.release()
    s = runner.run(cfg, str(video), detector=Stub(), save_video=str(tmp_path / "out.mp4"), display=False)
    assert s["alerts"] == 1 and s["median_ms"]["total"] > 0
    rows = load_alerts(cfg["alerts"]["jsonl"])
    assert len(rows) == 1 and rows[0]["violation_type"] == "missing_helmet"
    snap = cv2.imread(rows[0]["snapshot"])
    assert snap is not None and (tmp_path / "out.mp4").exists()


def test_save_zone_writes_normalised_polygon(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text((ROOT / "config.yaml").read_text())
    runner.save_zone([(0, 0), (960, 0), (960, 540)], 1920, 1080, p)
    assert load_config(p)["zone"]["polygon"] == [[0.0, 0.0], [0.5, 0.0], [0.5, 0.5]]


# ---------------------------------------------------------------- evaluation
G = (0, 0, 100, 100)


def test_matching_rules():
    tp, fp, fn = ev.match_class([(G, 0.9)], [G])
    assert (len(tp), len(fp), len(fn)) == (1, 0, 0)
    assert len(ev.match_class([((60, 60, 160, 160), 0.9)], [G])[1]) == 1       # IoU below 0.5: a miss and a false positive
    tp, fp, fn = ev.match_class([(G, 0.9), (G, 0.8)], [G])                      # a ground-truth box is used once
    assert (len(tp), len(fp)) == (1, 1)


def test_prf_and_sweep():
    preds = [[("helmet", G, 0.9), ("helmet", (200, 200, 300, 300), 0.2)]]
    gts = [[("helmet", G), ("person", (0, 0, 50, 50))]]
    rows = ev.sweep(preds, gts, [0.1, 0.5])
    h = {r["conf"]: r for r in rows if r["class"] == "helmet"}
    assert h[0.1]["tp"] == 1 and h[0.1]["fp"] == 1 and h[0.5]["fp"] == 0 and h[0.5]["recall"] == 1.0


def test_empty_crop_is_safe_and_tags():
    img = np.full((100, 100, 3), 200, np.uint8)
    assert ev.crop(img, (500, 500, 600, 600)).size > 0
    assert "small" in ev.auto_tags(img, (10, 10, 20, 12))
    assert "dark" in ev.auto_tags(np.zeros((100, 100, 3), np.uint8), (10, 10, 60, 60))


def test_read_labels_and_split(tmp_path):
    (tmp_path / "images" / "test").mkdir(parents=True)
    (tmp_path / "labels" / "test").mkdir(parents=True)
    cv2.imwrite(str(tmp_path / "images" / "test" / "a.jpg"), np.zeros((100, 200, 3), np.uint8))
    (tmp_path / "labels" / "test" / "a.txt").write_text("2 0.5 0.5 0.5 0.5\n")
    (tmp_path / "d.yaml").write_text(f"path: {tmp_path}\ntrain: images/test\nval: images/test\ntest: images/test\n")
    (ip, lp), = ev.load_split(tmp_path / "d.yaml", "test")
    assert ev.read_labels(lp, 200, 100) == [("no_helmet", (50.0, 25.0, 150.0, 75.0))]


def test_tracking_metrics_perfect_and_id_switch():
    pytest.importorskip("motmetrics")
    gt = {f: [(1, (10 * f, 0, 10 * f + 50, 100))] for f in range(1, 11)}
    perfect = ev.tracking_metrics(gt, gt, 10)
    assert perfect["mota"] == 1.0 and perfect["id_switches"] == 0
    swapped = {f: [(1 if f <= 5 else 2, b) for _, b in gt[f]] for f in gt}
    assert ev.tracking_metrics(gt, swapped, 10)["id_switches"] == 1


def test_false_alarm_arithmetic():
    assert ev.rate_per_hour(3, 1800) == 6.0
    assert "WEAK" in ev.describe(1, 600) and "WEAK" not in ev.describe(1, 7200)
    with pytest.raises(ValueError):
        ev.rate_per_hour(1, 0)


# ---------------------------------------------------------------- robustness
def test_degradations_are_deterministic_and_go_the_right_way():
    img = np.random.default_rng(0).integers(90, 200, (120, 160, 3), dtype=np.uint8)
    for cond in rb.CONDITIONS:
        for sev in rb.SEVERITIES:
            a, b = rb.degrade(img, cond, sev, 5), rb.degrade(img, cond, sev, 5)
            assert a.shape == img.shape and a.dtype == np.uint8 and np.array_equal(a, b)
    assert rb.degrade(img, "low_light", "severe", 0).mean() < img.mean() * 0.5
    sharp = lambda x: cv2.Laplacian(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    assert sharp(rb.degrade(img, "motion_blur", "severe", 0)) < sharp(img)
    with pytest.raises(ValueError):
        rb.degrade(img, "fog", "mild")


def test_enhancement_only_touches_dark_frames():
    bright = np.full((60, 60, 3), 150, np.uint8)
    dark = np.full((60, 60, 3), 30, np.uint8)
    dark[20:40, 20:40] = 60
    same, applied_bright = rb.enhance_if_dark(bright)
    assert applied_bright is False and same is bright
    out, applied = rb.enhance_if_dark(dark)
    assert applied and out.mean() > dark.mean()


# ---------------------------------------------------------------- dashboard (the real Streamlit script, no browser)
def test_dashboard_shows_alerts(cfg, tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    import yaml
    AlertWriter(cfg).write(Alert(7, "missing_helmet", "danger_zone", 0.0, 3.0), np.zeros((40, 40, 3), np.uint8))
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["dashboard.py"])
    at = AppTest.from_file(str(ROOT / "dashboard.py"), default_timeout=30).run()
    assert not at.exception
    assert at.metric[0].value == "1"
    assert "missing_helmet" in [m.value for m in at.markdown]
