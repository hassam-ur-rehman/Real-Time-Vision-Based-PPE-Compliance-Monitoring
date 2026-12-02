"""Run the PPE pipeline on a video file, a webcam or an RTSP stream.

  python run.py --source samples/test.mp4 --weights weights/best.pt --save-video out.mp4 --no-display
  python run.py --pick-zone --source samples/test.mp4          # click the danger zone, saved into config.yaml
  python run.py --purge                                         # show what the retention rule would delete
  python run.py --purge --apply                                 # delete it

Face blur is ON in everything this script shows or saves. --no-blur turns it off (and prints a warning).
Alert snapshots are ALWAYS blurred, whatever the flags say.
"""
import argparse
import copy
import re
import statistics
import time
from pathlib import Path

import cv2
import numpy as np

from ppe.pipeline import Detector, Pipeline, draw, load_config
from ppe.privacy import AlertWriter, retention_apply, retention_plan
from ppe.violations import Zone

STAGES = ["decode", "detect", "associate", "track", "logic", "blur_and_log", "total"]


def open_source(source):
    live = str(source).isdigit() or str(source).startswith(("rtsp://", "http://", "https://"))
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else str(source))
    if not cap.isOpened():
        raise SystemExit(f"cannot open source: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    return cap, live, (fps if fps and fps > 1 else 25.0)


def run(cfg, source, detector=None, save_video=None, max_frames=None, display=False, blur=True):
    """Process a source. Returns a summary dict (per-stage median timings, alerts)."""
    cap, live, fps = open_source(source)
    pipe = Pipeline(cfg, detector or Detector(cfg), fps=fps, writer=AlertWriter(cfg), blur=blur)
    zone = Zone.from_config(cfg)
    writer, n, alerts, timings = None, 0, [], []
    banner_until, banner_text = -1.0, None
    t_start = time.time()
    try:
        while True:
            t0 = time.perf_counter()
            ok, frame = cap.read()
            decode_s = time.perf_counter() - t0
            if not ok or (max_frames and n >= max_frames):
                break
            ts = (time.time() - t_start) if live else n / fps          # video position, or wall clock when live
            res = pipe.process(frame, ts, decode_s)
            timings.append(res.timings_ms)
            for a in res.alerts:
                alerts.append(a)
                banner_until, banner_text = ts + 3.0, f"ALERT id{a.track_id}: {a.violation_type}"
            out = draw(res.shown, res, zone, banner_text if ts <= banner_until else None)
            if save_video:
                if writer is None:
                    h, w = out.shape[:2]
                    writer = cv2.VideoWriter(str(save_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                writer.write(out)
            if display:
                cv2.imshow("PPE monitor (q = quit)", out)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            n += 1
    finally:
        cap.release()
        if writer:
            writer.release()
        if display:
            cv2.destroyAllWindows()
    med = {k: round(statistics.median(t[k] for t in timings), 2) for k in STAGES} if timings else {}
    return {"frames": n, "fps_source": fps, "duration_s": round(n / fps, 2), "alerts": len(alerts), "median_ms": med,
            "end_to_end_fps": round(1000.0 / med["total"], 1) if med.get("total") else None, "_alerts": alerts}


def pick_zone(source, config_path):
    """Click the corners of the danger zone on the first frame. Enter = save, u = undo, q = quit."""
    cap, _, _ = open_source(source)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("cannot read a frame from the source")
    h, w = frame.shape[:2]
    pts = []
    cv2.namedWindow("pick zone")
    cv2.setMouseCallback("pick zone", lambda e, x, y, f, p: pts.append((x, y)) if e == cv2.EVENT_LBUTTONDOWN else None)
    while True:
        img = frame.copy()
        for p in pts:
            cv2.circle(img, p, 5, (0, 255, 255), -1)
        if len(pts) > 1:
            cv2.polylines(img, [np.array(pts, "int32")], len(pts) > 2, (0, 220, 255), 2)
        cv2.imshow("pick zone", img)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("u") and pts:
            pts.pop()
        elif k in (ord("q"), 27):
            cv2.destroyAllWindows()
            return
        elif k == 13 and len(pts) >= 3:
            break
    cv2.destroyAllWindows()
    save_zone(pts, w, h, config_path)


def save_zone(points_px, width, height, config_path):
    """Pixel points -> normalised polygon, written into the 'polygon:' line of the config (comments are kept)."""
    poly = [[round(min(max(x / width, 0.0), 1.0), 4), round(min(max(y / height, 0.0), 1.0), 4)] for x, y in points_px]
    text = Path(config_path).read_text()
    flat = "[" + ", ".join(f"[{x}, {y}]" for x, y in poly) + "]"
    new, n = re.subn(r"(?m)^(\s*polygon:).*$", lambda m: f"{m.group(1)} {flat}", text, count=1)
    if n != 1:
        raise SystemExit("no 'polygon:' line found in the config")
    Path(config_path).write_text(new)
    print("zone saved:", flat)
    return poly


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", help="video file, webcam index or rtsp:// url")
    ap.add_argument("--weights", default=None, help="overrides model.weights from the config")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--save-video", default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--no-blur", action="store_true", help="show/save WITHOUT face blur (privacy risk)")
    ap.add_argument("--pick-zone", action="store_true", help="draw the danger zone on the first frame")
    ap.add_argument("--purge", action="store_true", help="retention: remove alerts older than privacy.retention_days")
    ap.add_argument("--apply", action="store_true", help="with --purge: really delete (default is a dry run)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.purge:
        plan = retention_plan(cfg["alerts"]["jsonl"], cfg["alerts"]["dir"], cfg["privacy"]["retention_days"])
        print(f"older than {cfg['privacy']['retention_days']} days: {len(plan['records'])} records, {len(plan['files'])} files")
        if a.apply:
            print("deleted files:", retention_apply(cfg["alerts"]["jsonl"], plan))
        else:
            print("dry run: nothing deleted. Add --apply to delete.")
        return
    if not a.source:
        raise SystemExit("--source is required")
    if a.pick_zone:
        return pick_zone(a.source, a.config)
    if a.weights:
        cfg = copy.deepcopy(cfg)
        cfg["model"]["weights"] = a.weights
    if a.no_blur:
        print("WARNING: face blur is OFF for the displayed / saved video. Do not share this output. "
              "Alert snapshots stay blurred.")
    s = run(cfg, a.source, save_video=a.save_video, max_frames=a.max_frames, display=not a.no_display, blur=not a.no_blur)
    print({k: v for k, v in s.items() if not k.startswith("_")})


if __name__ == "__main__":
    main()
