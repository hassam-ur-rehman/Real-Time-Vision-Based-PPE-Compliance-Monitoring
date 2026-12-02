"""Measurements for the detector, the errors, the tracker and the false alarms. Everything is written to results/.

How a prediction is scored: it is a hit if it has the right class and IoU >= 0.5 with a ground-truth box. A
prediction and a ground-truth box are each used at most once (highest confidence first).
The deployment confidence is NOT chosen here: the sweep prints the numbers, the decision is yours.
"""
import argparse
import copy
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from ppe.types import CLASS_NAMES, iou

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


# ------------------------------------------------------------------ matching and dataset reading
def match_class(preds, gts, iou_thr=0.5):
    """preds: [(box, conf)], gts: [box] of ONE class in ONE image. Returns (tp idx, fp idx, fn idx)."""
    used, tp, fp = set(), [], []
    for i in sorted(range(len(preds)), key=lambda i: -preds[i][1]):
        best, best_iou = None, iou_thr
        for j, g in enumerate(gts):
            o = iou(preds[i][0], g)
            if j not in used and o >= best_iou:
                best, best_iou = j, o
        if best is None:
            fp.append(i)
        else:
            used.add(best)
            tp.append(i)
    return tp, fp, [j for j in range(len(gts)) if j not in used]


def count_image(preds, gts, conf_thr, iou_thr=0.5):
    """TP / FP / FN per class for one image. preds: [(name, box, conf)], gts: [(name, box)]."""
    out = {}
    for name in CLASS_NAMES:
        p = [(b, c) for n, b, c in preds if n == name and c >= conf_thr]
        tp, fp, fn = match_class(p, [b for n, b in gts if n == name], iou_thr)
        out[name] = {"tp": len(tp), "fp": len(fp), "fn": len(fn)}
    return out


def add_counts(total, one):
    for name, d in one.items():
        t = total.setdefault(name, {"tp": 0, "fp": 0, "fn": 0})
        for k in t:
            t[k] += d[k]


def prf(c):
    """precision, recall, f1 from tp/fp/fn (None where undefined)."""
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    return p, r, f


def load_split(data_yaml, split="test"):
    """[(image_path, label_path)] for a split of a YOLO dataset yaml."""
    y = yaml.safe_load(Path(data_yaml).read_text())
    root = Path(y.get("path", Path(data_yaml).parent))
    if not root.is_absolute():
        root = (Path(data_yaml).parent / root).resolve()
    folder = Path(y[split]) if Path(y[split]).is_absolute() else root / y[split]
    out = []
    for img in sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXT):
        parts = list(img.parts)
        if "images" in parts:
            parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
        out.append((img, Path(*parts).with_suffix(".txt")))
    return out


def read_labels(label_path, width, height):
    """YOLO txt (class cx cy w h, normalised) -> [(class_name, (x1, y1, x2, y2) in pixels)]."""
    out = []
    if Path(label_path).exists():
        for line in Path(label_path).read_text().splitlines():
            p = line.split()
            if len(p) >= 5:
                c, (cx, cy, w, h) = int(p[0]), (float(v) for v in p[1:5])
                out.append((CLASS_NAMES[c], ((cx - w / 2) * width, (cy - h / 2) * height,
                                             (cx + w / 2) * width, (cy + h / 2) * height)))
    return out


def predict_image(model, img, imgsz, conf, device=None, iou_thr=0.5):
    res = model.predict(img, imgsz=imgsz, conf=conf, iou=iou_thr, device=device, verbose=False)[0]
    out = []
    if res.boxes is not None and len(res.boxes):
        for b, c, k in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.boxes.cls.cpu().numpy().astype(int)):
            out.append((CLASS_NAMES[k], tuple(float(v) for v in b), float(c)))
    return out


def collect_predictions(model, pairs, imgsz=640, device=None):
    """Run the model ONCE at a very low confidence; every threshold of the sweep is then just a filter."""
    preds, gts = [], []
    for ip, lp in pairs:                    # one image per call: a list of paths would hold every result in memory
        img = cv2.imread(str(ip))
        preds.append(predict_image(model, img, imgsz, 0.001, device))
        gts.append(read_labels(lp, img.shape[1], img.shape[0]))
    return preds, gts


def sweep(preds, gts, thresholds):
    """One row per (threshold, class): tp, fp, fn, precision, recall, f1, false positives per image."""
    rows = []
    for thr in thresholds:
        total = {}
        for p, g in zip(preds, gts):
            add_counts(total, count_image(p, g, thr))
        for name in CLASS_NAMES:
            c = total.get(name, {"tp": 0, "fp": 0, "fn": 0})
            p, r, f = prf(c)
            rows.append({"conf": round(float(thr), 4), "class": name, **c, "precision": p, "recall": r, "f1": f,
                         "fp_per_image": c["fp"] / max(1, len(gts))})
    return rows


# ------------------------------------------------------------------ detect: confidence sweep + mAP + plots
def cmd_detect(a):
    from ultralytics import YOLO
    model = YOLO(a.weights)
    name = a.name or Path(a.weights).parent.parent.name
    out = Path("results/detection") / name
    out.mkdir(parents=True, exist_ok=True)
    pairs = load_split(a.data, a.split)
    if not pairs:
        raise SystemExit(f"no images found for split '{a.split}' in {a.data}")
    preds, gts = collect_predictions(model, pairs, a.imgsz, a.device)
    rows = sweep(preds, gts, [round(float(x), 2) for x in np.arange(0.05, 0.601, 0.05)])
    fine = sweep(preds, gts, [round(float(x), 2) for x in np.arange(0.01, 0.951, 0.01)])
    with open(out / "sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {"name": name, "weights": a.weights, "split": a.split, "images": len(pairs), "imgsz": a.imgsz}
    if not a.no_map:
        v = model.val(data=a.data, split=a.split, imgsz=a.imgsz, conf=0.001, device=a.device, verbose=False, plots=False)
        summary["map50"], summary["map50_95"] = float(v.box.map50), float(v.box.map)
    ok = [r for r in fine if r["class"] == a.target_class and r["recall"] is not None and r["recall"] >= a.target_recall]
    hit = max(ok, key=lambda r: r["conf"]) if ok else None
    summary["target"] = {"class": a.target_class, "recall": a.target_recall,
                         "highest_conf_that_reaches_it": hit["conf"] if hit else None,
                         "precision_there": hit["precision"] if hit else None,
                         "fp_per_image_there": hit["fp_per_image"] if hit else None}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for key in ("recall", "precision"):
        fig, ax = plt.subplots(figsize=(6, 4), dpi=130)
        for n in CLASS_NAMES:
            rr = [r for r in rows if r["class"] == n and r[key] is not None]
            ax.plot([r["conf"] for r in rr], [r[key] for r in rr], marker="o", ms=3, label=n)
        ax.set(xlabel="confidence threshold", ylabel=key, title=f"{key.capitalize()} vs confidence", ylim=(0, 1.02))
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(out / f"{key}_vs_conf.png"); plt.close(fig)

    print(f"{name}: {len(pairs)} images, split={a.split}\nper class at each threshold (recall/precision):")
    for n in CLASS_NAMES:
        print(f"  {n:10s} " + " ".join(f"{r['conf']:.2f}:{r['recall'] if r['recall'] is not None else float('nan'):.2f}/"
                                       f"{r['precision'] if r['precision'] is not None else float('nan'):.2f}"
                                       for r in rows if r["class"] == n))
    if "map50" in summary:
        print(f"mAP@0.5 = {summary['map50']:.3f}   mAP@0.5:0.95 = {summary['map50_95']:.3f}")
    if hit:
        print(f"{a.target_class} reaches recall {a.target_recall} up to confidence {hit['conf']:.2f}; there precision = "
              f"{hit['precision']:.3f}, false positives per image = {hit['fp_per_image']:.3f}")
    else:
        print(f"{a.target_class} never reaches recall {a.target_recall} at any confidence for this model.")
    print(f"The deployment threshold is NOT chosen here: you decide it. Files in {out}")


# ------------------------------------------------------------------ errors: missed / wrong detections with heuristic tags
def crop(img, box):
    """The box region; a box that is empty or outside the image gives a small grey square instead of nothing."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    c = img[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    return c if c.size else np.full((16, 16, 3), 128, np.uint8)


def auto_tags(img, box, other_person_boxes=()):
    """HEURISTIC tags, not confirmed causes: small (box < 3% of image height), crowded (IoU > 0.3 with another
    person), dark (mean grey < 60), blurry (Laplacian variance < 60)."""
    tags = []
    if (box[3] - box[1]) < 0.03 * img.shape[0]:
        tags.append("small")
    if any(iou(box, o) > 0.3 for o in other_person_boxes):
        tags.append("crowded")
    g = cv2.cvtColor(crop(img, box), cv2.COLOR_BGR2GRAY)
    if g.mean() < 60:
        tags.append("dark")
    if g.shape[0] >= 3 and g.shape[1] >= 3 and cv2.Laplacian(g, cv2.CV_64F).var() < 60:
        tags.append("blurry")
    return tags


def contact_sheet(items, path, cell=160, cols=6):
    rows = (len(items) + cols - 1) // cols
    sheet = np.full((rows * (cell + 18), cols * cell, 3), 255, np.uint8)
    for k, (im, label) in enumerate(items):
        r, c = divmod(k, cols)
        s = cell / max(im.shape[:2])
        im = cv2.resize(im, (max(1, int(im.shape[1] * s)), max(1, int(im.shape[0] * s))))
        y, x = r * (cell + 18), c * cell
        sheet[y:y + im.shape[0], x:x + im.shape[1]] = im
        cv2.putText(sheet, label, (x + 2, y + cell + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), sheet)


def cmd_errors(a):
    from collections import Counter, defaultdict
    from ultralytics import YOLO
    out = Path(a.out)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    (out / "context").mkdir(parents=True, exist_ok=True)
    pairs = load_split(a.data, a.split)
    preds, gts = collect_predictions(YOLO(a.weights), pairs, a.imgsz, a.device)
    rows, by_tag, fn_table = [], defaultdict(list), defaultdict(Counter)
    n = 0
    for i, (p, g) in enumerate(zip(preds, gts)):
        cases = []
        for name in CLASS_NAMES:
            pp = [(b, c) for nm, b, c in p if nm == name and c >= a.conf]
            gg = [b for nm, b in g if nm == name]
            _, fp, fn = match_class(pp, gg)
            cases += [("FN", name, gg[j]) for j in fn] + [("FP", name, pp[j][0]) for j in fp]
        if not cases:
            continue
        img = cv2.imread(str(pairs[i][0]))
        for kind, cls, box in cases:
            tags = auto_tags(img, box, [b for c, b in g if c == "person" and b != box])
            stem = f"{n:04d}_{kind}_{cls}"
            n += 1
            cv2.imwrite(str(out / "crops" / f"{stem}.jpg"), crop(img, box))
            ctx = img.copy()
            for _, b in g:
                cv2.rectangle(ctx, tuple(int(v) for v in b[:2]), tuple(int(v) for v in b[2:]), (60, 200, 60), 1)
            for _, b, c in p:
                if c >= a.conf:
                    cv2.rectangle(ctx, tuple(int(v) for v in b[:2]), tuple(int(v) for v in b[2:]), (40, 40, 230), 1)
            cv2.rectangle(ctx, tuple(int(v) for v in box[:2]), tuple(int(v) for v in box[2:]), (0, 255, 255), 3)
            cv2.putText(ctx, f"{kind}: green=ground truth, red=prediction, yellow=this case", (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imwrite(str(out / "context" / f"{stem}.jpg"), ctx)
            rows.append({"image": pairs[i][0].name, "class": cls, "kind": kind, "auto_tags": ";".join(tags),
                         "confirmed_cause": "", "proposed_fix": "", "crop": f"crops/{stem}.jpg", "context": f"context/{stem}.jpg"})
            for t in (tags or ["no_tag"]):
                by_tag[t].append((crop(img, box), f"{cls[:9]} {kind}"))
                if kind == "FN":
                    fn_table[cls][t] += 1
    with open(out / "error_cases.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "class", "kind", "auto_tags", "confirmed_cause", "proposed_fix", "crop", "context"])
        w.writeheader()
        w.writerows(rows)
    for tag, items in by_tag.items():
        contact_sheet(items[:60], out / f"contact_{tag}.jpg")
    cols = ["small", "crowded", "dark", "blurry", "no_tag"]
    print(f"{len(rows)} error cases at confidence {a.conf} on {len(pairs)} images\nfalse negatives per class per tag:")
    print(f"{'class':12s}" + "".join(f"{t:>9s}" for t in cols))
    for cls in CLASS_NAMES:
        print(f"{cls:12s}" + "".join(f"{fn_table[cls][t]:9d}" for t in cols))
    print(f"NEXT (yours): open the images in {out}, fill confirmed_cause and proposed_fix for at least 5 different "
          "cases in error_cases.csv. The tags are only heuristics.")


# ------------------------------------------------------------------ tracking: MOTA, IDF1, ID switches
def read_mot(path):
    """MOT 1.1 text (frame, id, x, y, w, h, ...) -> {frame: [(id, (x1, y1, x2, y2))]}."""
    frames = {}
    for line in Path(path).read_text().splitlines():
        p = line.strip().split(",")
        if len(p) >= 6:
            f, i, x, y, w, h = int(float(p[0])), int(float(p[1])), *(float(v) for v in p[2:6])
            frames.setdefault(f, []).append((i, (x, y, x + w, y + h)))
    return frames


def write_mot(frames, path):
    Path(path).write_text("".join(f"{f},{i},{b[0]:.2f},{b[1]:.2f},{b[2] - b[0]:.2f},{b[3] - b[1]:.2f},1,1,1\n"
                                  for f in sorted(frames) for i, b in frames[f]))


def tracking_metrics(gt, pred, n_frames):
    """gt, pred: {frame: [(id, box)]}. IoU 0.5 matching. Returns MOTA, IDF1, ID switches and counts."""
    import motmetrics as mm
    acc = mm.MOTAccumulator(auto_id=False)
    for f in range(1, n_frames + 1):
        g, p = gt.get(f, []), pred.get(f, [])
        d = np.full((len(g), len(p)), np.nan)
        for i, (_, gb) in enumerate(g):
            for j, (_, pb) in enumerate(p):
                if iou(gb, pb) >= 0.5:
                    d[i, j] = 1.0 - iou(gb, pb)
        acc.update([i for i, _ in g], [i for i, _ in p], d, frameid=f)
    s = mm.metrics.create().compute(acc, metrics=["mota", "idf1", "num_switches", "num_misses",
                                                   "num_false_positives", "num_objects"], name="clip").iloc[0]
    return {"mota": float(s["mota"]), "idf1": float(s["idf1"]), "id_switches": int(s["num_switches"]),
            "misses": int(s["num_misses"]), "false_positives": int(s["num_false_positives"]), "gt_boxes": int(s["num_objects"])}


def cmd_tracking(a):
    from ppe.pipeline import Detector, Tracker, load_config
    cfg = load_config(a.config)
    if a.weights:
        cfg = copy.deepcopy(cfg)
        cfg["model"]["weights"] = a.weights
    conf = a.conf if a.conf is not None else cfg["model"]["conf"]
    det = Detector(cfg)
    cap = cv2.VideoCapture(str(a.video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    tracker, pred, f = Tracker(cfg, fps), {}, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        f += 1
        persons = [d for d in det.detect(frame) if d.name == "person" and d.conf >= conf]
        pred[f] = [(t.track_id, t.box) for t, _ in tracker.update(persons, (f - 1) / fps)]
    cap.release()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_mot(pred, out / "pred.txt")
    res = tracking_metrics(read_mot(a.gt), pred, f)
    res.update({"person_conf_threshold": conf, "frames": f, "fps": fps, "iou_match": 0.5})
    (out / "tracking_metrics.json").write_text(json.dumps(res, indent=2))
    table = ("| metric | value |\n|---|---|\n" + f"| person confidence threshold | {conf} |\n| MOTA | {res['mota']:.3f} |\n"
             f"| IDF1 | {res['idf1']:.3f} |\n| ID switches | {res['id_switches']} |\n| misses | {res['misses']} |\n"
             f"| false positives | {res['false_positives']} |\n| GT boxes | {res['gt_boxes']} |\n")
    (out / "tracking_metrics.md").write_text(table)
    print(table)


# ------------------------------------------------------------------ false alarms per hour
REVIEW = Path("results/false_alarms")
COL = "true_alert (yes/no)"


def rate_per_hour(n, seconds):
    if seconds <= 0:
        raise ValueError("footage duration must be positive")
    return n / (seconds / 3600.0)


def describe(n, seconds, label="false alarms"):
    hours = seconds / 3600.0
    s = (f"{n} {label} in {hours:.3f} h ({seconds / 60:.1f} min) of footage = {rate_per_hour(n, seconds):.2f} per hour "
         "(target < 2)")
    return s + (". WEAK ESTIMATE: under 1 hour of footage gives a very wide margin of error." if hours < 1 else "")


def cmd_false_alarms(a):
    if a.mode == "recompute":
        run = json.loads((REVIEW / "run.json").read_text())
        rows = list(csv.DictReader(open(REVIEW / "review.csv")))
        v = [str(r.get(COL, "")).strip().lower() for r in rows]
        print(f"reviewed: {v.count('yes')} true alerts, {v.count('no')} false alarms, "
              f"{len(v) - v.count('yes') - v.count('no')} not reviewed yet")
        print(describe(v.count("no"), run["duration_s"]))
        return
    from run import run as run_pipeline
    from ppe.pipeline import load_config
    cfg = load_config(a.config)
    if a.weights:
        cfg = copy.deepcopy(cfg)
        cfg["model"]["weights"] = a.weights
    REVIEW.mkdir(parents=True, exist_ok=True)
    s = run_pipeline(cfg, a.source, max_frames=a.max_frames, display=False)
    rows = [{"video_time_s": round(al.alert_time, 2), "track_id": al.track_id, "violation_type": al.violation_type,
             "snapshot": al.snapshot or "", COL: ""} for al in s["_alerts"]]
    with open(REVIEW / "review.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video_time_s", "track_id", "violation_type", "snapshot", COL])
        w.writeheader()
        w.writerows(rows)
    (REVIEW / "run.json").write_text(json.dumps({"source": str(a.source), "duration_s": s["duration_s"], "alerts": len(rows)}))
    print(describe(len(rows), s["duration_s"], "alerts (all false IF the footage has no violation)"))
    print(f"NEXT: open {REVIEW / 'review.csv'}, look at each snapshot, fill '{COL}', then run: "
          "python evaluate.py false-alarms recompute")


# ------------------------------------------------------------------ command line
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("detect")
    d.add_argument("--weights", required=True)
    d.add_argument("--data", required=True, help="dataset yaml")
    d.add_argument("--split", default="test")
    d.add_argument("--name", default=None)
    d.add_argument("--imgsz", type=int, default=640)
    d.add_argument("--device", default=None)
    d.add_argument("--target-class", default="no_helmet")
    d.add_argument("--target-recall", type=float, default=0.85)
    d.add_argument("--no-map", action="store_true", help="skip the Ultralytics mAP run")
    e = sub.add_parser("errors")
    e.add_argument("--weights", required=True)
    e.add_argument("--data", required=True)
    e.add_argument("--conf", type=float, required=True, help="deployment confidence (your decision)")
    e.add_argument("--split", default="test")
    e.add_argument("--imgsz", type=int, default=640)
    e.add_argument("--device", default=None)
    e.add_argument("--out", default="results/error_analysis")
    t = sub.add_parser("tracking")
    t.add_argument("--video", required=True)
    t.add_argument("--gt", required=True, help="MOT 1.1 ground truth (CVAT track mode export)")
    t.add_argument("--weights", default=None)
    t.add_argument("--config", default="config.yaml")
    t.add_argument("--conf", type=float, default=None)
    t.add_argument("--out", default="results/tracking")
    f = sub.add_parser("false-alarms")
    f.add_argument("mode", choices=["run", "recompute"])
    f.add_argument("--source")
    f.add_argument("--weights", default=None)
    f.add_argument("--config", default="config.yaml")
    f.add_argument("--max-frames", type=int, default=None)
    a = ap.parse_args()
    {"detect": cmd_detect, "errors": cmd_errors, "tracking": cmd_tracking, "false-alarms": cmd_false_alarms}[a.cmd](a)


if __name__ == "__main__":
    main()
