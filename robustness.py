"""Robustness test: degrade the TEST images in code and measure recall per condition. Then improve the weakest.

  python robustness.py --weights weights/best.pt --data /content/ppe/dataset.yaml --conf 0.25            # before
  python robustness.py --weights weights/best.pt --data /content/ppe/dataset.yaml --conf 0.25 --enhance  # after

Conditions: low light, motion blur, Gaussian noise, shot noise; three severities each, fixed seeds. The degraded
images are saved ONCE under results/robustness/<condition>_<severity>/, so the experiment is reproducible.
--enhance applies low-light enhancement (CLAHE + gamma, only on dark frames) before the detector: the improvement.

Only TEST frames are degraded here. If you try targeted fine-tuning instead, make the stress images from the
TRAIN split only, with other seeds: never from test frames.
These effects are made in code; they are not the same as real dust, rain, fog or night footage, so a good result
here does not prove the system works in those conditions.
"""
import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from evaluate import add_counts, count_image, load_split, predict_image, prf, read_labels
from ppe.types import CLASS_NAMES

SEVERITIES = ["mild", "medium", "severe"]
CONDITIONS = ["low_light", "motion_blur", "gaussian_noise", "shot_noise"]
LOW_LIGHT = {"mild": (0.6, 1.3, 3.0), "medium": (0.4, 1.8, 5.0), "severe": (0.2, 2.4, 8.0)}   # brightness, gamma, noise sigma
MOTION = {"mild": 7, "medium": 15, "severe": 25}                                               # kernel length in pixels
GAUSS = {"mild": 8.0, "medium": 18.0, "severe": 30.0}                                          # sigma in grey levels
SHOT = {"mild": 40.0, "medium": 15.0, "severe": 6.0}                                           # photons per full-scale pixel
BASE_SEED = 1234
DARK_THRESHOLD = 70.0          # mean grey level below which a frame counts as dark


def _clip(x):
    return np.clip(x, 0, 255).astype(np.uint8)


def degrade(img, condition, severity, seed=0):
    """BGR uint8 image -> degraded copy of the same size. Deterministic for a given seed."""
    rng = np.random.default_rng(seed)
    if condition == "low_light":
        b, g, s = LOW_LIGHT[severity]
        return _clip(255.0 * (img.astype(np.float32) / 255.0) ** g * b + rng.normal(0, s, img.shape))
    if condition == "motion_blur":
        n, angle = MOTION[severity], float(rng.uniform(0, 180))
        k, c = np.zeros((n, n), np.float32), (n - 1) / 2.0
        dx, dy = np.cos(np.radians(angle)) * c, np.sin(np.radians(angle)) * c
        cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1.0, 1)
        return cv2.filter2D(img, -1, k / k.sum(), borderType=cv2.BORDER_REFLECT)
    if condition == "gaussian_noise":
        return _clip(img.astype(np.float32) + rng.normal(0, GAUSS[severity], img.shape))
    if condition == "shot_noise":
        scale = SHOT[severity]
        return _clip(rng.poisson(img.astype(np.float32) / 255.0 * scale) / scale * 255.0)
    raise ValueError(f"unknown condition {condition}; choose from {CONDITIONS}")


def enhance_if_dark(img, threshold=DARK_THRESHOLD, gamma=0.6):
    """CLAHE on the lightness channel + a gamma lift, only when the frame is dark. Returns (image, applied)."""
    if float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean()) >= threshold:
        return img, False
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    lut = np.array([255.0 * (i / 255.0) ** gamma for i in range(256)]).astype(np.uint8)
    return cv2.LUT(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), lut), True


def save_degraded(pairs, cond, sev, root):
    """Write the degraded images (and copies of the labels) once. Returns the dataset yaml path."""
    d = Path(root) / f"{cond}_{sev}"
    (d / "images" / "test").mkdir(parents=True, exist_ok=True)
    (d / "labels" / "test").mkdir(parents=True, exist_ok=True)
    for k, (ip, lp) in enumerate(pairs):
        target = d / "images" / "test" / ip.name
        if not target.exists():
            cv2.imwrite(str(target), degrade(cv2.imread(str(ip)), cond, sev, BASE_SEED + k))
        if lp.exists():
            shutil.copy(lp, d / "labels" / "test" / lp.name)
    (d / "data.yaml").write_text(yaml.safe_dump({"path": str(d.resolve()), "train": "images/test", "val": "images/test",
                                                 "test": "images/test", "names": dict(enumerate(CLASS_NAMES))}))
    return d / "data.yaml"


def recall_on(model, pairs, conf, imgsz, device, enhance):
    total, extra = {}, []
    for ip, lp in pairs:
        img = cv2.imread(str(ip))
        t0 = time.perf_counter()
        x = enhance_if_dark(img)[0] if enhance else img
        extra.append((time.perf_counter() - t0) * 1000.0)
        add_counts(total, count_image(predict_image(model, x, imgsz, conf, device), read_labels(lp, img.shape[1], img.shape[0]), conf))
    return {n: prf(total[n])[1] for n in CLASS_NAMES}, float(np.mean(extra))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--conf", type=float, required=True, help="deployment confidence")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--enhance", action="store_true")
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.weights)
    out = Path("results/robustness_enhanced" if a.enhance else "results/robustness")
    out.mkdir(parents=True, exist_ok=True)
    pairs = load_split(a.data, "test")
    rows = []
    for cond, sev in [("clean", "none")] + [(c, s) for c in CONDITIONS for s in SEVERITIES]:
        use = pairs if cond == "clean" else load_split(str(save_degraded(pairs, cond, sev, "results/robustness")), "test")
        rec, extra = recall_on(model, use, a.conf, a.imgsz, a.device, a.enhance)
        rows.append({"condition": cond, "severity": sev, **{f"recall_{n}": rec[n] for n in CLASS_NAMES},
                     "extra_ms_per_frame": round(extra, 3)})
        print(rows[-1])
    with open(out / "robustness.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def score(r):                    # weakest = lowest mean of person and no_helmet recall
        v = [x for x in (r["recall_person"], r["recall_no_helmet"]) if x is not None]
        return float(np.mean(v)) if v else 1.0

    weakest = min((r for r in rows if r["condition"] != "clean"), key=score)
    (out / "summary.json").write_text(json.dumps({"conf": a.conf, "enhance": a.enhance,
                                                  "weakest": [weakest["condition"], weakest["severity"]], "rows": rows}, indent=2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(11, 4), dpi=130)
    ax.bar(x - 0.19, [r["recall_person"] or 0 for r in rows], 0.38, label="person recall")
    ax.bar(x + 0.19, [r["recall_no_helmet"] or 0 for r in rows], 0.38, label="no_helmet recall")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['condition']}\n{r['severity']}" for r in rows], fontsize=7)
    ax.set(ylim=(0, 1.05), title=f"Recall under degradations at confidence {a.conf}" + (" (with enhancement)" if a.enhance else ""))
    ax.legend(); ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "robustness_recall.png"); plt.close(fig)
    print(f"weakest condition (lowest mean of person and no_helmet recall): {weakest['condition']} / {weakest['severity']}\nfiles in {out}")


if __name__ == "__main__":
    main()
