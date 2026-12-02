"""Optimise the chosen detector (ONE method) and benchmark the whole pipeline on this machine.

The benchmark reports MEDIANS over the runs after warm-up frames. Every number comes from this run. Targets:
>= 10 fps end to end on a laptop CPU (or >= 15 fps on a GPU / edge board) for ONE 1080p stream, and < 4 GB memory.
Streams (bonus): one thread per stream, each with its own detector. Threads, because model inference and OpenCV run
outside the Python lock, and a process per stream costs far more memory.
"""
import argparse
import copy
import json
import platform
import shutil
import statistics
import threading
import time
from pathlib import Path

import cv2
import yaml

from evaluate import load_split
from ppe.pipeline import Detector, Pipeline, load_config

STAGES = ["decode", "detect", "associate", "track", "logic", "blur_and_log", "total"]


# ------------------------------------------------------------------ optimise
def calibration_yaml(data_yaml, n=200, out="results/calibration"):
    """Copy up to n TRAIN images into one folder and write a yaml whose val split is that folder."""
    pairs = load_split(data_yaml, "train")[:n]
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    for ip, lp in pairs:
        shutil.copy(ip, out / "images" / ip.name)
        if lp.exists():
            shutil.copy(lp, out / "labels" / lp.name)
    y = yaml.safe_load(Path(data_yaml).read_text())
    y.update({"path": str(out.resolve()), "train": "images", "val": "images", "test": "images"})
    (out / "calibration.yaml").write_text(yaml.safe_dump(y))
    return str(out / "calibration.yaml"), len(pairs)


def cmd_optimise(a):
    from ultralytics import YOLO
    model = YOLO(a.weights)
    if a.method == "fp16":
        path = model.export(format=a.runtime, imgsz=a.imgsz, half=True)
    elif a.method == "imgsz":
        path = model.export(format=a.runtime, imgsz=a.imgsz)
    else:
        if not a.data:
            raise SystemExit("--data is needed for int8 (calibration images come from its TRAIN split)")
        cal, n = calibration_yaml(a.data)
        print(f"INT8 calibration with {n} TRAIN images (test images are never used)")
        path = model.export(format=a.runtime, imgsz=a.imgsz, int8=True, data=cal)
    print("optimised model:", path, "\nNext: set model.weights (and model.imgsz for 'imgsz') in config.yaml, "
          "then run the benchmark and evaluate.py detect on the TEST split.")


# ------------------------------------------------------------------ benchmark
class Sampler(threading.Thread):
    """Samples the RSS memory and the CPU use of this process every 0.2 s."""

    def __init__(self):
        super().__init__(daemon=True)
        import psutil
        self.proc, self.stop, self.rss, self.cpu = psutil.Process(), threading.Event(), [], []
        self.proc.cpu_percent(None)

    def run(self):
        while not self.stop.is_set():
            self.rss.append(self.proc.memory_info().rss)
            self.cpu.append(self.proc.cpu_percent(None))
            time.sleep(0.2)


def gpu_percent():
    try:
        import pynvml
        pynvml.nvmlInit()
        return pynvml.nvmlDeviceGetUtilizationRates(pynvml.nvmlDeviceGetHandleByIndex(0)).gpu
    except Exception:
        return None


def run_stream(cfg, source, detector, warmup, max_frames, out):
    """Process one video; append per-frame timings (after warm-up) to out."""
    cap = cv2.VideoCapture(str(source))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    pipe = Pipeline(cfg, detector, fps=fps)
    n = 0
    while n < warmup + max_frames:
        t0 = time.perf_counter()
        ok, frame = cap.read()
        dec = time.perf_counter() - t0
        if not ok:
            break
        res = pipe.process(frame, n / fps, dec)
        if n >= warmup:
            out.append(res.timings_ms)
        n += 1
    cap.release()


def bench_once(cfg, source, warmup, max_frames, streams):
    samp, outs = Sampler(), [[] for _ in range(streams)]
    samp.start()
    dets = [Detector(cfg) for _ in range(streams)]
    threads = [threading.Thread(target=run_stream, args=(cfg, source, dets[i], warmup, max_frames, outs[i])) for i in range(streams)]
    [t.start() for t in threads]
    gpu = []
    while any(t.is_alive() for t in threads):
        g = gpu_percent()
        if g is not None:
            gpu.append(g)
        time.sleep(0.5)
    [t.join() for t in threads]
    samp.stop.set()
    samp.join()
    allt = [t for o in outs for t in o]
    med = {k: statistics.median(t[k] for t in allt) for k in STAGES} if allt else {}
    return {"median_ms": med, "fps_per_stream": 1000.0 / med["total"] if med else None,
            "peak_rss_mb": max(samp.rss) / 2 ** 20 if samp.rss else None,
            "cpu_percent": statistics.median(samp.cpu) if samp.cpu else None,
            "gpu_percent": statistics.median(gpu) if gpu else None}


def summarise(results):
    def med(key):
        v = [r[key] for r in results if r[key] is not None]
        return round(statistics.median(v), 2) if v else None
    return {"runs": len(results),
            "median_ms": {k: round(statistics.median(r["median_ms"][k] for r in results), 2) for k in STAGES},
            "fps_per_stream": med("fps_per_stream"), "peak_rss_mb": med("peak_rss_mb"),
            "cpu_percent": med("cpu_percent"), "gpu_percent": med("gpu_percent")}


def cmd_benchmark(a):
    cfg = load_config(a.config)
    if a.weights:
        cfg = copy.deepcopy(cfg)
        cfg["model"]["weights"] = a.weights
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"python": platform.python_version(), "platform": platform.platform(), "processor": platform.processor(),
              "weights": cfg["model"]["weights"], "imgsz": cfg["model"]["imgsz"], "warmup_frames": a.warmup,
              "seed": cfg["seed"], "streams": {}}
    for s in (int(x) for x in a.streams.split(",")):
        report["streams"][str(s)] = summarise([bench_once(cfg, a.source, a.warmup, a.max_frames, s) for _ in range(a.runs)])
        print(f"streams={s}:", report["streams"][str(s)])
    (out / "benchmark.json").write_text(json.dumps(report, indent=2))
    lines = ["| streams | detect ms | total ms | fps per stream | peak RSS MB | CPU % | GPU % |", "|---|---|---|---|---|---|---|"]
    for s, r in report["streams"].items():
        lines.append(f"| {s} | {r['median_ms']['detect']} | {r['median_ms']['total']} | {r['fps_per_stream']} | "
                     f"{r['peak_rss_mb']} | {r['cpu_percent']} | {r['gpu_percent']} |")
    (out / "benchmark.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), f"\nwritten to {out}. Write down this machine's CPU / RAM / GPU next to the numbers (README).")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("optimise")
    o.add_argument("--weights", required=True)
    o.add_argument("--method", choices=["fp16", "int8", "imgsz"], required=True)
    o.add_argument("--runtime", default="onnx", help="onnx, openvino or engine (TensorRT)")
    o.add_argument("--imgsz", type=int, default=640)
    o.add_argument("--data", default=None, help="dataset yaml (needed for int8)")
    b = sub.add_parser("benchmark")
    b.add_argument("--source", required=True)
    b.add_argument("--weights", default=None)
    b.add_argument("--config", default="config.yaml")
    b.add_argument("--runs", type=int, default=3)
    b.add_argument("--warmup", type=int, default=20)
    b.add_argument("--max-frames", type=int, default=200)
    b.add_argument("--streams", default="1", help="e.g. 1,2,4")
    b.add_argument("--out", default="results/benchmark")
    a = ap.parse_args()
    cmd_optimise(a) if a.cmd == "optimise" else cmd_benchmark(a)


if __name__ == "__main__":
    main()
