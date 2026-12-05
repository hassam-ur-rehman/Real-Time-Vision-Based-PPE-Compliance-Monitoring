# Real-Time Vision-Based PPE Compliance Monitoring (AIC-304 CCP)

A camera watches a danger zone. The system detects people, helmets and vests, follows each worker with a
tracker, and raises **one** alert when a worker stays in the zone without a helmet or vest for longer than
3 seconds. It runs on a laptop CPU, keeps no raw footage, and stores only blurred snapshots and alert records.

```
frame -> detect (YOLO / RT-DETR) -> associate PPE to person -> track (ByteTrack) -> violation logic -> blur -> alert log -> dashboard
```

## Where things are

| File | What it does |
|---|---|
| `colab_train.ipynb` | **Colab, needs a GPU.** Builds the dataset, trains YOLO and RT-DETR, compares them, saves `best.pt` to Drive |
| `data/prepare_dataset.py`, `data/class_map.yaml` | Public dataset + your own labelled frames -> 5 classes, class balance report |
| `config.yaml` | Every threshold (confidence, 3 s dwell, zone polygon, smoothing, retention) |
| `ppe/association.py` | Which helmet / vest belongs to which person (box overlap + Hungarian, handles overlapping workers) |
| `ppe/violations.py` | Danger zone + time-based violation logic (smoothing, dwell, one alert per worker) |
| `ppe/privacy.py` | Face blur, alert log, retention |
| `ppe/pipeline.py` | Detector wrapper, ByteTrack tracker, the pipeline with per-stage timing |
| `run.py` | Run on video / webcam / RTSP; draw the zone; purge old alerts |
| `evaluate.py` | Detector sweep + mAP, error cases, tracking metrics (MOTA, IDF1), false alarms per hour |
| `optimise_benchmark.py` | Export + one optimisation (FP16 / INT8 / smaller size), fps, memory, 1/2/4 streams |
| `robustness.py` | Low light, motion blur, noise; recall per condition; low-light enhancement |
| `dashboard.py` | Local dashboard (127.0.0.1 only) |
| `tests/` | `pytest tests -q`: no weights, no GPU needed |
| `SETUP_GUIDE.md`, `ETHICS_NOTE.md` | For the technician; the impact note |

## Two places: Colab for training, your laptop for everything else

**Colab (GPU):** put `ppe-monitor.zip` in your Drive folder `ppe_project/`, open `colab_train.ipynb`, select T4 GPU, Run all.
Training 50 epochs of two detectors is only practical on a GPU.

**Laptop (VS Code, no GPU):** copy the chosen `best.pt` from Drive to `weights/best.pt`, then:

```
python -m venv .venv && .venv\Scripts\activate      # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
pytest tests -q
```

## Reproduce every result

| Task | Command | Output |
|---|---|---|
| Dataset + class balance | in the notebook (or `python data/prepare_dataset.py --download --out datasets/ppe`) | `results/dataset_*/class_balance.*` |
| Detector comparison | `colab_train.ipynb` | `results/comparison_<run>.csv`, trade-off chart |
| Confidence sweep, per-class recall, mAP | `python evaluate.py detect --weights weights/best.pt --data datasets/ppe/dataset.yaml --name yolo` | `results/detection/yolo/` |
| Error analysis (5+ cases) | `python evaluate.py errors --weights weights/best.pt --data datasets/ppe/dataset.yaml --conf 0.25` | `results/error_analysis/error_cases.csv` + crops |
| Tracking (MOTA, IDF1, ID switches) | `python evaluate.py tracking --video clip.mp4 --gt gt.txt --weights weights/best.pt` | `results/tracking/` |
| Draw the danger zone | `python run.py --pick-zone --source samples/site.mp4` | polygon saved in `config.yaml` |
| Demo video | `python run.py --source samples/site.mp4 --save-video demo.mp4 --no-display` | `demo.mp4`, `alerts/` |
| Optimise | `python optimise_benchmark.py optimise --weights weights/best.pt --method int8 --runtime openvino --data datasets/ppe/dataset.yaml` | exported model next to the weights |
| Speed, memory, per-stage latency | `python optimise_benchmark.py benchmark --source samples/clip1080p.mp4 --weights weights/best.pt --streams 1,2,4` | `results/benchmark/` |
| Robustness | `python robustness.py --weights weights/best.pt --data datasets/ppe/dataset.yaml --conf 0.25` (then add `--enhance`) | `results/robustness*/` |
| False alarms per hour | `python evaluate.py false-alarms run --source samples/normal.mp4`, fill `review.csv`, then `... recompute` | `results/false_alarms/` |
| Dashboard | `streamlit run dashboard.py --server.address 127.0.0.1` | |
| Delete old data | `python run.py --purge` (dry run), `--purge --apply` | |

## Decisions that are yours (write them in the report, with the reason)

1. **Which detector.** The brief asks you to compare and choose with measured numbers.
2. **Deployment confidence** (`model.conf`). `python evaluate.py detect` prints where `no_helmet` reaches recall 0.85 and what it costs in false positives.
3. **`association.unknown_policy`.** `ignore` = a person with no helmet box detected is not a violation (fewer false alarms, may miss some); `violation` = it is (more alerts, more false alarms).
4. **Which optimisation** (FP16, INT8 or smaller input) and **which robustness fix**.

## Things to know before you trust a number

- The test set is only as good as its source. Until you add your own labelled frames (`--local-dir`), it is 100 public images carved from the public validation set.
- Recall is measured at one confidence threshold with IoU 0.5; speed in the comparison table is the model alone, not the full pipeline. The benchmark measures the full pipeline.
- Degradations in `robustness.py` are made in code; they are not real dust, rain, fog or night footage.
- No oversampling is applied unless you run the dataset step with `--oversample-rare`; with it off, only the default training augmentation is used.
- Tracking is ByteTrack from Ultralytics; ID switches are possible when workers overlap. The violation logic copies the state of a track that vanished a moment ago to a new id in the same place (`timing.inherit_*`); two workers swapping places inside that time could inherit each other's state.
- RT-DETR export to ONNX/OpenVINO is more limited than YOLO export. If it fails, report it.

## Privacy and data retention

- Stored: alert records (`alerts/alerts.jsonl`: time, zone, track id, violation type) and one **blurred** snapshot per alert.
- Not stored: raw video or raw frames. Faces are blurred before any image is saved or shown (`ppe/privacy.py`). The demo video is blurred too, unless you pass `--no-blur`.
- Kept for `privacy.retention_days` (default 7 days), then removed by `python run.py --purge --apply`.
- Seen by: whoever can open the dashboard on the site computer. It listens on 127.0.0.1 only. See `ETHICS_NOTE.md`.

## Run record (fill in from YOUR runs)

| | |
|---|---|
| Random seed | 42 (`config.yaml`, Colab Settings) |
| Colab GPU | |
| Laptop CPU / RAM | 12th Gen Intel Core i5-1235U, 15.7 GB RAM, Windows 11, no GPU |
| Python and library versions | Python 3.14.4; ultralytics 8.4.224, torch 2.15.0+cpu, torchvision 0.29.2, opencv-python 5.0.0.93, numpy 2.5.3, pillow 13.0.0, streamlit 1.68.0 (full list: `pip freeze`) |
| Tests | `pytest tests -q`: 37 passed (laptop, 2026-12-05) |
| Team and contributions | `git shortlog -sn` and one paragraph per member |

## Results so far (laptop, before training)

### Person detection and face blur on 3 campus photos (2026-12-05)

No trained PPE model exists yet, so this check used the stock COCO model `yolo26m.pt` (person class only,
conf 0.25, imgsz 960) with the project's own `blur_frame`. With no helmet box, the blur falls back to the top 20%
of each person box (`privacy.blur.top_fraction`). Photos and outputs are in `samples/` (not in git: they show faces).

| Scene | Size | People found (confidence) | Face blur |
|---|---|---|---|
| `parking` (outdoor, people 10-40 m away) | 1600x1200 | 5 (0.85, 0.84, 0.81, 0.73, 0.39) | Covered. One box at 0.39 is a person far behind the cars |
| `lab` (indoor, seated behind monitors) | 1600x1200 | 3 (0.91, 0.76, 0.66) | **Failed for the seated people**: the box covers only the top of the head |
| `selfie` (4 people, close-up, one motorcycle helmet) | 720x532 | 4 (0.86, 0.86, 0.65, 0.33) | **Failed for all 4**: the top 20% of each box is mostly background above the head. The 0.33 box covers two people |

What this shows:
- **Privacy limit:** the top-20% fallback only works for standing, full-body people seen from a distance (the
  intended fixed, high camera). For seated, cut-off or close-up people, faces stay visible. With the trained model,
  `no_helmet` / `helmet` boxes take over and should fix most of these cases; check this again then.
- **Hard cases for labelling:** a motorcycle helmet (not a hard hat; `data/LOCAL_LABELLING.md` does not cover it,
  so decide and write the rule down. `no_helmet` is the safer choice), heavily overlapping heads, and people hidden
  behind furniture.
- None of these photos has a high-visibility vest, and the photos are at eye level rather than from a high camera, so
  they do not replace the 100 labelled frames from 3+ site-like scenes.

Draft labels (person boxes only, class 0) are in `samples/local_frames/` (`parking__0001`, `lab__0001`,
`selfie__0001`). Correct them and add helmet / no_helmet / vest / no_vest boxes in CVAT or Roboflow before use.
