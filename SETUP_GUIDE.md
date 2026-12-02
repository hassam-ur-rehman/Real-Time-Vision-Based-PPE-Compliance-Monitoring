# Setup guide for a technician

You do not need to know the code. You need: the computer, the camera (or a recorded video), and the file
`best.pt` (or the optimised model file) given by the team.

## 1. Install (once)
1. Install Python 3.10 or newer.
2. Open a terminal in the project folder and run:
   ```
   python -m venv .venv
   .venv\Scripts\activate          (Linux/macOS: source .venv/bin/activate)
   pip install -r requirements.txt
   ```
3. Copy the model file into the folder `weights/` and name it `best.pt` (if you were given an optimised file such as
   `best.onnx`, put it there instead and set `model.weights` in `config.yaml` to its name; set `model.imgsz` to the size
   the team tells you).

## 2. Check that it works
```
pytest tests -q
```
All tests should pass. They need no model and no camera.

## 3. Mark the danger zone
Get one picture from the camera as a short video file, then run:
```
python run.py --pick-zone --source samples/site.mp4
```
Click the corners of the dangerous area on the picture, press **Enter** to save (**u** = undo, **q** = quit).
The zone is saved in `config.yaml`. If the camera is moved, do this again.

## 4. Start watching
Video file:  `python run.py --source samples/site.mp4 --save-video check.mp4 --no-display`
Camera:      `python run.py --source 0`        (a number = webcam)   or   `python run.py --source rtsp://...`
Press **q** in the video window to stop. The picture shows a box and an id on every worker; red = missing PPE.
Faces are blurred in the picture and in every saved file.

## 5. See the alerts
```
streamlit run dashboard.py --server.address 127.0.0.1
```
Open the address it prints (it only works on this computer). You see a blurred snapshot, the time, the zone and the
worker id for each alert. Use the left side to filter by type and time.

Alerts are saved in the folder `alerts/`.

## 6. Data is removed after a few days
Alerts and snapshots older than `privacy.retention_days` (7 by default, in `config.yaml`) are deleted by:
```
python run.py --purge            (only shows what would be deleted)
python run.py --purge --apply    (deletes)
```
Run the second command once a day (for example with the Windows Task Scheduler or cron).

## 7. If something is wrong
| Problem | What to do |
|---|---|
| "weights not found" | The model file is not in `weights/` or has another name |
| Video is slow (low fps) | Close other programs. Tell the team: they can use the optimised model or a smaller `model.imgsz` |
| Too many false alerts | Tell the team: they change `model.conf` or the zone in `config.yaml` |
| An alert for a worker who wore PPE | Keep the blurred snapshot and tell the team (it is used to improve the system) |
| No alerts at all although a worker has no helmet | Check that the worker stands inside the marked zone (the feet must be inside it) and stays 3 seconds |
