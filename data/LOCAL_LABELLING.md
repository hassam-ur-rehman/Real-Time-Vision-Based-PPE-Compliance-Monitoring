# Labelling your own frames (at least 100)

The project needs at least 100 frames that **you** label, from local site footage or from scenes you recreate on campus with a phone. These also make your best test set, because they come from a different place than the public images.

## 1. Filming (before you label)

- Film **at least 3 different scenes** (different place, background, or camera position). The scene is what keeps train and test apart. Frames from one scene must never be on both sides, so with only one scene the script cannot build a local test set.
- Copy the real camera: fixed position, high up (4-8 m if you can: a balcony, a first-floor window, a tripod on a table), looking down at the workers.
- Include the hard cases: far-away workers, two workers overlapping, shadow or dim light, someone with a cap or orange shirt (look-alikes), a worker with no helmet and one with no vest.
- Borrow helmets and vests from the department (for example the civil engineering lab).
- Everyone filmed must agree. You will blur faces in anything you share or put in the report.

## 2. Pick frames

- Take a frame every 1-2 seconds, not every frame (neighbouring frames are almost identical).
- Name each file `<scene>__<number>.jpg` with **two underscores**, for example `gate__0001.jpg`, `yard__0014.jpg`. The text before `__` is the scene name, so give every scene its own short name.

## 3. Label (CVAT or Roboflow, both free)

Use exactly these 5 classes, in this order:

| id | class | draw a box around |
|---|---|---|
| 0 | person | the whole visible person |
| 1 | helmet | a helmet or hard hat that is being worn |
| 2 | no_helmet | the visible bare head (no helmet on it) |
| 3 | vest | a high-visibility vest being worn (the torso area it covers) |
| 4 | no_vest | the visible torso without a high-visibility vest |

Rules (these match the public dataset, so the two agree):

- Label only what you can **see**. If a worker's head is hidden behind a wall, do not label `no_helmet`. Being hidden is not the same as missing.
- A cap, beanie or hood is **no_helmet**. An orange shirt is **no_vest**, unless it is an actual high-visibility vest.
- Label even small, far-away workers. Those are the ones the real cameras will see.
- Every person gets a `person` box. Draw boxes tightly.

## 4. Export

Export in **YOLO** format (CVAT: "YOLO 1.1"; Roboflow: "YOLOv8"). Put each image and its `.txt` file **in one folder** (or in `images/` and `labels/` subfolders). If the export contains a class-name file (`classes.txt`, `obj.names` or `data.yaml`), keep it in that folder. The script reads the names from it. If there is none, the script assumes the ids in the table above.

## 5. Build the dataset

```
python data/prepare_dataset.py --public-dir cache/construction-ppe --local-dir path/to/your_frames --out datasets/ppe --overwrite
```

The script keeps about 70% of your scenes for training and holds out the other scenes as the **test set** (change this with `--test-scene-frac`). Check the printed notes: it tells you which scenes went to test.

## 6. Tracking clip (separate job, needed for MOTA / IDF1)

Pick one short clip (10-30 s) and label **every person with a track ID** in CVAT (track mode, export "MOT 1.1"). This is separate from the 100 frames above.
