"""Tests for data/prepare_dataset.py. They use tiny generated images, no big download."""
import sys
from collections import Counter
from pathlib import Path

import pytest
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import prepare_dataset as pd  # noqa: E402

TARGET = ["person", "helmet", "no_helmet", "vest", "no_vest"]
SRC_MAP = {"person": "person", "helmet": "helmet", "no_helmet": "no_helmet", "vest": "vest", "no_vest": "no_vest"}
DROPPED = {"gloves"}


def make_img(path: Path, colour):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 48), colour).save(path)


def make_public(root: Path):
    """Mini public dataset whose class IDS ARE SHUFFLED compared with our order."""
    names = {0: "gloves", 1: "Person", 2: "no_vest", 3: "helmet", 4: "vest", 5: "no_helmet"}
    root.mkdir(parents=True)
    (root / "data.yaml").write_text(yaml.safe_dump({"names": names}))
    n = 0
    for split, count in (("train", 6), ("val", 4)):
        for i in range(count):
            n += 1
            make_img(root / "images" / split / f"a{n}.jpg", (n * 9 % 255, n * 17 % 255, n * 31 % 255))
            lab = root / "labels" / split
            lab.mkdir(parents=True, exist_ok=True)
            # person, no_vest, a glove (dropped)
            (lab / f"a{n}.txt").write_text("1 0.5 0.5 0.4 0.8\n2 0.5 0.6 0.3 0.3\n0 0.2 0.2 0.1 0.1\n")
    return root


def make_local(root: Path, scenes=("gate", "yard", "crane"), frames=3):
    k = 0
    for sc in scenes:
        for f in range(frames):
            k += 1
            make_img(root / f"{sc}__{f:04d}.jpg", (200 - k * 5, 10 * k % 255, 77))
            (root / f"{sc}__{f:04d}.txt").write_text("0 0.5 0.5 0.3 0.6\n2 0.5 0.3 0.1 0.1\n")
    return root


def test_class_ids_are_mapped_by_name_not_number():
    names = {0: "gloves", 1: "Person", 2: "no_vest"}
    m = pd.build_id_map(names, TARGET, SRC_MAP, DROPPED, "t")
    assert m == {0: None, 1: TARGET.index("person"), 2: TARGET.index("no_vest")}


def test_unknown_source_class_stops_the_script():
    with pytest.raises(SystemExit):
        pd.build_id_map({0: "hammer"}, TARGET, SRC_MAP, DROPPED, "t")


def test_label_parsing_clips_and_skips_bad_lines(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("0 0.5 0.5 1.2 1.2\nnotanumber 1 2 3 4\n0 0.5 0.5\n0 2.0 2.0 0.1 0.1\n")
    issues = Counter()
    boxes = pd.parse_label_file(f, {0: 0}, issues)
    assert len(boxes) == 1  # only the first (clipped) box survives
    cx, cy, w, h = boxes[0][1:]
    assert 0 <= cx - w / 2 and cx + w / 2 <= 1 and 0 <= cy - h / 2 and cy + h / 2 <= 1
    assert issues["malformed_line"] == 2 and issues["empty_box_removed"] == 1


def test_scenes_never_appear_in_both_train_and_test(tmp_path):
    issues = Counter()
    pub = pd.read_public(make_public(tmp_path / "pub"), TARGET, SRC_MAP, DROPPED, issues)
    loc = pd.read_local(make_local(tmp_path / "loc"), TARGET, SRC_MAP, DROPPED, issues)
    samples, _ = pd.assign_splits(pub, loc, seed=1, test_scene_frac=0.3, val_test_frac=0.5)
    train_scenes = {s.scene for s in samples if s.origin == "local" and s.split == "train"}
    test_scenes = {s.scene for s in samples if s.origin == "local" and s.split == "test"}
    assert test_scenes and train_scenes and not (train_scenes & test_scenes)
    # when local test scenes exist, no public image is moved into test
    assert not [s for s in samples if s.origin == "public" and s.split == "test"]


def test_without_local_data_test_is_carved_from_public_val(tmp_path):
    issues = Counter()
    pub = pd.read_public(make_public(tmp_path / "pub"), TARGET, SRC_MAP, DROPPED, issues)
    samples, notes = pd.assign_splits(pub, [], seed=1, test_scene_frac=0.3, val_test_frac=0.5)
    assert Counter(s.split for s in samples) == {"train": 6, "val": 2, "test": 2}
    assert any("carved from the public val" in n for n in notes)


def test_local_frame_without_scene_name_is_rejected(tmp_path):
    make_img(tmp_path / "loc" / "frame1.jpg", (1, 2, 3))
    with pytest.raises(SystemExit):
        pd.read_local(tmp_path / "loc", TARGET, SRC_MAP, DROPPED, Counter())


def test_exact_duplicate_in_train_is_removed_when_it_is_in_test(tmp_path):
    a, b = tmp_path / "a.jpg", tmp_path / "b.jpg"
    make_img(a, (5, 5, 5))
    b.write_bytes(a.read_bytes())
    tr = pd.Sample(a, [], "public", "train")
    te = pd.Sample(b, [], "public", "test")
    kept = pd.drop_duplicates([tr, te], Counter())
    assert [s.split for s in kept] == ["test"]


def test_end_to_end_writes_valid_yolo_dataset(tmp_path):
    pub = make_public(tmp_path / "pub")
    loc = make_local(tmp_path / "loc")
    out, rep = tmp_path / "out", tmp_path / "rep"
    pd.main(["--public-dir", str(pub), "--local-dir", str(loc), "--out", str(out), "--report-dir", str(rep),
             "--oversample-rare", "--rare-ratio", "0.9"])
    cfg = yaml.safe_load((out / "dataset.yaml").read_text())
    assert list(cfg["names"].values()) == TARGET
    for split in ("train", "val", "test"):
        imgs = {p.stem for p in (out / "images" / split).iterdir()}
        labs = {p.stem for p in (out / "labels" / split).iterdir()}
        assert imgs and imgs == labs
    # every label line is "<id 0-4> cx cy w h" inside [0, 1]
    for lab in (out / "labels").rglob("*.txt"):
        for line in lab.read_text().splitlines():
            c, *v = line.split()
            assert 0 <= int(c) < 5 and all(0 <= float(x) <= 1 for x in v)
    for f in ("class_balance.csv", "class_balance.md", "class_balance.png", "dataset_summary.json"):
        assert (rep / f).exists()
    # no test image name also appears in train (scene split + dedup)
    train = {p.stem.split("_dup")[0] for p in (out / "images" / "train").iterdir()}
    assert not train & {p.stem for p in (out / "images" / "test").iterdir()}
