#!/usr/bin/env python3
"""Prepare the 5-class PPE dataset: person, helmet, no_helmet, vest, no_vest.

What this script does (in plain words)
--------------------------------------
1. Gets the public dataset (Ultralytics Construction-PPE, CC BY 4.0).
2. Keeps only our 5 classes. Classes are matched by NAME, not by number,
   because the numbering differs between versions of the public dataset.
3. Optionally adds your own labelled local frames (see data/LOCAL_LABELLING.md).
4. Splits into train / val / test so that frames from the same scene never end
   up on both sides (this stops the test score from being inflated).
5. Removes exact duplicate images across splits.
6. Optionally repeats images that contain rare classes (a simple, explainable
   fix for class imbalance).
7. Writes a YOLO-format dataset, a dataset.yaml, and a class-balance report
   (CSV + Markdown + PNG chart + JSON with every setting used).

Examples
--------
    # first time: download the public data and build the dataset
    python data/prepare_dataset.py --download --out datasets/ppe

    # with your own labelled frames and the rare-class fix
    python data/prepare_dataset.py --public-dir cache/construction-ppe \
        --local-dir my_frames --oversample-rare --out datasets/ppe --overwrite

Run it again on Colab/Kaggle (it takes a few minutes): the dataset.yaml it
writes contains absolute paths, so it must be generated on the machine that
trains.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import random
import shutil
import sys
import urllib.request
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import yaml

PUBLIC_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SMALL_BOX_H = 0.03  # a box shorter than 3% of the image height counts as "small"
DEFAULT_MAP = Path(__file__).with_name("class_map.yaml")


# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #
@dataclass
class Sample:
    img: Path
    boxes: list  # [(class_id, cx, cy, w, h), ...] already in OUR class ids
    origin: str  # "public" or "local"
    split: str  # "train" | "val" | "test"
    scene: str | None = None
    sha: str = ""


# --------------------------------------------------------------------------- #
# Class map
# --------------------------------------------------------------------------- #
def load_class_map(path: Path):
    cfg = yaml.safe_load(Path(path).read_text())
    target = [c.lower() for c in cfg["target_classes"]]
    src_map = {k.lower(): v.lower() for k, v in cfg["source_to_target"].items()}
    dropped = {c.lower() for c in cfg.get("dropped", [])}
    for v in src_map.values():
        if v not in target:
            sys.exit(f"class_map.yaml: '{v}' is not in target_classes")
    return target, src_map, dropped


def build_id_map(names, target, src_map, dropped, where):
    """Map source class id -> our class id (or None to drop). Stops on unknown names."""
    if isinstance(names, list):
        names = dict(enumerate(names))
    id_map = {}
    for sid, name in names.items():
        n = str(name).lower()
        if n in src_map:
            id_map[int(sid)] = target.index(src_map[n])
        elif n in dropped:
            id_map[int(sid)] = None
        else:
            sys.exit(
                f"[{where}] source class '{name}' (id {sid}) is not in class_map.yaml. "
                "Add it to 'source_to_target' or 'dropped' - it is never ignored silently."
            )
    return id_map


# --------------------------------------------------------------------------- #
# Reading labels
# --------------------------------------------------------------------------- #
def parse_label_file(path: Path, id_map: dict, issues: Counter):
    """Read a YOLO txt file, return boxes in our class ids. Counts every problem."""
    boxes = []
    if not path.exists():
        issues["missing_label_file"] += 1
        return boxes
    for line in path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            issues["malformed_line"] += 1
            continue
        try:
            sid = int(float(parts[0]))
            cx, cy, w, h = (float(x) for x in parts[1:])
        except ValueError:
            issues["malformed_line"] += 1
            continue
        if sid not in id_map:
            issues["unknown_class_id"] += 1
            continue
        new = id_map[sid]
        if new is None:
            issues[f"dropped_class_boxes"] += 1
            continue
        # clip the box to the image, then check it is still a real box
        x1, y1 = max(0.0, cx - w / 2), max(0.0, cy - h / 2)
        x2, y2 = min(1.0, cx + w / 2), min(1.0, cy + h / 2)
        if (x1, y1, x2, y2) != (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2):
            issues["box_clipped_to_image"] += 1
        if x2 - x1 <= 1e-6 or y2 - y1 <= 1e-6:
            issues["empty_box_removed"] += 1
            continue
        boxes.append((new, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
    return boxes


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def list_images(folder: Path):
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXTS)


# --------------------------------------------------------------------------- #
# Public dataset
# --------------------------------------------------------------------------- #
def download_public(cache: Path) -> Path:
    target = cache / "construction-ppe"
    if (target / "data.yaml").exists():
        print(f"public dataset already in {target}")
        return target
    cache.mkdir(parents=True, exist_ok=True)
    zpath = cache / "construction-ppe.zip"
    print(f"downloading {PUBLIC_URL} (about 650 MB) ...")
    urllib.request.urlretrieve(PUBLIC_URL, zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(cache)
    zpath.unlink()
    if not (target / "data.yaml").exists():
        sys.exit(f"download finished but {target}/data.yaml not found - check the archive layout")
    return target


def read_public(src: Path, target, src_map, dropped, issues):
    cfg = yaml.safe_load((src / "data.yaml").read_text())
    id_map = build_id_map(cfg["names"], target, src_map, dropped, "public data.yaml")
    samples = []
    for split in ("train", "val"):
        for img in list_images(src / "images" / split):
            boxes = parse_label_file(src / "labels" / split / (img.stem + ".txt"), id_map, issues)
            samples.append(Sample(img, boxes, "public", split))
    if not samples:
        sys.exit(f"no images found under {src}/images")
    return samples


# --------------------------------------------------------------------------- #
# Local (team-labelled) frames
# --------------------------------------------------------------------------- #
def read_local(local_dir: Path, target, src_map, dropped, issues):
    """Local frames: <scene>__<frame>.jpg + same-name .txt (YOLO). Scene = text before '__'."""
    names = None
    for cand in ("data.yaml", "classes.txt", "obj.names", "labels.txt"):
        p = local_dir / cand
        if p.exists():
            if p.suffix == ".yaml":
                names = yaml.safe_load(p.read_text())["names"]
            else:
                names = [ln.strip() for ln in p.read_text().splitlines() if ln.strip()]
            print(f"local class names read from {cand}: {names}")
            break
    if names is None:
        print("no class-name file in local dir: assuming class ids follow our order " f"{list(enumerate(target))}")
        id_map = {i: i for i in range(len(target))}
    else:
        id_map = build_id_map(names, target, src_map, dropped, "local classes")

    samples = []
    for img in list_images(local_dir):
        if "__" not in img.stem:
            sys.exit(
                f"local frame '{img.name}' must be named <scene>__<frame>.jpg, e.g. gate1__0001.jpg. "
                "The scene name is how frames are kept apart between train and test."
            )
        label = img.with_suffix(".txt")
        if not label.exists():  # also accept an images/ + labels/ folder layout
            label = Path(str(img.with_suffix(".txt")).replace("/images/", "/labels/"))
        boxes = parse_label_file(label, id_map, issues)
        samples.append(Sample(img, boxes, "local", "train", scene=img.stem.split("__")[0]))
    return samples


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
def assign_splits(public, local, seed, test_scene_frac, val_test_frac):
    """Return (samples, notes). Rules:
    - public train -> train; public val -> val.
    - local scenes are split by scene: some scenes train, the rest (never mixed) test.
    - if there are no local test scenes, half of the public val set becomes the test set.
    """
    rng = random.Random(seed)
    notes = []
    scenes = sorted({s.scene for s in local})
    local_test_scenes = set()
    if len(scenes) >= 2:
        n_test = max(1, round(test_scene_frac * len(scenes)))
        n_test = min(n_test, len(scenes) - 1)
        shuffled = scenes[:]
        rng.shuffle(shuffled)
        local_test_scenes = set(shuffled[:n_test])
        notes.append(f"local scenes: {len(scenes)} total, test scenes = {sorted(local_test_scenes)}")
    elif len(scenes) == 1:
        notes.append(
            "WARNING: only 1 local scene, so no held-out local test set can be made "
            "(frames from one scene must not be on both sides). Add footage from more scenes."
        )
    for s in local:
        s.split = "test" if s.scene in local_test_scenes else "train"

    if local_test_scenes:
        notes.append("test set = local test scenes only (independent of the public data)")
    else:
        val = [s for s in public if s.split == "val"]
        rng.shuffle(val)
        k = round(len(val) * val_test_frac)
        for s in val[:k]:
            s.split = "test"
        notes.append(
            f"no local test scenes: test set = {k} images carved from the public val set. "
            "This is weaker evidence than local footage - public images are not grouped by scene."
        )
    return public + local, notes


def drop_duplicates(samples, issues):
    """Remove exact duplicate images. Priority: test > val > train."""
    prio = {"test": 0, "val": 1, "train": 2}
    for s in samples:
        s.sha = sha256_file(s.img)
    kept, seen = [], set()
    for s in sorted(samples, key=lambda x: (prio[x.split], str(x.img))):
        if s.sha in seen:
            issues[f"duplicate_image_removed_from_{s.split}"] += 1
            continue
        seen.add(s.sha)
        kept.append(s)
    return kept


# --------------------------------------------------------------------------- #
# Class balance
# --------------------------------------------------------------------------- #
def class_stats(samples, target):
    """Per class: boxes, images, median box height, share of small boxes."""
    boxes, imgs, heights = Counter(), Counter(), defaultdict(list)
    for s in samples:
        seen = set()
        for c, _, _, _, h in s.boxes:
            boxes[c] += 1
            heights[c].append(h)
            seen.add(c)
        for c in seen:
            imgs[c] += 1
    out = {}
    for i, name in enumerate(target):
        hs = sorted(heights[i])
        med = hs[len(hs) // 2] if hs else 0.0
        small = (sum(1 for h in hs if h < SMALL_BOX_H) / len(hs)) if hs else 0.0
        out[name] = dict(boxes=boxes[i], images=imgs[i], median_h=med, small_share=small)
    return out


def choose_rare(train_stats, ratio):
    biggest = max((v["boxes"] for v in train_stats.values()), default=0)
    return {c for c, v in train_stats.items() if biggest and v["boxes"] < ratio * biggest}


def oversample(train, target, ratio, repeat):
    """Repeat every train image that contains a rare class (repeat=2 -> one extra copy)."""
    rare = choose_rare(class_stats(train, target), ratio)
    rare_ids = {target.index(c) for c in rare}
    extra = []
    for s in train:
        if any(b[0] in rare_ids for b in s.boxes):
            for k in range(1, repeat):
                extra.append(Sample(s.img, s.boxes, s.origin, "train", s.scene, s.sha))
                extra[-1].dup = k  # type: ignore[attr-defined]
    return rare, extra


# --------------------------------------------------------------------------- #
# Writing the dataset
# --------------------------------------------------------------------------- #
def write_dataset(samples, out: Path, link: str):
    for split in ("train", "val", "test"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    for s in samples:
        prefix = "pub" if s.origin == "public" else "loc"
        dup = getattr(s, "dup", 0)
        name = f"{prefix}_{s.img.stem}" + (f"_dup{dup}" if dup else "")
        dst = out / "images" / s.split / (name + s.img.suffix.lower())
        if link == "symlink":
            dst.symlink_to(s.img.resolve())
        else:
            shutil.copy2(s.img, dst)
        lines = [f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for c, cx, cy, w, h in s.boxes]
        (out / "labels" / split_of(s) / (name + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))


def split_of(s):
    return s.split


def write_yaml(out: Path, target):
    cfg = {
        "path": str(out.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: n for i, n in enumerate(target)},
    }
    (out / "dataset.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def write_report(report_dir: Path, target, tables, notes, summary):
    report_dir.mkdir(parents=True, exist_ok=True)

    # CSV
    with open(report_dir / "class_balance.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "class", "boxes", "images", "median_box_height", "small_box_share"])
        for split, stats in tables.items():
            for c in target:
                v = stats[c]
                w.writerow([split, c, v["boxes"], v["images"], f"{v['median_h']:.3f}", f"{v['small_share']:.3f}"])

    # Markdown
    md = ["# Class balance report", ""]
    for split, stats in tables.items():
        total = sum(v["boxes"] for v in stats.values()) or 1
        md += [f"## {split}", "", "| class | boxes | % of boxes | images | median box height | small boxes (<3% height) |", "|---|---|---|---|---|---|"]
        for c in target:
            v = stats[c]
            md.append(
                f"| {c} | {v['boxes']} | {100 * v['boxes'] / total:.1f}% | {v['images']} | "
                f"{v['median_h']:.3f} | {100 * v['small_share']:.0f}% |"
            )
        counts = [v["boxes"] for v in stats.values() if v["boxes"] > 0]
        if counts:
            md += ["", f"Imbalance (most common / least common class): {max(counts) / min(counts):.1f}x", ""]
    md += ["## Notes", ""] + [f"- {n}" for n in notes] + [""]
    (report_dir / "class_balance.md").write_text("\n".join(md))

    (report_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    make_chart(report_dir / "class_balance.png", target, tables)


def make_chart(path: Path, target, tables):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # validated categorical slots 1-3 (blue, orange, aqua); value labels give the contrast relief
    colours = {"train": "#257de0", "val": "#f47230", "test": "#00b894"}
    splits = [s for s in ("train", "val", "test") if s in tables and sum(v["boxes"] for v in tables[s].values()) > 0]
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
    n = len(splits)
    bar_h = 0.8 / n
    for j, split in enumerate(splits):
        ys = [i + (j - (n - 1) / 2) * bar_h for i in range(len(target))]
        vals = [tables[split][c]["boxes"] for c in target]
        ax.barh(ys, vals, height=bar_h * 0.85, color=colours[split], label=split, edgecolor="white", linewidth=1)
        for y, v in zip(ys, vals):
            ax.text(v + max(max(t[c]["boxes"] for c in target) for t in tables.values()) * 0.01, y, str(v),
                    va="center", ha="left", fontsize=8, color="#191919")
    ax.set_yticks(range(len(target)))
    ax.set_yticklabels(target, fontsize=9, color="#191919")
    ax.invert_yaxis()
    ax.set_xlabel("number of boxes", fontsize=9, color="#666666")
    ax.set_title("Boxes per class in each split", fontsize=11, loc="left", color="#191919")
    ax.xaxis.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(axis="x", colors="#666666", labelsize=8)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("datasets/ppe"), help="where to write the dataset")
    ap.add_argument("--public-dir", type=Path, help="folder of the extracted Construction-PPE dataset (has data.yaml)")
    ap.add_argument("--download", action="store_true", help="download the public dataset into --cache")
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--local-dir", type=Path, help="your own labelled frames (see data/LOCAL_LABELLING.md)")
    ap.add_argument("--class-map", type=Path, default=DEFAULT_MAP)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-scene-frac", type=float, default=0.3, help="share of local scenes held out as test")
    ap.add_argument("--val-test-frac", type=float, default=0.5, help="share of public val moved to test if no local test")
    ap.add_argument("--oversample-rare", action="store_true", help="repeat train images that contain rare classes")
    ap.add_argument("--rare-ratio", type=float, default=0.5, help="a class is rare if it has < ratio x the boxes of the biggest class")
    ap.add_argument("--rare-repeat", type=int, default=2, help="total copies of an image containing a rare class")
    ap.add_argument("--link", choices=["copy", "symlink"], default="copy", help="symlink saves disk (Linux/macOS)")
    ap.add_argument("--report-dir", type=Path, default=Path("results"))
    ap.add_argument("--overwrite", action="store_true", help="replace an existing output dataset")
    args = ap.parse_args(argv)

    target, src_map, dropped = load_class_map(args.class_map)
    random.seed(args.seed)

    if args.download:
        public_dir = download_public(args.cache)
    elif args.public_dir:
        public_dir = args.public_dir
    else:
        sys.exit("give --public-dir <folder> or --download")

    issues: Counter = Counter()
    public = read_public(public_dir, target, src_map, dropped, issues)
    local = read_local(args.local_dir, target, src_map, dropped, issues) if args.local_dir else []
    print(f"read {len(public)} public images and {len(local)} local images")

    samples, notes = assign_splits(public, local, args.seed, args.test_scene_frac, args.val_test_frac)
    samples = drop_duplicates(samples, issues)

    by_split = {sp: [s for s in samples if s.split == sp] for sp in ("train", "val", "test")}
    tables = {"train": class_stats(by_split["train"], target)}
    extra, rare = [], set()
    if args.oversample_rare:
        rare, extra = oversample(by_split["train"], target, args.rare_ratio, args.rare_repeat)
        tables["train (after oversampling)"] = class_stats(by_split["train"] + extra, target)
        notes.append(
            f"oversampling ON: rare classes = {sorted(rare) or 'none'} (fewer than {args.rare_ratio} x the biggest class); "
            f"{len(extra)} extra copies of train images added. Val and test are never oversampled."
        )
    else:
        notes.append("oversampling OFF: no class-imbalance fix was applied (only the default training augmentation).")
    tables["val"] = class_stats(by_split["val"], target)
    tables["test"] = class_stats(by_split["test"], target)

    empty = {sp: sum(1 for s in v if not s.boxes) for sp, v in by_split.items()}
    notes.append(f"images with none of our 5 classes (kept as background): {empty}")
    if issues.get("dropped_class_boxes"):
        notes.append(f"boxes of classes outside our 5 removed from the labels: {issues['dropped_class_boxes']}")
    problems = {k: v for k, v in issues.items() if k != "dropped_class_boxes"}
    if problems:
        notes.append("label problems found while reading: " + ", ".join(f"{k}={v}" for k, v in sorted(problems.items())))
    else:
        notes.append("no malformed or missing label files found")

    out = args.out
    if out.exists() and any(out.iterdir()):
        if not args.overwrite:
            sys.exit(f"{out} is not empty. Use --overwrite to replace it.")
        for sub in ("images", "labels"):
            shutil.rmtree(out / sub, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    write_dataset(by_split["train"] + extra + by_split["val"] + by_split["test"], out, args.link)
    write_yaml(out, target)

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "seed": args.seed,
        "args": {k: str(v) for k, v in vars(args).items()},
        "classes": target,
        "images": {sp: len(v) for sp, v in by_split.items()},
        "train_extra_copies": len(extra),
        "issues": dict(issues),
        "notes": notes,
        "tables": tables,
    }
    write_report(args.report_dir, target, tables, notes, summary)

    print("\nsplit sizes:", {sp: len(v) for sp, v in by_split.items()}, f"(+{len(extra)} oversampled copies in train)")
    for n in notes:
        print("-", n)
    print(f"\ndataset: {out}/dataset.yaml\nreport:  {args.report_dir}/class_balance.md")


if __name__ == "__main__":
    main()