"""
dataset_prep.py  –  Utility to:
  1. Organise raw images + annotations into YOLO folder structure
  2. Split dataset into train/val/test
  3. Verify & visualise labels
  4. Download public pre-labelled datasets (optional)
"""

import os, shutil, random, cv2, argparse
import numpy as np
from pathlib import Path


# ─── Folder structure creator ─────────────────────────────────────────────────

def create_yolo_structure(root: str):
    """
    Creates the standard YOLO directory layout:
      root/
        images/train | val | test
        labels/train | val | test
    """
    for split in ("train", "val", "test"):
        os.makedirs(os.path.join(root, "images", split), exist_ok=True)
        os.makedirs(os.path.join(root, "labels", split), exist_ok=True)
    print(f"[OK] YOLO structure created at: {root}")


# ─── Train / Val / Test splitter ─────────────────────────────────────────────

def split_dataset(
    images_dir: str,
    labels_dir: str,
    output_root: str,
    train_ratio: float = 0.70,
    val_ratio:   float = 0.20,
    test_ratio:  float = 0.10,
    seed: int = 42
):
    """
    Split a flat directory of images+labels into train/val/test YOLO format.
    Expects labels to be .txt files with the same stem as image files.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Ratios must sum to 1.0"

    create_yolo_structure(output_root)
    random.seed(seed)

    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    images   = sorted([p for p in Path(images_dir).iterdir()
                       if p.suffix.lower() in img_exts])
    random.shuffle(images)

    n      = len(images)
    n_val  = int(n * val_ratio)
    n_test = int(n * test_ratio)
    n_train= n - n_val - n_test

    splits = (
        ("train", images[:n_train]),
        ("val",   images[n_train:n_train + n_val]),
        ("test",  images[n_train + n_val:]),
    )

    counts = {}
    for split, imgs in splits:
        ok = 0
        for img in imgs:
            lbl = Path(labels_dir) / (img.stem + ".txt")
            if not lbl.exists():
                print(f"[WARN] Label missing for {img.name}, skipping.")
                continue
            shutil.copy(img, os.path.join(output_root, "images", split, img.name))
            shutil.copy(lbl, os.path.join(output_root, "labels", split, lbl.name))
            ok += 1
        counts[split] = ok

    total = sum(counts.values())
    print(f"\n[SPLIT] {total} samples split:")
    for k, v in counts.items():
        print(f"  {k:6s}: {v}")
    return counts


# ─── Label visualiser ─────────────────────────────────────────────────────────

CLASS_COLORS = [(0,255,0), (0,0,255), (255,165,0), (255,255,0), (0,255,255)]

def visualize_labels(
    images_dir: str,
    labels_dir: str,
    class_names: list,
    n_samples: int = 5,
    output_dir: str = "debug_vis/"
):
    """Draw YOLO bounding boxes on sample images for verification."""
    os.makedirs(output_dir, exist_ok=True)
    img_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    images   = [p for p in Path(images_dir).iterdir()
                if p.suffix.lower() in img_exts]
    random.shuffle(images)

    for img_path in images[:n_samples]:
        lbl_path = Path(labels_dir) / (img_path.stem + ".txt")
        if not lbl_path.exists():
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        H, W = img.shape[:2]

        with open(lbl_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls_id = int(parts[0])
                cx, cy, bw, bh = map(float, parts[1:5])
                x1 = int((cx - bw/2) * W)
                y1 = int((cy - bh/2) * H)
                x2 = int((cx + bw/2) * W)
                y2 = int((cy + bh/2) * H)
                color = CLASS_COLORS[cls_id % len(CLASS_COLORS)]
                label = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)
                cv2.rectangle(img, (x1,y1), (x2,y2), color, 2)
                cv2.putText(img, label, (x1, y1-6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        out = os.path.join(output_dir, img_path.name)
        cv2.imwrite(out, img)
        print(f"[VIS] Saved → {out}")


# ─── Dataset statistics ───────────────────────────────────────────────────────

def dataset_stats(labels_dir: str, class_names: list):
    """Count class distribution in a labels folder."""
    from collections import Counter
    counter = Counter()
    lbl_files = list(Path(labels_dir).rglob("*.txt"))
    for lbl in lbl_files:
        with open(lbl) as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    counter[int(parts[0])] += 1
    print(f"\n[STATS] {labels_dir}  ({len(lbl_files)} label files)")
    total = sum(counter.values())
    for cls_id, cnt in sorted(counter.items()):
        name = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)
        bar  = "█" * (cnt * 40 // (total or 1))
        print(f"  {name:15s} {cnt:6d}  {bar}")


# ─── CLI ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dataset preparation utility")
    sub = parser.add_subparsers(dest="cmd")

    # split sub-command
    sp = sub.add_parser("split", help="Split flat dataset into train/val/test")
    sp.add_argument("--images",  required=True)
    sp.add_argument("--labels",  required=True)
    sp.add_argument("--output",  required=True)
    sp.add_argument("--train",   type=float, default=0.70)
    sp.add_argument("--val",     type=float, default=0.20)
    sp.add_argument("--test",    type=float, default=0.10)

    # visualise sub-command
    vp = sub.add_parser("vis", help="Visualise labels on sample images")
    vp.add_argument("--images",  required=True)
    vp.add_argument("--labels",  required=True)
    vp.add_argument("--classes", nargs="+", default=["helmet","no_helmet","rider"])
    vp.add_argument("--n",       type=int, default=5)
    vp.add_argument("--output",  default="debug_vis/")

    # stats sub-command
    stp = sub.add_parser("stats", help="Print class distribution statistics")
    stp.add_argument("--labels",  required=True)
    stp.add_argument("--classes", nargs="+", default=["helmet","no_helmet","rider"])

    args = parser.parse_args()

    if args.cmd == "split":
        split_dataset(args.images, args.labels, args.output,
                      args.train, args.val, args.test)
    elif args.cmd == "vis":
        visualize_labels(args.images, args.labels, args.classes,
                         args.n, args.output)
    elif args.cmd == "stats":
        dataset_stats(args.labels, args.classes)
    else:
        parser.print_help()
