"""
train.py  -  Train YOLOv8 models for:
  1. Helmet detection   (classes: 0=helmet, 1=no_helmet)
  2. Number plate detection (class: 0=number_plate)
"""

from ultralytics import YOLO
import yaml, os, argparse, glob, shutil


# ─── Clean labels ─────────────────────────────────────────────────────────────

def clean_labels(data_root: str, keep_classes: list = [0, 1]):
    print(f"\n[CLEAN] Cleaning labels — keeping classes {keep_classes} only ...")
    total_removed = 0
    for split in ("train", "valid", "val"):
        label_dir = os.path.join(data_root, split, "labels")
        if not os.path.exists(label_dir):
            continue
        for fpath in glob.glob(os.path.join(label_dir, "*.txt")):
            with open(fpath, "r") as f:
                lines = f.readlines()
            kept = []
            for line in lines:
                parts = line.strip().split()
                if parts and int(parts[0]) in keep_classes:
                    kept.append(line)
                else:
                    total_removed += 1
            with open(fpath, "w") as f:
                f.writelines(kept)
    for cache in glob.glob(os.path.join(data_root, "**", "*.cache"), recursive=True):
        os.remove(cache)
        print(f"[CLEAN] Deleted cache: {cache}")
    print(f"[CLEAN] Done. Removed {total_removed} unwanted label lines.")


# ─── YAML generators ──────────────────────────────────────────────────────────

def create_helmet_yaml(data_root: str) -> str:
    cfg = {
        "path":  os.path.abspath(data_root),
        "train": "train/images",
        "val":   "valid/images",
        "nc":    2,
        "names": ["helmet", "no_helmet"]
    }
    path = os.path.join(data_root, "data.yaml")
    with open(path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)
    print(f"[INFO] Helmet YAML → {path}")
    return path


def create_plate_yaml(data_root: str) -> str:
    cfg = {
        "path":  os.path.abspath(data_root),
        "train": "train/images",
        "val":   "valid/images",
        "nc":    1,
        "names": ["number_plate"]
    }
    path = os.path.join(data_root, "data.yaml")
    with open(path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)
    print(f"[INFO] Plate YAML → {path}")
    return path


# ─── Save best.pt manually after training ────────────────────────────────────

def save_best(run_name: str, dest_name: str):
    """
    Search all possible save locations and copy best.pt to models/ folder.
    """
    os.makedirs("models", exist_ok=True)

    # Possible locations YOLO saves weights
    candidates = [
        f"runs/train/{run_name}/weights/best.pt",
        f"runs/detect/runs/train/{run_name}/weights/best.pt",
        f"C:/Users/{os.environ.get('USERNAME','')}/runs/detect/runs/train/{run_name}/weights/best.pt",
    ]

    # Also do a recursive search in current directory
    for found in glob.glob(f"**/{run_name}/weights/best.pt", recursive=True):
        candidates.append(found)
    for found in glob.glob(f"C:/Users/**/runs/**/{run_name}/weights/best.pt", recursive=True):
        candidates.append(found)

    for path in candidates:
        if os.path.exists(path):
            dest = f"models/{dest_name}"
            shutil.copy(path, dest)
            print(f"\n[SAVED] best.pt copied → {dest}")
            return dest

    print(f"\n[WARNING] best.pt not found automatically.")
    print(f"[WARNING] Search manually in: runs/ or C:/Users/{os.environ.get('USERNAME','')}/runs/")
    print(f"[WARNING] Look for a file called best.pt inside a 'weights' folder")
    return None


# ─── Training functions ───────────────────────────────────────────────────────

def train_helmet_model(data_root, epochs=50, img_size=640, batch=16, pretrained="yolov8n.pt"):
    clean_labels(data_root, keep_classes=[0, 1])
    yaml_path = create_helmet_yaml(data_root)
    model = YOLO(pretrained)
    print("\n[TRAIN] Starting helmet model training ...")
    result = model.train(
        data     = yaml_path,
        epochs   = epochs,
        imgsz    = img_size,
        batch    = batch,
        name     = "helmet_detection",
        project  = "runs/train",
        device   = "cpu",
        workers  = 2,
        patience = 50,        # disable early stopping — run all epochs
        cache    = False,
        save     = True,      # always save weights
        save_period = 1,      # save every epoch
        exist_ok = True,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=10, translate=0.1, scale=0.5,
        flipud=0.0, fliplr=0.5, mosaic=1.0
    )
    # Try to get save_dir from result
    try:
        save_dir = str(result.save_dir)
        best_path = os.path.join(save_dir, "weights", "best.pt")
        if os.path.exists(best_path):
            os.makedirs("models", exist_ok=True)
            shutil.copy(best_path, "models/helmet_model.pt")
            print(f"\n[SAVED] Helmet model → models/helmet_model.pt")
            return "models/helmet_model.pt"
    except Exception:
        pass
    return save_best("helmet_detection", "helmet_model.pt")


def train_plate_model(data_root, epochs=50, img_size=640, batch=16, pretrained="yolov8n.pt"):
    yaml_path = create_plate_yaml(data_root)
    model = YOLO(pretrained)
    print("\n[TRAIN] Starting number plate model training ...")
    result = model.train(
        data     = yaml_path,
        epochs   = epochs,
        imgsz    = img_size,
        batch    = batch,
        name     = "plate_detection",
        project  = "runs/train",
        device   = "cpu",
        workers  = 2,
        patience = 50,
        cache    = False,
        save     = True,
        save_period = 1,
        exist_ok = True,
    )
    try:
        save_dir = str(result.save_dir)
        best_path = os.path.join(save_dir, "weights", "best.pt")
        if os.path.exists(best_path):
            os.makedirs("models", exist_ok=True)
            shutil.copy(best_path, "models/plate_model.pt")
            print(f"\n[SAVED] Plate model → models/plate_model.pt")
            return "models/plate_model.pt"
    except Exception:
        pass
    return save_best("plate_detection", "plate_model.pt")



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task",        choices=["helmet","plate","both"], default="both")
    parser.add_argument("--helmet-data", default="dataset/helmet/")
    parser.add_argument("--plate-data",  default="dataset/license_plate/")
    parser.add_argument("--epochs",      type=int, default=50)
    parser.add_argument("--img-size",    type=int, default=640)
    parser.add_argument("--batch",       type=int, default=16)
    parser.add_argument("--pretrained",  default="yolov8n.pt")
    args = parser.parse_args()

    if args.task in ("helmet", "both"):
        train_helmet_model(args.helmet_data, args.epochs, args.img_size,
                           args.batch, args.pretrained)

    if args.task in ("plate", "both"):
        train_plate_model(args.plate_data, args.epochs, args.img_size,
                          args.batch, args.pretrained)