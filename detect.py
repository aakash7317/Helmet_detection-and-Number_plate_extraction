"""
Helmet Detection & Number Plate Extraction
Main detection script using YOLOv8 + EasyOCR
"""

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from pathlib import Path
import argparse
import time
import csv
import os
import gc
from datetime import datetime


# ─── Configuration ────────────────────────────────────────────────────────────
CONFIG = {
    "helmet_model_path": "models/helmet_model.pt",
    "plate_model_path":  "models/plate_model.pt",
    "conf_threshold":    0.25,
    "iou_threshold":     0.45,
    "save_violations":   True,
    "output_dir":        "outputs/",
    "log_csv":           "outputs/violations_log.csv",
    "languages":         ["en"],
}

HELMET_CLASSES  = {0: "helmet", 1: "no_helmet", 2: "rider"}
PLATE_CLASSES   = {0: "number_plate"}

COLORS = {
    "helmet":       (0, 255, 0),
    "no_helmet":    (0, 0, 255),
    "rider":        (255, 165, 0),
    "number_plate": (255, 255, 0)
}


# ─── Lazy OCR singleton ───────────────────────────────────────────────────────
# EasyOCR is only loaded on first actual use, not at startup.
# This saves ~300–400 MB of RAM on Render's free tier.
_ocr_reader = None

def get_ocr_reader(languages=("en",)):
    global _ocr_reader
    if _ocr_reader is None:
        import easyocr
        print("[INFO] Loading EasyOCR (first use)...")
        _ocr_reader = easyocr.Reader(
            list(languages),
            gpu=False,                          # never use GPU on Render
            model_storage_directory="/tmp/ocr_models",  # writable on Render
        )
        print("[INFO] EasyOCR ready.")
    return _ocr_reader


# ─── Detector Class ───────────────────────────────────────────────────────────
class HelmetPlateDetector:
    def __init__(self, config=CONFIG):
        self.config = config
        os.makedirs(config["output_dir"], exist_ok=True)

        print("[INFO] Loading YOLO models...")
        self.helmet_model = YOLO(config["helmet_model_path"])
        self.helmet_model.to("cpu")   # force CPU — no GPU on Render

        self.plate_model  = YOLO(config["plate_model_path"])
        self.plate_model.to("cpu")

        # OCR is NOT loaded here — loaded lazily on first request
        self._init_csv()
        print("[INFO] Detector ready (OCR will load on first request).\n")

    # ── CSV log ──────────────────────────────────────────────────────────────
    def _init_csv(self):
        path = self.config["log_csv"]
        if not os.path.exists(path):
            with open(path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp", "frame", "violation",
                                  "plate_text", "confidence", "saved_image"])

    def _log_violation(self, frame_id, plate_text, conf, img_path):
        with open(self.config["log_csv"], "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                frame_id, "no_helmet", plate_text, f"{conf:.2f}", img_path
            ])

    # ── OCR on crop ──────────────────────────────────────────────────────────
    def read_plate(self, img_crop):
        reader  = get_ocr_reader(self.config["languages"])
        results = reader.readtext(img_crop, detail=1, paragraph=False)
        if not results:
            return "", 0.0
        best = max(results, key=lambda x: x[2])
        text = best[1].upper().replace(" ", "")
        conf = best[2]
        return text, conf

    # ── Pre-process plate crop ───────────────────────────────────────────────
    @staticmethod
    def preprocess_plate(crop):
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresh

    # ── Draw bounding box ────────────────────────────────────────────────────
    @staticmethod
    def draw_box(frame, box, label, color, conf):
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"{label} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, text, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    # ── Process single frame ─────────────────────────────────────────────────
    def process_frame(self, frame, frame_id=0):
        annotated  = frame.copy()
        violations = []

        # ── Step 1: Detect helmets / riders ──────────────────────────────────
        helm_results = self.helmet_model.predict(
            frame,
            conf=self.config["conf_threshold"],
            iou=self.config["iou_threshold"],
            verbose=False
        )[0]

        no_helmet_boxes = []
        for box in helm_results.boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            label  = HELMET_CLASSES.get(cls_id, "unknown")
            color  = COLORS.get(label, (200, 200, 200))
            self.draw_box(annotated, box.xyxy[0], label, color, conf)
            if label == "no_helmet":
                no_helmet_boxes.append(box.xyxy[0])

        # ── Step 2: Detect number plates ─────────────────────────────────────
        plate_results = self.plate_model.predict(
            frame,
            conf=self.config["conf_threshold"],
            iou=self.config["iou_threshold"],
            verbose=False
        )[0]

        plates = []
        for box in plate_results.boxes:
            conf  = float(box.conf[0])
            xyxy  = box.xyxy[0]
            x1, y1, x2, y2 = map(int, xyxy)
            crop  = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            processed  = self.preprocess_plate(crop)
            plate_text, ocr_conf = self.read_plate(processed)

            self.draw_box(annotated, xyxy,
                          f"PLATE: {plate_text}", COLORS["number_plate"], conf)
            plates.append({
                "text": plate_text, "ocr_conf": ocr_conf,
                "box": xyxy, "crop": crop
            })

        # ── Step 3: Link violation → nearest plate ────────────────────────────
        if no_helmet_boxes:
            for nh_box in no_helmet_boxes:
                nx = (nh_box[0] + nh_box[2]) / 2
                ny = (nh_box[1] + nh_box[3]) / 2

                best_plate = None
                best_dist  = float("inf")
                for p in plates:
                    px = (p["box"][0] + p["box"][2]) / 2
                    py = (p["box"][1] + p["box"][3]) / 2
                    dist = np.hypot(nx - px, ny - py)
                    if dist < best_dist:
                        best_dist  = dist
                        best_plate = p

                plate_text = best_plate["text"]     if best_plate else "UNKNOWN"
                ocr_conf   = best_plate["ocr_conf"] if best_plate else 0.0

                violations.append({"plate": plate_text, "ocr_conf": ocr_conf})

                cv2.putText(annotated,
                            f"VIOLATION! Plate: {plate_text}",
                            (10, 40 + len(violations) * 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

                if self.config["save_violations"]:
                    ts       = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    img_path = os.path.join(
                        self.config["output_dir"],
                        f"violation_{ts}_frame{frame_id}.jpg"
                    )
                    cv2.imwrite(img_path, annotated)
                    self._log_violation(frame_id, plate_text, ocr_conf, img_path)

        # ── Step 4: Free memory after every frame ─────────────────────────────
        gc.collect()

        return annotated, violations

    # ── Run on video / webcam ─────────────────────────────────────────────────
    def run_video(self, source=0, show=True):
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"[ERROR] Cannot open source: {source}")
            return

        w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25

        out_path = os.path.join(self.config["output_dir"], "output_video.mp4")
        writer   = cv2.VideoWriter(
            out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
        )

        frame_id  = 0
        total_vio = 0
        print(f"[INFO] Processing {'webcam' if source == 0 else source} ...")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            t0 = time.time()
            annotated, violations = self.process_frame(frame, frame_id)
            fps_actual = 1.0 / (time.time() - t0 + 1e-6)

            total_vio += len(violations)
            cv2.putText(annotated, f"FPS: {fps_actual:.1f}",
                        (10, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(annotated, f"Total Violations: {total_vio}",
                        (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            writer.write(annotated)
            if show:
                cv2.imshow("Helmet & Plate Detection", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_id += 1

        cap.release()
        writer.release()
        cv2.destroyAllWindows()
        print(f"\n[DONE] Processed {frame_id} frames | Violations: {total_vio}")
        print(f"[DONE] Output saved → {out_path}")

    # ── Run on single image ───────────────────────────────────────────────────
    def run_image(self, img_path, show=True):
        frame = cv2.imread(img_path)
        if frame is None:
            print(f"[ERROR] Cannot read image: {img_path}")
            return

        annotated, violations = self.process_frame(frame)
        out_path = os.path.join(self.config["output_dir"],
                                "result_" + Path(img_path).name)
        cv2.imwrite(out_path, annotated)
        print(f"[INFO] Saved result → {out_path}")
        print(f"[INFO] Violations found: {len(violations)}")
        for v in violations:
            print(f"       Plate: {v['plate']}  OCR-conf: {v['ocr_conf']:.2f}")

        if show:
            cv2.imshow("Result", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()


# ─── CLI ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Helmet Detection + Number Plate Extraction"
    )
    parser.add_argument("--source", default="0",
                        help="Input source: 0=webcam, path to video/image")
    parser.add_argument("--no-show", action="store_true",
                        help="Disable display window")
    args = parser.parse_args()

    detector = HelmetPlateDetector()
    src  = args.source
    show = not args.no_show

    if src.isdigit():
        detector.run_video(int(src), show=show)
    elif src.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
        detector.run_video(src, show=show)
    else:
        detector.run_image(src, show=show)