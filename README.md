# 🪖 Helmet Detection & Number Plate Extraction System

An end-to-end **Computer Vision and Deep Learning system** for detecting helmet violations and extracting vehicle registration numbers from images, videos, and webcam streams.

The system uses **YOLOv8** models to detect riders, helmets, no-helmet violations, and vehicle number plates. When a number plate is detected, the system preprocesses the plate image and uses **EasyOCR** to extract the registration number.

When a rider is detected without a helmet, the system automatically associates the violation with the nearest detected number plate, records the violation, and can save the annotated evidence image.

---

# 🚀 Features

* 🪖 **Helmet Detection**

  * Detects riders wearing helmets.
  * Detects riders without helmets.

* 🚨 **No-Helmet Violation Detection**

  * Identifies `no_helmet` detections.
  * Displays a violation warning on the processed frame.

* 🚗 **Number Plate Detection**

  * Uses a separate YOLOv8 model to locate vehicle number plates.

* 🔤 **Automatic Number Plate Recognition**

  * Uses EasyOCR to extract text from detected number plates.
  * Applies image preprocessing before OCR to improve text recognition.

* 📹 **Real-Time Video Processing**

  * Supports webcam input.
  * Supports video files.

* 🖼️ **Image Processing**

  * Processes individual images and saves annotated results.

* 📊 **Violation Logging**

  * Records violations in a CSV file.
  * Stores timestamp, frame number, detected plate, OCR confidence, and saved evidence image.

* 💾 **Violation Evidence**

  * Automatically saves images when a no-helmet violation is detected.

* 🌐 **Web Application**

  * Includes a Flask-based web interface.
  * Provides configurable detection thresholds.
  * Displays detection results, violation information, and processed media.

* ⚙️ **CPU-Compatible**

  * YOLO models are explicitly configured to run on CPU.
  * EasyOCR is loaded lazily when first required.

---

# 🧠 System Architecture

The project uses **two YOLOv8 detection models**:

### Model 1 — Helmet/Rider Detection

Detects:

```text
Helmet
No Helmet
Rider
```

### Model 2 — Number Plate Detection

Detects:

```text
Number Plate
```

The overall pipeline is:

```text
              Image / Video / Webcam
                       │
                       ▼
              ┌──────────────────┐
              │  YOLOv8 Helmet   │
              │     Model        │
              └────────┬─────────┘
                       │
              Helmet / No Helmet
                   / Rider
                       │
                       ▼
              ┌──────────────────┐
              │  YOLOv8 Number   │
              │  Plate Model     │
              └────────┬─────────┘
                       │
                       ▼
                Number Plate Crop
                       │
                       ▼
              ┌──────────────────┐
              │ Image Processing │
              │ Gray → Resize    │
              │ Blur → Threshold │
              └────────┬─────────┘
                       │
                       ▼
                  EasyOCR
                       │
                       ▼
             Registration Number
                       │
                       ▼
           No-Helmet + Nearest Plate
                       │
                       ▼
              Violation Detection
                       │
             ┌─────────┴─────────┐
             ▼                   ▼
       Save Evidence        CSV Logging
```

---

# 🔄 How It Works

## 1. Input

The system supports:

* Webcam
* Video files
* Image files

Supported video formats include:

```text
.mp4
.avi
.mov
.mkv
```

---

## 2. Helmet and Rider Detection

The first YOLOv8 model analyzes every frame.

The configured classes are:

```python
HELMET_CLASSES = {
    0: "helmet",
    1: "no_helmet",
    2: "rider"
}
```

The model identifies whether a rider is wearing a helmet.

Example:

```text
Rider
   │
   ├── Helmet       → Normal
   │
   └── No Helmet    → Violation
```

---

# 3. Number Plate Detection

A second YOLOv8 model is used specifically for number plate detection.

The configured class is:

```python
PLATE_CLASSES = {
    0: "number_plate"
}
```

For every detected plate, the system extracts the corresponding image region.

---

# 4. Number Plate Preprocessing

Before OCR, the detected plate is processed using OpenCV.

The preprocessing pipeline is:

```text
Original Plate
      │
      ▼
Convert to Grayscale
      │
      ▼
Resize ×2
      │
      ▼
Gaussian Blur
      │
      ▼
Otsu Thresholding
      │
      ▼
Processed Plate
```

The implementation uses:

```python
cv2.cvtColor()
cv2.resize()
cv2.GaussianBlur()
cv2.threshold()
```

This helps produce a cleaner image for OCR.

---

# 5. OCR-Based Plate Recognition

The project uses **EasyOCR** to extract text from the processed number plate.

The OCR configuration uses:

```text
Language: English
GPU: Disabled
```

The system selects the OCR result with the highest confidence.

The detected text is converted to uppercase and spaces are removed.

Example:

```text
Input:
PB 65 AB 1234

Output:
PB65AB1234
```

---

# 6. Linking Helmet Violations to Number Plates

One of the important parts of the project is associating a no-helmet rider with a vehicle.

When a `no_helmet` detection is found, the system calculates the center point of the no-helmet bounding box.

It then calculates the distance between that point and the center of every detected number plate.

```text
No-Helmet Rider
       │
       │ Distance Calculation
       ▼
 ┌───────────────┐
 │ Plate 1       │ ← 320 px
 │ Plate 2       │ ← 110 px
 │ Plate 3       │ ← 250 px
 └───────────────┘
       │
       ▼
Nearest Plate
       │
       ▼
Violation Association
```

The nearest detected plate is associated with the violation.

---

# 🚨 Violation Detection

When a rider without a helmet is detected, the application generates:

```text
VIOLATION!
Plate: PB65AB1234
```

If no plate can be associated with the rider:

```text
VIOLATION!
Plate: UNKNOWN
```

The violation information includes:

* Plate number
* OCR confidence
* Frame number
* Timestamp
* Evidence image path

---

# 📸 Evidence Saving

When violation saving is enabled, the system automatically saves an annotated image.

Example:

```text
outputs/
│
├── violation_20260810_123456_123456_frame150.jpg
├── violation_20260810_123458_654321_frame180.jpg
└── ...
```

These images can be used as evidence for detected violations.

---

# 📊 Violation Logging

Violations are stored in:

```text
outputs/violations_log.csv
```

The CSV contains:

| Field       | Description                   |
| ----------- | ----------------------------- |
| timestamp   | Date and time of violation    |
| frame       | Frame number                  |
| violation   | Violation type                |
| plate_text  | Extracted registration number |
| confidence  | OCR confidence                |
| saved_image | Path to evidence image        |

Example:

```text
timestamp,frame,violation,plate_text,confidence,saved_image
2026-08-10 12:30:25,150,no_helmet,PB65AB1234,0.91,outputs/violation_....jpg
```

---

# 📹 Video Processing

The system processes video frame-by-frame.

```text
Video
  │
  ▼
Read Frame
  │
  ▼
YOLOv8 Detection
  │
  ├── Helmet/Rider Detection
  │
  └── Number Plate Detection
  │
  ▼
OCR
  │
  ▼
Violation Analysis
  │
  ▼
Annotated Frame
  │
  ▼
Output Video
```

The application also calculates the processing FPS and displays:

```text
FPS: 24.5
Total Violations: 7
```

The processed video is saved as:

```text
outputs/output_video.mp4
```

---

# 🖼️ Image Processing

For an individual image:

```text
Input Image
     │
     ▼
Helmet Detection
     │
     ▼
Number Plate Detection
     │
     ▼
OCR
     │
     ▼
Violation Analysis
     │
     ▼
Annotated Result
```

The output is saved inside:

```text
outputs/
```

with a filename beginning with:

```text
result_
```

---

# 🌐 Web Application

The project includes a Flask-based web application.

The web interface provides:

* Image upload
* Video upload
* Detection configuration
* Confidence threshold control
* IoU threshold control
* Violation saving toggle
* Detection results
* Number plate results
* Violation statistics
* Processed video streaming
* Violation logs

The application interface is designed as a dark, dashboard-style **VisionGuard** interface.

---

# ⚙️ Detection Configuration

The default configuration includes:

```python
CONFIG = {
    "helmet_model_path": "models/helmet_model.pt",
    "plate_model_path": "models/plate_model.pt",
    "conf_threshold": 0.25,
    "iou_threshold": 0.45,
    "save_violations": True,
    "output_dir": "outputs/",
    "log_csv": "outputs/violations_log.csv",
    "languages": ["en"]
}
```

### Confidence Threshold

Controls the minimum confidence required for YOLO detections.

Default:

```text
0.25
```

### IoU Threshold

Used by YOLO during Non-Maximum Suppression.

Default:

```text
0.45
```

### Violation Saving

Can be enabled or disabled:

```text
save_violations = True
```

---

# 🧰 Technology Stack

| Category             | Technology   |
| -------------------- | ------------ |
| Programming Language | Python       |
| Object Detection     | YOLOv8       |
| Deep Learning        | PyTorch      |
| Computer Vision      | OpenCV       |
| OCR                  | EasyOCR      |
| Web Framework        | Flask        |
| Numerical Computing  | NumPy        |
| Image Processing     | OpenCV       |
| Dataset Annotation   | Roboflow     |
| Model Framework      | Ultralytics  |
| Deployment Server    | Gunicorn     |
| Version Control      | Git / GitHub |

---

# 📁 Project Structure

```text
Helmet_detection-and-Number_plate_extraction/
│
├── app.py
├── detect.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
│   ├── helmet_model.pt
│   └── plate_model.pt
│
├── dataset/
│   ├── helmet/
│   │   ├── data.yaml
│   │   ├── train/
│   │   └── valid/
│   │
│   └── license_plate/
│       ├── data.yaml
│       ├── train/
│       └── valid/
│
└── outputs/
    ├── output_video.mp4
    ├── result_*.jpg
    ├── violation_*.jpg
    └── violations_log.csv
```

---

# 📦 Installation

## 1. Clone the Repository

```bash
git clone https://github.com/yourusername/Helmet_detection-and-Number_plate_extraction.git
```

```bash
cd Helmet_detection-and-Number_plate_extraction
```

---

## 2. Create Virtual Environment

### Windows

```bash
python -m venv venv
```

Activate:

```bash
venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv venv
```

```bash
source venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `detect.py` imports and uses `easyocr`, but the current `requirements.txt` does not explicitly list `easyocr`. Add it before installing/deploying the project:
>
> ```bash
> pip install easyocr
> ```

---

# ▶️ Run Detection from Command Line

## Webcam

```bash
python detect.py --source 0
```

## Video

```bash
python detect.py --source path/to/video.mp4
```

## Image

```bash
python detect.py --source path/to/image.jpg
```

## Run Without Display

```bash
python detect.py --source path/to/video.mp4 --no-show
```

---

# 🌐 Run Flask Application

Start the Flask application:

```bash
python app.py
```

For production deployment using Gunicorn:

```bash
gunicorn app:app
```

---

# 🧪 Example Workflow

### Input

```text
Road Image / Video / Webcam
```

### Detection

```text
YOLOv8
   │
   ├── Rider
   ├── Helmet
   ├── No Helmet
   └── Number Plate
```

### OCR

```text
Detected Plate
      ↓
OpenCV Preprocessing
      ↓
EasyOCR
      ↓
PB65AB1234
```

### Violation

```text
No Helmet Detected
       +
Nearest Plate
       ↓
PB65AB1234
       ↓
Traffic Violation
```

### Output

```text
Annotated Image
       +
Violation Evidence
       +
CSV Log
```

---

# 🎯 Use Cases

This system can be used as a foundation for:

* 🚦 Automated traffic monitoring
* 🪖 Helmet compliance monitoring
* 📹 CCTV-based road safety systems
* 🚔 Traffic violation detection
* 🏙️ Smart-city surveillance systems
* 🚗 Vehicle identification
* 📊 Traffic safety analytics

---

# 🔥 Key Project Highlights

* Developed a **dual-model YOLOv8 computer vision pipeline**.
* Implemented separate detection models for **helmet/rider detection and number plate detection**.
* Integrated **EasyOCR** for automatic vehicle registration number extraction.
* Built an OpenCV preprocessing pipeline for number plate recognition.
* Implemented **spatial association** between no-helmet riders and their nearest number plates.
* Added automated **violation evidence image generation**.
* Implemented persistent **CSV-based violation logging**.
* Supported **webcam, image, and video processing**.
* Built a Flask-based web interface for interactive detection.
* Added configurable **confidence and IoU thresholds**.
* Optimized inference for **CPU-based deployment**.
* Implemented lazy loading of EasyOCR to reduce initial memory usage.

---

# 🚧 Future Improvements

* 🎥 Integrate live CCTV camera streams.
* 📷 Support multiple cameras simultaneously.
* 👤 Implement multi-object tracking with unique vehicle/rider IDs.
* 🔗 Improve rider-to-vehicle association using tracking rather than nearest-distance matching.
* 📍 Add location/GPS information to violation records.
* 📊 Build a traffic violation analytics dashboard.
* 📨 Add automated violation notifications.
* ☁️ Deploy the system as a scalable cloud service.
* 🗄️ Replace CSV logging with a production database.
* 🧠 Improve OCR accuracy using advanced plate-specific preprocessing.
* 🌙 Improve performance for low-light/night-time footage.
* 🚘 Add vehicle type and vehicle tracking.
* 📅 Generate daily/weekly/monthly violation reports.

---

# ⚠️ Current Limitations

* Detection performance depends on the quality of the trained YOLO models.
* OCR accuracy depends on plate visibility, resolution, lighting, and viewing angle.
* The current rider-to-plate association uses **nearest-center distance**, so crowded scenes may produce incorrect associations.
* The current implementation forces YOLO and EasyOCR to run on CPU.
* EasyOCR is configured for English characters.
* The project expects the trained model files to be available at:

```text
models/helmet_model.pt
models/plate_model.pt
```

---

# 👨‍💻 Author

**Aakash Mishra**

B.Tech Computer Science & Engineering — 2026
Krishna Institute of Technology, Kanpur

GitHub: `https://github.com/aakash7317`

---

# ⭐ Project

If you find this project useful, consider giving the repository a ⭐ on GitHub.
