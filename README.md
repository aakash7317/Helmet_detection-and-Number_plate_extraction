# Helmet Detection and Number Plate Extraction System
Real-time Computer Vision system that detects motorcycle riders, identifies helmet violations, and extracts vehicle number plates using OCR technology.
## Project Overview
Road safety enforcement often requires monitoring whether riders are wearing helmets and identifying vehicles violating traffic rules. This system automates the process by detecting motorcycles and riders, checking helmet usage, locating number plates, and extracting registration numbers using Optical Character Recognition (OCR).
Built end-to-end using Computer Vision and Deep Learning techniques.

## Key Results

| Metric          | Value                                |
| --------------- | ------------------------------------ |
| Detection Model | YOLOv8                               |
| Object Classes  | Helmet, No Helmet, Motorcycle, Rider |
| OCR Engine      | EasyOCR                              |
| Processing      | Real-Time Detection                  |
| Deployment      | Python Application                   |

## How It Works
Video/Image Input → YOLOv8 Detection → Helmet Classification → Number Plate Detection → OCR Extraction → Output Result

### Features
* Helmet Detection
* No-Helmet Violation Detection
* Number Plate Localization
* OCR-Based Text Extraction
* Real-Time Video Processing
* Image Processing Support
### Output
* Helmet Status (Helmet / No Helmet)
* Detected Vehicle
* Extracted Vehicle Registration Number

## Model Performance

* Real-time object detection using YOLOv8
* OCR-based number plate extraction
* High accuracy on daylight road images
* Tested on multiple vehicle images and videos

## Tech Stack

| Category        | Tools            |
| --------------- | ---------------- |
| Language        | Python           |
| Deep Learning   | YOLOv8           |
| Computer Vision | OpenCV           |
| OCR             | EasyOCR          |
| Data Processing | NumPy            |
| Annotation      | Roboflow         |
| Notebook        | Jupyter Notebook |
| Version Control | Git & GitHub     |

## Project Structure

```text
Helmet-Detection-System/
│
├── dataset/
│   ├── images/
│   └── labels/
│
├── models/
│   └── best.pt
│
├── outputs/
│
├── detect.py
├── ocr.py
├── requirements.txt
└── README.md
```

## Installation

### Clone Repository

```bash
git clone https://github.com/yourusername/Helmet-Detection-System.git
cd Helmet-Detection-System
```

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Run Detection

```bash
python detect.py
```

## Sample Workflow

1. Upload image or video.
2. Detect motorcycle and rider.
3. Check whether helmet is present.
4. Locate vehicle number plate.
5. Extract registration number using OCR.
6. Display results on screen.

## Key Features
* Real-Time Helmet Detection
* Traffic Rule Violation Monitoring
* Number Plate Recognition
* OCR Text Extraction
* Automated Vehicle Identification
* Deep Learning-Based Detection

## Future Improvements
* Live CCTV Integration
* Multi-Camera Support
* Traffic Analytics Dashboard
* Automatic Fine Generation System
* Cloud Deployment

## Author
**Aakash Mishra**
B.Tech CSE (2026)
Krishna Institute of Technology, Kanpur

Email: [aakashmishra8303@gmail.com](mailto:aakashmishra8303@gmail.com)

GitHub: https://github.com/aakash7317
