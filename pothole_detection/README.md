# 🚧 PotholeScan — Road Pothole Detection System

> AI-powered road damage detection for safer roads and smarter cities.

---

## Problem Statement

Potholes are a leading cause of road accidents, vehicle damage, and increased maintenance costs worldwide. Traditional inspection methods rely on manual surveys — slow, inconsistent, and expensive at scale. Municipal authorities need a faster, more reliable way to monitor road conditions and prioritize repairs.

---

## Real-World Use Case

PotholeScan is designed for:

- **Municipal road maintenance teams** — quickly triage roads needing repair.
- **Smart city platforms** — integrate AI inspection into routine monitoring pipelines.
- **Field survey crews** — upload photos from smartphones and get instant damage reports.
- **Insurance & fleet management** — document road hazards objectively with AI evidence.

---

## Features

| Feature | Description |
|---|---|
| 🤖 AI Detection | Fine-tuned YOLOv8-nano model trained on real pothole images |
| 🟥 Bounding Boxes | Red boxes drawn around every detected pothole |
| 📊 Confidence Scores | Per-detection confidence displayed on each box |
| ⚠️ Risk Level | Automatic Low / Medium / High severity classification |
| 🎛️ Threshold Sliders | Adjust confidence and IOU in real time |
| 🖼️ Side-by-Side View | Original vs annotated image for easy comparison |
| 📥 Download Result | One-click PNG download of the annotated image |
| 📋 Detection Details | Expandable table with bounding box coordinates |
| 🌑 Dark UI | Professional dark-themed Streamlit interface |

---

## Tech Stack

| Tool | Version | Purpose |
|---|---|---|
| Python | ≥ 3.9 | Core language |
| Ultralytics YOLOv8 | ≥ 8.0.0 | Object detection model |
| OpenCV | ≥ 4.8.0 | Image processing & annotation drawing |
| NumPy | ≥ 1.24.0 | Array manipulation |
| Streamlit | ≥ 1.28.0 | Web application framework |
| Pillow | ≥ 10.0.0 | Image loading & format conversion |
| PyYAML | ≥ 6.0 | Dataset config parsing |
| Pandas | ≥ 2.0.0 | Detection results table |

---

## Dataset

- **Source:** [Pothole Detection — Kaggle](https://www.kaggle.com/datasets/andrewmvd/pothole-detection)
- **Format:** Pascal VOC XML annotations
- **Content:** Road images with bounding box annotations for potholes
- **Classes:** `pothole` (class id: 0)

### How to Download

**Option A — Kaggle CLI (recommended)**
```bash
pip install kaggle
# Place your kaggle.json API token in ~/.kaggle/
kaggle datasets download -d andrewmvd/pothole-detection
unzip pothole-detection.zip -d raw_dataset
```

**Option B — Browser**
1. Visit https://www.kaggle.com/datasets/andrewmvd/pothole-detection
2. Click **Download**
3. Unzip the archive into `raw_dataset/` inside the project root

Expected structure after extraction:
```
raw_dataset/
  images/         ← road images (.jpg / .png)
  annotations/    ← Pascal VOC XML files (one per image)
```

---

## Folder Structure

```
pothole_detection/
├── app.py                  ← Streamlit web application
├── train.py                ← Model training script
├── data.yaml               ← YOLO dataset configuration
├── requirements.txt        ← Python dependencies
├── README.md               ← This file
│
├── utils/
│   ├── preprocess.py       ← VOC XML → YOLO format converter + splitter
│   └── visualize.py        ← Bounding box drawing & stats overlay
│
├── raw_dataset/            ← Raw Kaggle dataset (not modified)
│   ├── images/
│   └── annotations/
│
├── dataset/                ← Processed dataset (created by preprocess.py)
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   └── labels/
│       ├── train/
│       └── val/
│
├── models/
│   └── best.pt             ← Fine-tuned YOLOv8 weights (created by train.py)
│
└── runs/                   ← YOLO training logs and plots (auto-created)
```

---

## Setup Instructions

### Step 1 — Clone / Download the Project
```bash
git clone <repo-url>
cd pothole_detection
```
Or download and unzip the project archive.

### Step 2 — Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — Download the Dataset from Kaggle
```bash
kaggle datasets download -d andrewmvd/pothole-detection
unzip pothole-detection.zip -d raw_dataset
```
Ensure `raw_dataset/images/` and `raw_dataset/annotations/` exist.

### Step 4 — Preprocess the Dataset
```bash
python utils/preprocess.py
```
This converts VOC XML → YOLO format and splits data 80/20 into `dataset/`.

### Step 5 — Train the Model
```bash
python train.py
```
This fine-tunes YOLOv8-nano for 40 epochs and saves `models/best.pt`.  
Training time: ~15–40 minutes depending on GPU / CPU.

### Step 6 — Run the Application
```bash
streamlit run app.py
```
Open http://localhost:8501 in your browser.

---

## System Workflow

```
User Opens App
      ↓
Upload Road Image (JPG / PNG)
      ↓
Adjust Confidence & IOU Thresholds (sidebar)
      ↓
Run YOLOv8 Inference (models/best.pt)
      ↓
Detect Potholes (bounding boxes + confidence)
      ↓
Display Annotated Image + Metrics
      ↓
Download Result (optional)
```

---

## Application Flow

```
Load Dataset (raw_dataset/)
      ↓
Preprocess Data (utils/preprocess.py)
      ↓
Load Pretrained YOLOv8-nano (yolov8n.pt)
      ↓
Fine-tune Model on Pothole Dataset (train.py)
      ↓
Save Best Model (models/best.pt)
      ↓
Load Model in App (app.py — cached)
      ↓
Detect Potholes on Uploaded Image
      ↓
Display Annotated Result + Metrics
```

---

## Modules Built

| Module | File | Responsibility |
|---|---|---|
| Data Preprocessing | `utils/preprocess.py` | Parse VOC XML, convert to YOLO format, train/val split |
| Model Training | `train.py` | Fine-tune YOLOv8 on pothole dataset, save best weights |
| Visualization | `utils/visualize.py` | Draw bounding boxes, compute summary, overlay stats |
| Web Application | `app.py` | Streamlit UI — upload, infer, display, download |

---

## Input / Output Format

**Input**
- Road image file: `.jpg`, `.jpeg`, `.png`
- Any resolution (resized internally to 640×640 for inference)

**Output**
- Annotated image with red bounding boxes on each detected pothole
- Confidence score label on each bounding box
- Metrics: pothole count, average confidence, max confidence
- Risk level: Low / Medium / High
- Downloadable PNG result image

---

## Deliverables

| Deliverable | Description |
|---|---|
| `app.py` | Working Streamlit web application |
| `models/best.pt` | Fine-tuned YOLOv8 model weights |
| `utils/preprocess.py` | Complete data preprocessing script |
| `utils/visualize.py` | Complete visualization utilities |
| `train.py` | Complete model training script |
| `README.md` | Full project documentation |

---

## Success Criteria

- ✅ Model detects potholes correctly on unseen images
- ✅ Application starts without errors (`streamlit run app.py`)
- ✅ Red bounding boxes visible on output image
- ✅ Confidence scores displayed on each detection
- ✅ Risk level classified correctly (Low / Medium / High)
- ✅ Download button produces a valid PNG file
- ✅ Professional, clean dark UI
- ✅ Sidebar sliders affect detection results in real time

---

## Common Mistakes to Avoid

| Mistake | Solution |
|---|---|
| Running `app.py` before training | Always run `preprocess.py` → `train.py` first |
| Wrong dataset folder structure | `raw_dataset/images/` and `raw_dataset/annotations/` must exist |
| XML filenames don't match image filenames | Ensure `img001.jpg` has a matching `img001.xml` |
| CUDA out of memory | Reduce `BATCH` constant in `train.py` to 8 or 4 |
| App shows no detections | Lower the confidence threshold slider in the sidebar |
| `best.pt` not found | Re-run `train.py` — check for errors during training |
| `ultralytics` not installed | Run `pip install -r requirements.txt` |

---

## Optional Enhancements

- **Severity Classification** — Classify each pothole as minor / moderate / severe based on bounding box area.
- **Real-time Video Detection** — Accept video uploads and process frame-by-frame with YOLOv8.
- **Data Augmentation** — Add aggressive augmentation (colour jitter, blur, rain simulation) for better generalisation.
- **Pothole Size Estimation** — Use known camera height to convert pixel area to real-world area (m²).
- **Map Integration** — Accept GPS coordinates alongside the image and pin detections on a Folium / Leaflet map.
- **Batch Processing** — Upload a ZIP of images and get a consolidated damage report.
- **REST API** — Expose inference as a FastAPI endpoint for integration with city IoT systems.

---

## Evaluation Criteria

| Criterion | Weight |
|---|---|
| Model detects potholes correctly | High |
| Application runs without errors | High |
| Code quality (type hints, docstrings, structure) | High |
| UI design and usability | Medium |
| Metrics and risk level accuracy | Medium |
| Download functionality | Low |
| Optional enhancements implemented | Bonus |

---

*Built with ❤️ using Python, YOLOv8, and Streamlit.*

## Road Pothole Detection App
https://israrkhan032997-cyber-road-pothole-project.streamlit.app/

🛣️ Smart Road Pothole Detection — Upload a road image to automatically detect potholes using a YOLOv8 AI model, helping identify damaged road surfaces quickly and accurately.
