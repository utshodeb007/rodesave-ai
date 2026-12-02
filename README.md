# 🚦 RoadSafe AI
### AI-Powered Road Accident Detection, Vehicle Monitoring & Number Plate Recognition System

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange?logo=pytorch)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv)
![YOLO](https://img.shields.io/badge/YOLO-Object%20Detection-purple)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?logo=streamlit)
![Platform](https://img.shields.io/badge/Platform-macOS%20%7C%20Windows-lightgrey)

**RoadSafe AI** is an AI-powered road monitoring and accident detection system designed to analyze road traffic videos, identify potential accidents, detect vehicles, recognize license plates, and provide useful monitoring information through an interactive dashboard.

The project combines Deep Learning, Computer Vision, Object Detection, Image Processing, and Optical Character Recognition (OCR) to build an intelligent road safety monitoring solution.

---

## 📌 Table of Contents

- [Project Overview](#-project-overview)
- [Project Objectives](#-project-objectives)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Technology Stack](#-technology-stack)
- [AI and Machine Learning Modules](#-ai-and-machine-learning-modules)
- [Project Structure](#-project-structure)
- [Dataset and Model Information](#-dataset-and-model-information)
- [Installation](#-installation)
- [How to Run](#-how-to-run)
- [Individual Processing Modules](#-individual-processing-modules)
- [Model Evaluation](#-model-evaluation)
- [Dashboard](#-dashboard)
- [Output and Reports](#-output-and-reports)
- [Hardware Support](#-hardware-support)
- [Future Improvements](#-future-improvements)
- [Limitations](#-limitations)
- [Author](#-author)

---

## 🚀 Project Overview

Road accidents are a major road safety concern. Manual monitoring of traffic videos can be time-consuming and inefficient.

RoadSafe AI aims to automate important parts of road monitoring using artificial intelligence.

The system analyzes video frames and performs several computer vision tasks:

1. Accident and non-accident classification.
2. Vehicle detection and monitoring.
3. License plate localization.
4. Number plate text recognition.
5. Video frame extraction and enhancement.
6. Lane detection and road image analysis.
7. Interactive monitoring and detection reporting.

The system is developed using Python and integrates multiple AI and computer vision technologies into one project.

---

## 🎯 Project Objectives

- Develop an AI-based road accident detection system.
- Classify road scenes into Accident and Non-Accident categories.
- Detect vehicles in road traffic videos.
- Identify vehicle license plates.
- Extract readable number plate text using OCR.
- Improve image and video quality before recognition.
- Process multiple video frames automatically.
- Provide detection information through a dashboard.
- Generate CSV reports for detected information.

---

## ✨ Key Features

### 1. Accident Detection

- CNN-based accident classification.
- Two classification categories:
  - Accident
  - Non-Accident
- PyTorch-based model training and evaluation.
- Video frame-based prediction.

### 2. Vehicle Detection

- YOLO-based object detection.
- Vehicle classification:
  - Car
  - Motorcycle
  - Bus
  - Truck
- Bounding-box visualization.

### 3. License Plate Detection

- YOLO-based license plate localization.
- Automatic plate cropping.
- Detection of plates from extracted video frames.
- Batch processing of multiple images.

### 4. Number Plate Recognition

- EasyOCR-based text recognition.
- English character recognition.
- OpenCV image preprocessing.
- Extracted number plate text.
- CSV export of recognized plate information.

### 5. Image Enhancement

- Grayscale conversion.
- Noise reduction.
- Bilateral filtering.
- CLAHE-based contrast enhancement.
- Image sharpening.
- Enhanced image generation.

### 6. Video Enhancement

- Video frame processing.
- Noise reduction.
- Contrast improvement.
- Sharpening.
- Enhanced video output.

### 7. Lane Detection

- Image preprocessing.
- Canny edge detection.
- Hough Line Transform.
- Lane-line visualization.

### 8. Interactive Dashboard

- Streamlit-based interface.
- Video monitoring controls.
- Accident detection information.
- Vehicle detection statistics.
- Number plate recognition results.
- Detection history.
- CSV report download.

---

## 🏗️ System Architecture

The main processing workflow is:

```text
             INPUT VIDEO
                  |
                  v
           VIDEO PROCESSING
                  |
                  v
          FRAME EXTRACTION
                  |
                  v
          IMAGE ENHANCEMENT
                  |
          +-------+--------+
          |                |
          v                v
    CNN ACCIDENT       YOLO VEHICLE
    CLASSIFICATION      DETECTION
          |                |
          v                v
     ACCIDENT /          VEHICLE
    NON-ACCIDENT       IDENTIFICATION
                           |
                           v
                  LICENSE PLATE
                    DETECTION
                           |
                           v
                      PLATE CROP
                           |
                           v
                        EasyOCR
                           |
                           v
                  RECOGNIZED TEXT
                           |
                           v
                  DETECTION RESULTS
                           |
                           v
                  STREAMLIT DASHBOARD
                           |
                           v
                    CSV REPORTS
```

*Note: Individual processing scripts can also run independently. The workflow above represents the project's overall processing modules.*

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | CNN model training and inference |
| Torchvision | Image transformations |
| OpenCV | Image and video processing |
| YOLO / Ultralytics | Object and license plate detection |
| EasyOCR | Number plate text recognition |
| NumPy | Numerical operations |
| Pandas | Data processing and CSV reports |
| Matplotlib | Model evaluation visualization |
| Streamlit | Interactive web dashboard |
| Pillow | Image processing |

---

## 🧠 AI and Machine Learning Modules

### CNN – Accident Classification

The accident classification module uses a Convolutional Neural Network (CNN) implemented with PyTorch.

**Classification output:**

- Accident
- Non-Accident

**Input image size:** 128 × 128 pixels.

**Model file:**

```text
Data/accident detection/accident_model.pth
```

### YOLO – Vehicle Detection

YOLO is used to identify vehicles in road images and video frames.

Supported vehicle classes:

- Car
- Motorcycle
- Bus
- Truck

The project uses the YOLO11n model for vehicle detection.

### License Plate Detection

A trained YOLO license plate detection model is used to locate number plates.

**Model file:**

```text
models/license_plate_detector.pt
```

The detection module identifies license plate regions and extracts cropped plate images.

### EasyOCR – Number Plate Recognition

EasyOCR converts detected license plate images into readable text.

**Processing steps:**

1. Detect the license plate.
2. Crop the detected plate.
3. Preprocess the image.
4. Pass the image to EasyOCR.
5. Extract recognized text.
6. Save recognition results.

**OCR language:** English.

---

## 📁 Project Structure

The following is a representative structure of the project, including the current processing scripts and backup directory.

```text
RoadSafeAI/
│
├── Data/
│   ├── accident detection/
│   │   ├── accident/
│   │   ├── non_accident/
│   │   ├── prepared_dataset/
│   │   │   ├── train/
│   │   │   └── test/
│   │   ├── accident_model.pth
│   │   └── confusion_matrix.png
│   │
│   ├── RAW_videos/
│   ├── extracted_frames/
│   ├── extracted_frames_all/
│   ├── detected_frames/
│   │
│   ├── number_plates/
│   │
│   ├── plate_detection/
│   │   ├── cropped_plates/
│   │   └── detected_frames/
│   │
│   └── plate_detection_all/
│       ├── cropped_plates/
│       └── detected_frames/
│
├── models/
│   └── license_plate_detector.pt
│
├── scripts/
│   ├── combined_accident_detection.py
│   ├── detect_objects.py
│   ├── detect_license_plates.py
│   ├── detect_all_number_plates.py
│   ├── enhance_plates.py
│   ├── extract_all_enhanced_frames.py
│   ├── extract_dataset_frames.py
│   ├── extract_enhanced_frames.py
│   ├── extract_frames.py
│   ├── lane_detection.py
│   ├── load_test.py
│   ├── number_plate_detector.py
│   ├── predict_model.py
│   ├── prepare_dataset.py
│   ├── roadsafe_dashboard.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── video_enhancement.py
│   ├── vehicle_detection.py
│   └── video_accident_detector.py
│
├── backup_scripts/
│   ├── lane_detect_test.py
│   ├── number_plate_detector.py
│   ├── roadsafe_dashboard_before_integration.py
│   ├── test_enhanced_plates.py
│   └── test_load_frame.py
│
├── yolo11n.pt
├── yolo26n.pt
├── .gitignore
├── README.md
└── requirements.txt
```

**Important:** The structure above documents the known modules and expected data/model locations. Actual dataset folders and model files may differ depending on which assets have been downloaded or generated locally.

---

## 📊 Dataset and Model Information

### Accident Classification Dataset

| Dataset | Number of Images |
|---|---:|
| Training | 3,600 |
| Testing | 900 |
| Total | 4,500 |

**Classification labels:**

- Accident
- Non-Accident

### Training Configuration

- Framework: PyTorch
- Model type: CNN
- Input size: 128 × 128
- Training epochs: 10
- Hardware acceleration: Apple MPS when available

### Trained Model

```text
Data/accident detection/accident_model.pth
```

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/utshodeb007/rodesave-ai.git
```

### 2. Navigate to the Project Directory

```bash
cd rodesave-ai
```

### 3. Create a Virtual Environment

```bash
python3 -m venv venv
```

### 4. Activate the Virtual Environment

For macOS / Linux:

```bash
source venv/bin/activate
```

For Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

If `requirements.txt` is available:

```bash
pip install -r requirements.txt
```

Alternatively, install the main packages:

```bash
pip install torch torchvision
pip install opencv-python
pip install ultralytics
pip install easyocr
pip install numpy pandas matplotlib
pip install streamlit pillow
```

---

## ▶️ How to Run

### Run the Streamlit Dashboard

```bash
streamlit run scripts/roadsafe_dashboard.py
```

The dashboard will be available at:

```text
http://localhost:8501
```

### Train the Accident Detection Model

```bash
python3 scripts/train_model.py
```

### Evaluate the Trained Model

```bash
python3 scripts/evaluate_model.py
```

### Run Accident Prediction

```bash
python3 scripts/predict_model.py
```

### Run Vehicle Detection

```bash
python3 scripts/detect_objects.py
```

### Run License Plate Detection

```bash
python3 scripts/detect_license_plates.py
```

### Run Batch Number Plate Detection

```bash
python3 scripts/detect_all_number_plates.py
```

### Run Image Enhancement

```bash
python3 scripts/enhance_plates.py
```

### Run Video Enhancement

```bash
python3 scripts/video_enhancement.py
```

### Run Lane Detection

```bash
python3 scripts/lane_detection.py
```

*Run each script from the project root directory. Some scripts may require their configured input folders and trained model weights.*

---

## 🔬 Individual Processing Modules

### Frame Extraction

The frame extraction modules convert video files into images for further processing.

Available scripts:

```text
extract_frames.py
extract_dataset_frames.py
extract_enhanced_frames.py
extract_all_enhanced_frames.py
```

### Image Enhancement Pipeline

The image enhancement process improves the visual quality of images before license plate recognition.

```text
Input Image
    |
    v
Grayscale Conversion
    |
    v
Noise Reduction
    |
    v
CLAHE Enhancement
    |
    v
Image Sharpening
    |
    v
Enhanced Image
```

### Number Plate Detection Pipeline

```text
Extracted Frame
      |
      v
 YOLO Detection
      |
      v
 Plate Bounding Box
      |
      v
   Plate Crop
      |
      v
  OpenCV Processing
      |
      v
    EasyOCR
      |
      v
 Recognized Text
```

---

## 📈 Model Evaluation

The accident classification model was evaluated using 900 test images.

### Evaluation Results

| Metric | Result |
|---|---:|
| Accuracy | 95.67% |
| Precision | 95.88% |
| Recall | 94.33% |
| F1 Score | 95.04% |

### Confusion Matrix

```text
                  Predicted
                 Accident  Non-Accident

Actual Accident     271         29

Actual Non-Accident  10        590
```

### Classification Results

| Class | Precision | Recall | F1 Score |
|---|---:|---:|---:|
| Accident | 0.96 | 0.90 | 0.93 |
| Non-Accident | 0.95 | 0.98 | 0.97 |

These are the recorded evaluation results from the project's test dataset. They do not guarantee the same performance on new real-world traffic videos.

---

## 🖥️ Dashboard

The RoadSafe AI dashboard is developed using Streamlit.

### Dashboard Modules

**1. Dashboard**
- Video monitoring.
- Accident and non-accident video information.
- Detection settings.
- Video playback controls.
- Vehicle detection information.
- Number plate recognition results.

**2. Detection History**
- Previous detection records.
- Detection history table.
- CSV report download.
- Clear detection history option.

**3. System Information**
- CNN model information.
- YOLO model information.
- License plate detector status.
- OCR engine information.
- Processing device information.

---

## 📂 Output and Reports

The system generates different output files during processing.

| Output | Description |
|---|---|
| Extracted frames | Images extracted from videos |
| Enhanced images | Improved image quality |
| Cropped plates | Cropped license plate images |
| Detected frames | Images with detection annotations |
| CSV reports | Recognized number plate and detection records |
| Confusion matrix | Accident classification evaluation |

Generated outputs are stored in their configured project data directories.

---

## 💻 Hardware Support

RoadSafe AI supports different processing devices through PyTorch and the available hardware backends.

| Hardware | Processing |
|---|---|
| Apple Silicon Mac | MPS acceleration when supported |
| NVIDIA GPU | CUDA acceleration when available |
| CPU | CPU-based processing |

The project has been developed and tested in a macOS environment using an Apple Silicon MacBook Air.

---

## 🔮 Future Improvements

Potential future development areas include:

- Real-time CCTV camera integration.
- Live accident monitoring.
- Automatic emergency notification.
- Improved license plate recognition for low-quality videos.
- Better recognition under low-light conditions.
- Bangladesh vehicle number plate recognition improvements.
- Advanced lane detection.
- More robust accident classification.
- Cloud-based monitoring and reporting.
- Database integration for detection history.
- GPS-based accident location tracking.

---

## ⚠️ Limitations

- Detection accuracy depends on video quality and lighting conditions.
- Blurred or very small number plates may not be recognized correctly.
- Performance depends on the available processing hardware.
- Required trained model weights must be available locally.
- Real-world deployment requires additional testing and validation.
- The system is intended as an AI-assisted monitoring tool, not a replacement for emergency services or human verification.

---

## 👨‍💻 Author

**Utsho Kumar Deb**

Computer Science & Engineering (CSE)  
Northern University Bangladesh

**Project:** RoadSafe AI  
**Category:** Artificial Intelligence | Machine Learning | Deep Learning | Computer Vision

### GitHub Repository

[https://github.com/utshodeb007/rodesave-ai](https://github.com/utshodeb007/rodesave-ai)

---

## 📜 License

This project is developed for academic and research purposes.

A formal open-source license can be added to the repository separately.

---

⭐ If you find this project interesting, consider starring the repository on GitHub.

**RoadSafe AI — Making Roads Safer Through Artificial Intelligence.** 🚦
