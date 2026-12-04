# 🚦 RoadSafe AI
### AI-Powered Road Accident Detection & Vehicle Monitoring System

RoadSafe AI is an AI-powered road safety monitoring system designed to detect road accidents, identify vehicles, and monitor traffic videos using Deep Learning and Computer Vision.

## 🚀 Key Features

- CNN-based Accident and Non-Accident classification
- YOLO11n vehicle detection
- Vehicle identification: Car, Motorcycle, Bus, and Truck
- Optional Number Plate Detection and OCR using EasyOCR
- Live video monitoring
- Automatic accident audio alerts
- Start, Pause, Resume, Stop, and Replay controls
- Video zoom and brightness adjustment
- Live detection analytics
- Detection history and CSV report export
- CPU, Apple Silicon MPS, and CUDA device selection

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming |
| PyTorch | CNN accident classification |
| YOLO11n | Vehicle detection |
| OpenCV | Video processing |
| EasyOCR | Number plate text recognition |
| Streamlit | Interactive dashboard |
| Pandas | Detection reports |
| Pillow | Image processing |
| Torchvision | Image transformations |

## 🧠 System Architecture

1. Video Input — Accident and Non-Accident video datasets.
2. Frame Processing — OpenCV reads and processes video frames.
3. Accident Classification — CNN predicts Accident or Non-Accident.
4. Vehicle Detection — YOLO11n detects vehicles.
5. Number Plate Recognition — Optional plate detector and EasyOCR extract plate text.
6. Alert System — Generates an audio alert when a video changes to Accident.
7. Dashboard — Displays video streams and live analytics.
8. Report Module — Saves detection history and exports CSV reports.

## 📂 Project Structure

```text
rodesave-ai/
│
├── Data/
│   └── accident detection/
│       ├── accident/
│       ├── non_accident/
│       └── accident_model.pth
│
├── models/
│   └── license_plate_detector.pt
│
├── scripts/
│   └── roadsafe_dashboard.py
│
├── yolo11n.pt
├── requirements.txt
├── README.md
└── .gitignore
```

The structure above shows the expected model and dashboard locations. Keep your actual existing script and dataset filenames.

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/utshodeb007/rodesave-ai.git
cd rodesave-ai
```

### 2. Create a Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
python3 -m pip install --upgrade pip
pip install streamlit opencv-python easyocr pandas torch torchvision pillow ultralytics
```

For a production setup, use a `requirements.txt` file containing your tested dependency versions.

## 🤖 AI Model Setup

RoadSafe AI uses three model components.

### 1. CNN Accident Classification Model

**Required model:** `accident_model.pth`

Place the trained CNN weights here:

```text
Data/accident detection/accident_model.pth
```

The model classifies video frames into:

- Accident
- Non-Accident

**Important:** The dashboard expects weights compatible with the `AccidentCNN` architecture defined in the Python code. The model file must be trained and saved before starting the dashboard.

### 2. YOLO11n Vehicle Detection Model

**Model:** `yolo11n.pt`

The dashboard loads the model using:

```python
YOLO("yolo11n.pt")
```

Ultralytics can automatically download this model when it is not already available locally, provided the environment has internet access.

YOLO detects these vehicle classes:

- Car
- Motorcycle
- Bus
- Truck

### 3. Number Plate Detection Model (Optional)

**Model:** `license_plate_detector.pt`

Place your trained number plate detection weights here:

```text
models/license_plate_detector.pt
```

EasyOCR is used to recognize the text from detected number plates.

If this model is missing, accident classification and vehicle detection can still work. Number plate recognition will remain inactive.

## 📹 Video Dataset Setup

Place your videos in the following folders:

```text
Data/
└── accident detection/
    ├── accident/
    │   └── accident_video.mp4
    │
    └── non_accident/
        └── normal_video.mp4
```

Supported formats:

- MP4
- AVI
- MOV
- MKV
- WEBM

Both folders must contain at least one supported video to start the dashboard.

## ▶️ Run the Application

From the project root directory:

```bash
streamlit run scripts/roadsafe_dashboard.py
```

If your dashboard file is in a different location, adjust the command to match its actual path.

## 📊 Dashboard Modules

### Dashboard
- Video monitoring
- Detection settings
- Accident alerts
- Vehicle detection results
- Number plate OCR results
- Live analytics

### Detection History
- Previous detection sessions
- Detection report table
- CSV report download
- Clear history option

### System Information
- CNN model information
- YOLO model information
- Dataset status
- Processing device information

## 💻 Hardware Acceleration

RoadSafe AI automatically selects an available processing device:

- Apple Silicon — MPS
- NVIDIA GPU — CUDA
- Other supported systems — CPU

Actual acceleration depends on your installed PyTorch build and hardware.

## 🔮 Future Improvements

- Real-time CCTV camera integration
- GPS-based accident location tracking
- Emergency service notifications
- Advanced vehicle tracking
- Database integration
- Cloud deployment
- Improved number plate recognition

## 👨‍💻 Developer

**Utsho Kumar Deb**

Computer Science & Engineering

GitHub: [@utshodeb007](https://github.com/utshodeb007)

Repository: [RoadSafe AI](https://github.com/utshodeb007/rodesave-ai)

## 📜 License

This project is developed for educational and research purposes.