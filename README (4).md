# Arabic Sign Language Recognition — YOLOv8

Real-time Arabic Sign Language (ArSL) detection and recognition system using YOLOv8, with a live web demo built in Flask.

## Results
| Metric | Value |
|--------|-------|
| mAP@0.5 | **0.980** |
| mAP@0.5:0.95 | **0.890** |
| Inference speed | **0.5 ms/image** (RTX 5080) |
| Classes | 28 Arabic letters |

## Project Structure
```
├── dat/
│   ├── train/          # Training images + labels (YOLO format)
│   ├── valid/          # Validation images + labels
│   ├── test/           # Test images + labels
│   └── data.yaml       # Dataset config
├── static/
│   ├── index.html      # Web demo UI
│   └── Signs_32_New.png
├── app.py              # Flask web server (live demo)
├── stage1_dataset.py   # Data loading & visualization
├── stage2_preprocessing.py  # Pre-processing & augmentation
├── stage3_4_train.py   # Model training
├── stage5_evaluation.py     # Evaluation & metrics
├── stage6_analysis_demo.py  # Failure analysis + OpenCV demo
└── requirements.txt
```

## Setup

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/arabic-sign-language-yolov8.git
cd arabic-sign-language-yolov8
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
Download the ArSL dataset from [Roboflow](https://roboflow.com) and place it in the `dat/` folder following the structure above.

### 4. Train the model (optional — skip if using pretrained weights)
```bash
python stage3_4_train.py
```

### 5. Run the web demo
```bash
python app.py
```
Then open your browser at `http://localhost:5000`

> **Note:** Update the paths in `app.py` and all stage scripts to match your local setup before running.

## How the Demo Works
- Show a hand sign to the camera
- The **stability bar** fills up as the model confirms the letter
- Once confirmed, the Arabic letter is added to the current word
- When you **remove your hand**, the word is saved and a new one begins
- Press **Clear** to reset

## Pipeline

| Stage | Description |
|-------|-------------|
| 1 | Dataset loading, class distribution, train/valid/test split |
| 2 | Resize 640×640, normalize [0,1], augmentation (flip, HSV, mosaic) |
| 3 | YOLOv8n — CSPDarknet backbone + PANet neck + decoupled head |
| 4 | AdamW optimizer, LR=0.01→0.0001 cosine, 50 epochs |
| 5 | Evaluation: Precision, Recall, F1, mAP@0.5, Confusion Matrix |
| 6 | Failure analysis — QAAF hardest class (AP=0.60) |

## Known Limitations
- Static signs only (no motion-based signs)
- QAAF class has lower accuracy (visually similar to KAAF)
- Performance may drop under poor lighting conditions

## Tech Stack
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- Flask
- OpenCV
- PyTorch
