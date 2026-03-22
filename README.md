# Multimodal Drone Detection System

Multimodal drone detection system based on audio and video data.

## Description

The system combines:
- **Audio module** — CRNN (Convolutional Recurrent Neural Network) on MFCC features
- **Video module** — YOLOv5 / YOLOv8 / YOLOv12 for object detection
- **Fusion module** — Middle Fusion / Hybrid Fusion

## Structure of the repository

```
drone-detection/
├── configs/
│   └── config.yaml              
├── data/
│   ├── raw/                     # raw data
│   │   ├── audio/
│   │   └── video/
│   └── processed/               # processed data
│       ├── audio/
│       ├── video/
│       └── multimodal/
├── src/
│   ├── data/
│   │   ├── audio_dataset.py     # make dataset for audio
│   │   ├── video_dataset.py     # make dataset for video
│   │   └── multimodal_dataset.py # make composed multimodal dataset
│   ├── models/
│   │   ├── audio_crnn.py        # CRNN model
│   │   ├── video_yolo.py        # YOLO encoder
│   │   └── fusion/
│   │       ├── middle_fusion.py # Middle fusion (concat embeddings)
│   │       ├── hybrid_fusion.py   # Hybrid fusion (combine embeddings, audio prob and video conf)
│   ├── training/
│   │   ├── train_audio.py       # training audio model
│   │   ├── train_video.py       # training video models (YOLO)
│   │   └── train_fusion.py      # training fusion system
│   └── utils/
│       ├── metrics.py           # metrics (F1, mAP, etc)
│       ├── visualization.py     # plots, confusion matrix
│       └── preprocessing.py    
├── experiments/
│   ├── checkpoints/             # model weights
│   ├── results/                 # metrics and plots
│   └── logs/                   # training logs
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_results_analysis.ipynb
├── app/                         # gradio demo
│   └── demo.py
├── tests/
│   └── test_inference.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

```bash
# 1. clone repository
git clone https://github.com//yuliabol/Multimodal-Drone-Detection-System.git
cd diploma

# 2. create and activate virtual environment
python -m venv venv
source venv/bin/activate        # Linux / macOS
# venv\Scripts\activate         # Windows

# 3. install requirements
pip install -r requirements.txt
```

## Run

### training audio model
```bash
python src/training/train_audio.py --config configs/config.yaml
```

### training video model
```bash
python src/training/train_video.py --config configs/config.yaml --model yolov5
# or yolov8 / yolov12
```

### training fusion system
```bash
python src/training/train_fusion.py --config configs/config.yaml --fusion middle
# or hybrid
```

### Run demo
```bash
python app/demo.py
```

## Results

| Model             | Accuracy | F1-score | Precision | Recall |
|-------------------|----------|----------|-----------|--------|
| Audio CRNN (mono) | 96.22% | — | — | — |
| YOLOv5 (mono)     | — | — | 0.926 | — |
| Middle Fusion     | ~92.94% | — | — | — |
| Hybrid Fusion     | ~97% | — | — | — |

## Datasets

| Dataset                                                                | Modality      |
|------------------------------------------------------------------------|---------------|
| [DroneAudioDataset](https://github.com/saraalemadi/DroneAudioDataset)  | Audio         |
| [UrbanSound8K](https://www.kaggle.com/datasets/chrisfilo/urbansound8k) | Audio         |
| [Drone-detection-dataset](https://zenodo.org/record/5500576)           | Video + Audio |
| [MMAUD](https://arxiv.org/abs/2402.05833)                              | Video + Audio |
