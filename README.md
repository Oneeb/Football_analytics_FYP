# Football Analytics FYP

YOLOv8-based **ball detection pipeline** for football match footage. Frames are extracted from a full match recording, curated into a high-quality subset, annotated for ball detection, and used to fine-tune YOLOv8 — with training offloaded to cloud GPUs (Google Colab / Kaggle).

## Pipeline Overview

```
Match videos (720p .mkv)
        │
        ▼
┌─────────────────────┐   ┌──────────────────────┐   ┌─────────────────────┐
│ 1. Frame Extraction │──▶│ 2. Frame Inspection  │──▶│ 3. Frame Selection  │
│  src/extraction/    │   │  & Sampling          │   │  src/selection/     │
└─────────────────────┘   └──────────────────────┘   └─────────────────────┘
        │                                                         │
        ▼                                                         ▼
┌─────────────────────┐   ┌──────────────────────┐   ┌─────────────────────┐
│ 6. Video Inference  │◀──│ 5. Evaluation        │◀──│ 4. Annotation +     │
│  src/inference/     │   │  src/evaluation/     │   │  YOLO Dataset Prep  │
└─────────────────────┘   └──────────────────────┘   └─────────────────────┘
```

## Repository Structure

```
Football_FYP/
├── src/
│   ├── extraction/        # Extract frames from match videos, inspect quality
│   ├── selection/         # Curate representative frames for annotation
│   ├── tracking/          # Curate frames for the player-tracking workstream
│   ├── annotation/        # Prepare & validate YOLO-format datasets
│   ├── training/          # Fine-tune YOLOv8 on ball detection data
│   ├── evaluation/        # Evaluate trained model on the test split
│   └── inference/         # Single-image & full-video inference
├── cloud/kaggle/          # Kaggle kernel scripts for GPU training
├── notebooks/             # Google Colab training notebook
├── configs/
│   └── data.yaml          # YOLO dataset configuration
└── results/
    ├── detection_images/  # Sample contact sheets / detection previews
    ├── tracking_images/   # Contact sheets for the player-tracking selection
    └── metrics/           # Extraction, inspection & annotation reports
```

## Dataset

- **Source match:** El Clásico (2017-04-23), two halves at 720p
- **Frames extracted:** full match sampled at fixed intervals
- **Selected frames:** manually reviewed and categorized into
  `clear_ball`, `small_distant_ball`, `occluded_ball`,
  `difficult_visibility`, `no_ball_negative`, and `unusable`
- **Annotation:** exported from [Roboflow](https://roboflow.com) in YOLOv8 format, split into train / valid / test

> The videos, extracted frames, and YOLO dataset are **not included** in this repository due to size. They live on local/cloud storage and Roboflow (see `.gitignore`).

## Model

- Base model: **YOLOv8n** (Ultralytics pretrained)
- Fine-tuned for single-class ball detection

## Getting Started

### Prerequisites

```bash
pip install -r requirements.txt
```

### 1. Extract frames from a match video

```bash
python src/extraction/extract_frames.py
```

### 2. Select frames for annotation

```bash
python src/selection/select_frames.py
python src/selection/finalize_selection.py
```

### 3. Select frames for player tracking (Workstream C)

Interactive Tkinter app that reviews frames one at a time and categorizes
them by how well the players are visible (`players_clear`,
`players_small_distant`, `players_partially_occluded`,
`players_heavily_occluded`, `no_players_negative`, `unusable`).

```bash
python src/tracking/select_player_frames.py      # GUI (keys 1-6, s, u, e, q)
python src/tracking/select_player_frames.py --selftest   # automated checks
python src/tracking/finalize_player_selection.py # export copies + reports
```

Selected frames are copied to `data/selected_frames/player_tracking/<category>/`
with a manifest, report and contact sheet in `results/tracking_images/`.
Original extracted frames are never modified.

### 4. Prepare the YOLO dataset

```bash
python src/annotation/prepare_yolo_dataset.py path/to/roboflow_export.zip
python src/annotation/validate_annotations.py
```

### 5. Train

Locally (if you have a GPU):

```bash
python src/training/train.py
```

Or in the cloud:

- **Colab:** open `notebooks/colab_training.ipynb`
- **Kaggle:** upload the `cloud/kaggle/` kernel

### 6. Evaluate & run inference

```bash
python src/evaluation/evaluate.py
python src/inference/predict.py          # single image
python src/inference/video_inference.py  # full video
```

## Author

**Oneeb** — Final Year Project
