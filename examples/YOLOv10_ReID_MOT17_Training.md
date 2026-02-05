# YOLOv10m with ReID Head for MOT17 Training

This guide demonstrates how to train YOLOv10m with a ReID (Re-Identification) head for multi-object tracking using the MOT17 dataset, similar to the FairMOT architecture.

## Overview

The implementation adds a ReID head to YOLOv10m that:
- Performs joint detection and re-identification in a single network
- Uses high-resolution P3 features for appearance embedding (128-dim by default)
- Combines detection loss (box + class + DFL) with ReID loss (triplet + ID classification)
- Enables end-to-end training on MOT17 dataset

## Architecture

```
YOLOv10m Backbone
    ↓
Detection Head (P3, P4, P5)  +  ReID Head (P3 only)
    ↓                              ↓
Box/Class predictions         128-dim features
```

## Installation

```bash
# Install Ultralytics
pip install ultralytics

# Or install from source
git clone https://github.com/ultralytics/ultralytics
cd ultralytics
pip install -e .
```

## Dataset Preparation

### 1. Download MOT17 Dataset

```bash
# Create dataset directory
mkdir -p datasets/MOT17

# Download from https://motchallenge.net/data/MOT17/
# You need to register and download:
# - MOT17.zip (training data)

# Extract
unzip MOT17.zip -d datasets/MOT17
```

### 2. Dataset Structure

After extraction, your dataset should look like:

```
datasets/MOT17/
├── train/
│   ├── MOT17-02-DPM/
│   │   ├── img1/
│   │   │   ├── 000001.jpg
│   │   │   ├── 000002.jpg
│   │   │   └── ...
│   │   ├── gt/
│   │   │   └── gt.txt
│   │   └── seqinfo.ini
│   ├── MOT17-04-DPM/
│   ├── MOT17-05-DPM/
│   ├── MOT17-09-DPM/
│   ├── MOT17-10-DPM/
│   ├── MOT17-11-DPM/
│   └── MOT17-13-DPM/
└── test/
    ├── MOT17-01-DPM/
    └── ...
```

## Training

### Basic Training

```python
from ultralytics.models.yolo.detect.train_reid import DetectionReIDTrainer

# Initialize trainer
trainer = DetectionReIDTrainer(
    overrides={
        'model': 'yolov10m-reid.yaml',
        'data': 'mot17.yaml',
        'epochs': 100,
        'imgsz': 640,
        'batch': 16,
        'device': 0,
        'project': 'runs/mot17',
        'name': 'yolov10m_reid',
    }
)

# Start training
trainer.train()
```

### Command Line Training

```bash
python -m ultralytics.models.yolo.detect.train_reid \
    model=yolov10m-reid.yaml \
    data=mot17.yaml \
    epochs=100 \
    imgsz=640 \
    batch=16 \
    device=0
```

### Training with Custom Parameters

```python
from ultralytics.models.yolo.detect.train_reid import train

train(
    model='yolov10m-reid.yaml',
    data='mot17.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    lr0=0.01,              # Initial learning rate
    lrf=0.01,              # Final learning rate factor
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=3,
    workers=8,
    device=0,
    project='runs/mot17',
    name='yolov10m_reid_custom',
    exist_ok=False,
    pretrained=True,       # Use pretrained YOLOv10m weights
    optimizer='AdamW',
    verbose=True,
    seed=0,
    deterministic=True,
)
```

## Inference and Tracking

### Using the Model for Tracking

```python
from ultralytics import YOLO
from ultralytics.trackers.reid_tracker import ReIDTracker

# Load trained model
model = YOLO('runs/mot17/yolov10m_reid/weights/best.pt')

# Perform tracking with ReID
results = model.track(
    source='path/to/video.mp4',
    tracker='reid_tracker.yaml',  # Use ReID-enhanced tracker
    save=True,
    conf=0.5,
    iou=0.7,
)

# Access tracking results
for result in results:
    boxes = result.boxes  # Boxes object
    track_ids = boxes.id  # Track IDs
    print(f"Frame: {result.frame}, Tracks: {len(track_ids)}")
```

### Inference on MOT17 Test Set

```python
import cv2
from pathlib import Path
from ultralytics import YOLO

model = YOLO('runs/mot17/yolov10m_reid/weights/best.pt')

# Process test sequences
test_dir = Path('datasets/MOT17/test')
for seq_dir in test_dir.iterdir():
    if not seq_dir.is_dir():
        continue

    img_dir = seq_dir / 'img1'
    output_file = f'results/{seq_dir.name}.txt'

    # Track sequence
    results = model.track(
        source=str(img_dir),
        tracker='reid_tracker.yaml',
        save=False,
        stream=True,
    )

    # Save results in MOT format
    with open(output_file, 'w') as f:
        for frame_id, result in enumerate(results, start=1):
            if result.boxes.id is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                track_ids = result.boxes.id.cpu().numpy()
                confs = result.boxes.conf.cpu().numpy()

                for box, tid, conf in zip(boxes, track_ids, confs):
                    x1, y1, x2, y2 = box
                    w, h = x2 - x1, y2 - y1
                    # MOT format: <frame>, <id>, <bb_left>, <bb_top>, <bb_width>, <bb_height>, <conf>, -1, -1, -1
                    f.write(f"{frame_id},{int(tid)},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},{conf:.2f},-1,-1,-1\n")
```

## Model Configuration

### YOLOv10m-ReID YAML

The model is defined in `ultralytics/cfg/models/v10/yolov10m-reid.yaml`:

```yaml
# Parameters
nc: 1  # number of classes (person only for MOT17)
reid_dim: 128  # ReID feature dimension

# Same backbone as YOLOv10m
backbone:
  # ... (identical to yolov10m.yaml)

# Detection head with ReID
head:
  # ... (identical to yolov10m.yaml)
  - [[16, 19, 22], 1, v10DetectReID, [nc, reid_dim]]
```

### Custom ReID Dimension

To change the ReID feature dimension:

```yaml
# yolov10m-reid-256.yaml
nc: 1
reid_dim: 256  # Larger feature dimension

# ... rest of config
```

## Loss Components

The training uses `E2EReIDLoss` which combines:

1. **Detection Loss** (from YOLOv10):
   - Box loss (IoU/CIoU)
   - Classification loss (BCE/Focal)
   - DFL loss (Distribution Focal Loss)

2. **ReID Loss**:
   - ID classification loss (Cross-entropy)
   - Triplet loss (Online hard triplet mining)

Loss weights:
- Detection (one2many): 0.8 → 0.1 (decreases over training)
- Detection (one2one): 0.2 → 0.9 (increases over training)
- ReID: 0.5 (constant)

## Hyperparameters

Key hyperparameters for MOT17 training:

```python
{
    'epochs': 100,
    'batch': 16,
    'imgsz': 640,
    'lr0': 0.01,           # Initial learning rate
    'lrf': 0.01,           # Final LR factor
    'momentum': 0.937,
    'weight_decay': 0.0005,
    'warmup_epochs': 3,
    'box': 7.5,            # Box loss weight
    'cls': 0.5,            # Class loss weight
    'dfl': 1.5,            # DFL loss weight
    'mosaic': 1.0,         # Mosaic augmentation
    'mixup': 0.0,          # MixUp augmentation
    'copy_paste': 0.0,     # Copy-paste augmentation
    'degrees': 0.0,        # Random rotation
    'translate': 0.1,      # Random translation
    'scale': 0.5,          # Random scaling
    'shear': 0.0,          # Random shear
    'perspective': 0.0,    # Random perspective
    'flipud': 0.0,         # Flip up-down
    'fliplr': 0.5,         # Flip left-right
    'hsv_h': 0.015,        # HSV-Hue augmentation
    'hsv_s': 0.7,          # HSV-Saturation
    'hsv_v': 0.4,          # HSV-Value
}
```

## Evaluation

### Tracking Metrics

Standard MOT metrics can be computed using TrackEval:

```bash
# Install TrackEval
git clone https://github.com/JonathonLuiten/TrackEval.git
cd TrackEval

# Run evaluation
python scripts/run_mot_challenge.py \
    --BENCHMARK MOT17 \
    --TRACKERS_TO_EVAL YOLOv10m-ReID \
    --SPLIT_TO_EVAL train \
    --METRICS HOTA CLEAR Identity \
    --USE_PARALLEL True \
    --NUM_PARALLEL_CORES 8
```

Expected metrics on MOT17:
- MOTA: ~65-70%
- IDF1: ~60-65%
- HOTA: ~55-60%

(Results depend on training configuration and hyperparameters)

## Troubleshooting

### Out of Memory

Reduce batch size:
```python
trainer = DetectionReIDTrainer(overrides={'batch': 8})  # Instead of 16
```

Or use gradient accumulation:
```python
trainer = DetectionReIDTrainer(overrides={'batch': 8, 'accumulate': 2})
```

### Slow Training

- Enable mixed precision: `amp=True`
- Use more workers: `workers=16`
- Use smaller image size: `imgsz=512`

### Poor Tracking Performance

- Increase ReID weight in tracker config
- Train for more epochs
- Use larger ReID dimension (256 instead of 128)
- Adjust tracker thresholds in `reid_tracker.yaml`

## Advanced Usage

### Transfer Learning from COCO

```python
# Start with YOLOv10m pretrained on COCO
model = YOLO('yolov10m.pt')

# Modify to add ReID head and fine-tune on MOT17
train(
    model='yolov10m-reid.yaml',
    data='mot17.yaml',
    epochs=100,
    pretrained='yolov10m.pt',  # Load backbone weights
)
```

### Multi-GPU Training

```python
train(
    model='yolov10m-reid.yaml',
    data='mot17.yaml',
    device=[0, 1, 2, 3],  # Use 4 GPUs
    batch=64,             # Total batch size across all GPUs
)
```

## References

1. **FairMOT**: Zhang et al. "FairMOT: On the Fairness of Detection and Re-Identification in Multiple Object Tracking"
2. **YOLOv10**: Wang et al. "YOLOv10: Real-Time End-to-End Object Detection"
3. **MOT Challenge**: https://motchallenge.net/

## Citation

```bibtex
@article{yolov10,
  title={YOLOv10: Real-Time End-to-End Object Detection},
  author={Wang, Ao and others},
  journal={arXiv preprint arXiv:2405.14458},
  year={2024}
}

@article{fairmot,
  title={FairMOT: On the Fairness of Detection and Re-Identification in Multiple Object Tracking},
  author={Zhang, Yifu and others},
  journal={IJCV},
  year={2021}
}
```
