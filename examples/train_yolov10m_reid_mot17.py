#!/usr/bin/env python3
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

"""
Example script for training YOLOv10m with ReID head on MOT17 dataset.

This script demonstrates how to train a YOLOv10m model with a Re-Identification (ReID) head
for multi-object tracking using the MOT17 dataset, similar to FairMOT architecture.

Usage:
    python examples/train_yolov10m_reid_mot17.py
"""

from ultralytics.models.yolo.detect.train_reid import train


def main():
    """Train YOLOv10m with ReID head on MOT17 dataset."""

    # Training configuration
    config = {
        # Model and data
        "model": "yolov10m-reid.yaml",  # YOLOv10m with ReID head
        "data": "mot17.yaml",  # MOT17 dataset config
        # Training parameters
        "epochs": 100,
        "batch": 16,
        "imgsz": 640,
        "device": 0,  # GPU device, or 'cpu'
        # Optimizer
        "optimizer": "AdamW",
        "lr0": 0.001,  # Initial learning rate
        "lrf": 0.01,  # Final learning rate factor
        "momentum": 0.937,
        "weight_decay": 0.0005,
        # Augmentation
        "hsv_h": 0.015,  # HSV-Hue augmentation
        "hsv_s": 0.7,  # HSV-Saturation
        "hsv_v": 0.4,  # HSV-Value
        "degrees": 0.0,  # Rotation (disabled for tracking)
        "translate": 0.1,  # Translation
        "scale": 0.5,  # Scale
        "shear": 0.0,  # Shear (disabled)
        "perspective": 0.0,  # Perspective (disabled)
        "flipud": 0.0,  # Flip up-down (disabled)
        "fliplr": 0.5,  # Flip left-right
        "mosaic": 1.0,  # Mosaic augmentation
        "mixup": 0.0,  # MixUp (disabled)
        # Loss weights
        "box": 7.5,
        "cls": 0.5,
        "dfl": 1.5,
        # Training settings
        "warmup_epochs": 3,
        "patience": 50,  # Early stopping patience
        "save_period": 10,  # Save checkpoint every N epochs
        "workers": 8,
        "project": "runs/mot17",
        "name": "yolov10m_reid",
        "exist_ok": False,
        "verbose": True,
        "seed": 0,
        "deterministic": True,
        "amp": True,  # Automatic Mixed Precision
    }

    # Start training
    print("=" * 80)
    print("Training YOLOv10m with ReID head on MOT17 dataset")
    print("=" * 80)
    print(f"\nConfiguration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print("\n" + "=" * 80)

    train(**config)

    print("\n" + "=" * 80)
    print("Training completed!")
    print(f"Results saved to: {config['project']}/{config['name']}")
    print("=" * 80)


if __name__ == "__main__":
    main()
