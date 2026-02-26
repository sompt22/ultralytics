"""
YOLOv10m Training Script for TSBOW Dataset
==========================================
Dataset : TSBOW (Traffic Surveillance Benchmark for Occluded vehicles under various Weather)
          https://github.com/SKKUAutoLab/TSBOW
Model   : YOLOv10m (pretrained on COCO)

Usage:
    # Basic training
    python train_tsbow_yolov10m.py

    # Custom dataset path
    python train_tsbow_yolov10m.py --data /path/to/TSBOW

    # Resume from checkpoint
    python train_tsbow_yolov10m.py --resume runs/detect/tsbow_yolov10m/weights/last.pt

    # Multi-GPU (e.g. 4 GPUs)
    python train_tsbow_yolov10m.py --device 0,1,2,3 --batch 64

Prerequisites:
    1. Download dataset (requires HuggingFace approval):
         pip install huggingface_hub
         python utils/download_TSBOW.py --repo_id TSBOW --output_dir /path/to/TSBOW --type annotations

    2. Update TSBOW.yaml 'path' field:
         Edit ultralytics/cfg/datasets/TSBOW.yaml  →  path: /your/actual/path/to/TSBOW

    3. Verify class names match classes.txt:
         cat /path/to/TSBOW/classes.txt
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOv10m on TSBOW dataset")
    parser.add_argument(
        "--data",
        type=str,
        default="ultralytics/cfg/datasets/TSBOW.yaml",
        help="Path to dataset YAML config",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov10m.pt",
        help="Pretrained weights (yolov10m.pt) or model YAML for training from scratch",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument(
        "--imgsz",
        type=int,
        default=1280,
        help="Input image size (TSBOW baselines use 1280)",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=-1,
        help="Batch size per GPU. -1 = auto-detect based on GPU memory",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="CUDA device(s), e.g. '0' or '0,1,2,3'",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="DataLoader worker threads",
    )
    parser.add_argument(
        "--project",
        type=str,
        default="runs/detect",
        help="Save results to project/name",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="tsbow_yolov10m",
        help="Experiment name",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from (e.g. runs/detect/tsbow_yolov10m/weights/last.pt)",
    )
    parser.add_argument(
        "--cache",
        type=str,
        default="ram",
        choices=["ram", "disk", "false"],
        help="Cache images for faster training. 'ram' is fastest but needs memory.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=50,
        help="Early stopping patience (epochs without improvement)",
    )
    return parser.parse_args()


def train(args):
    model = YOLO(args.model)

    cache_val = False if args.cache == "false" else args.cache

    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        exist_ok=False,
        cache=cache_val,
        patience=args.patience,
        # Optimizer — SGD matches TSBOW baselines
        optimizer="SGD",
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        # Augmentation — tuned for surveillance/CCTV footage
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,       # CCTV is fixed angle, no rotation needed
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,        # Traffic is always upright
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,         # Slight mixup helps with occlusion cases
        copy_paste=0.0,
        # Validation
        val=True,
        save=True,
        save_period=-1,    # Save only best/last by default
        plots=True,
    )
    return results


def resume(args):
    model = YOLO(args.resume)
    results = model.train(resume=True)
    return results


def main():
    args = parse_args()

    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {args.resume}")
        print(f"Resuming training from: {args.resume}")
        results = resume(args)
    else:
        print(f"Starting training: model={args.model}  data={args.data}  imgsz={args.imgsz}  epochs={args.epochs}")
        results = train(args)

    print("\nTraining complete.")
    print(f"Results saved to: {results.save_dir}")
    print(f"Best weights  : {results.save_dir}/weights/best.pt")
    print(f"Last weights  : {results.save_dir}/weights/last.pt")


if __name__ == "__main__":
    main()
