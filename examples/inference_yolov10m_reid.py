#!/usr/bin/env python3
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

"""
Example script for inference with YOLOv10m-ReID model for multi-object tracking.

This script demonstrates how to use a trained YOLOv10m-ReID model for tracking on videos.

Usage:
    python examples/inference_yolov10m_reid.py --source path/to/video.mp4
    python examples/inference_yolov10m_reid.py --source 0  # Webcam
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="YOLOv10m-ReID inference for tracking")
    parser.add_argument(
        "--model",
        type=str,
        default="runs/mot17/yolov10m_reid/weights/best.pt",
        help="Path to trained model weights",
    )
    parser.add_argument(
        "--source", type=str, default="0", help="Video source (file path, URL, or webcam device)"
    )
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.7, help="IoU threshold for NMS")
    parser.add_argument("--tracker", type=str, default="botsort.yaml", help="Tracker config file")
    parser.add_argument("--save", action="store_true", help="Save tracking results")
    parser.add_argument("--show", action="store_true", help="Show tracking results")
    parser.add_argument("--save-txt", action="store_true", help="Save results to *.txt")
    parser.add_argument("--save-conf", action="store_true", help="Save confidences in txt")
    parser.add_argument("--project", type=str, default="runs/track", help="Save results to project/name")
    parser.add_argument("--name", type=str, default="exp", help="Save results to project/name")
    parser.add_argument("--exist-ok", action="store_true", help="Existing project/name ok")
    parser.add_argument("--device", type=str, default="0", help="Device (cuda:0 or cpu)")
    parser.add_argument("--vid-stride", type=int, default=1, help="Video frame-rate stride")

    return parser.parse_args()


def main():
    """Run tracking inference with YOLOv10m-ReID model."""
    args = parse_args()

    # Load model
    print(f"Loading model from: {args.model}")
    model = YOLO(args.model)

    # Check if model has ReID head
    if hasattr(model.model.model[-1], "reid_dim"):
        print(f"Model has ReID head with dimension: {model.model.model[-1].reid_dim}")
        print("Using ReID-enhanced tracking")
    else:
        print("Warning: Model does not have ReID head, using standard tracking")

    # Run tracking
    print(f"\nRunning tracking on: {args.source}")
    print(f"Tracker: {args.tracker}")
    print(f"Confidence threshold: {args.conf}")
    print(f"IoU threshold: {args.iou}")
    print("-" * 80)

    results = model.track(
        source=args.source,
        conf=args.conf,
        iou=args.iou,
        tracker=args.tracker,
        save=args.save,
        show=args.show,
        save_txt=args.save_txt,
        save_conf=args.save_conf,
        project=args.project,
        name=args.name,
        exist_ok=args.exist_ok,
        device=args.device,
        vid_stride=args.vid_stride,
        stream=True,
    )

    # Process results
    frame_count = 0
    total_tracks = 0

    for result in results:
        frame_count += 1
        if result.boxes.id is not None:
            num_tracks = len(result.boxes.id)
            total_tracks += num_tracks

            if frame_count % 30 == 0:  # Print every 30 frames
                print(f"Frame {frame_count}: {num_tracks} tracks")

    print("-" * 80)
    print(f"\nProcessed {frame_count} frames")
    print(f"Average tracks per frame: {total_tracks / frame_count:.2f}")

    if args.save:
        print(f"\nResults saved to: {args.project}/{args.name}")


if __name__ == "__main__":
    main()
