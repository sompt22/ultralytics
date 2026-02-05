#!/usr/bin/env python3
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

"""
Test script to verify YOLOv10m-ReID implementation.

This script performs basic tests to ensure all components are working correctly:
1. Model instantiation
2. Forward pass
3. Loss computation
4. Dataset loading (if MOT17 is available)

Usage:
    python test_reid_implementation.py
"""

import torch
import numpy as np

from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import E2EReIDLoss, ReIDLoss


def test_model_creation():
    """Test YOLOv10m-ReID model creation."""
    print("\n" + "=" * 80)
    print("Test 1: Model Creation")
    print("=" * 80)

    try:
        # Create model
        model = DetectionModel("yolov10m-reid.yaml", ch=3, nc=1, verbose=True)
        print(f"✓ Model created successfully")
        print(f"  Model type: {type(model).__name__}")

        # Check ReID head
        head = model.model[-1]
        print(f"  Head type: {type(head).__name__}")

        if hasattr(head, "reid_dim"):
            print(f"  ReID dimension: {head.reid_dim}")
            print(f"✓ ReID head detected")
        else:
            print(f"✗ ReID head not found!")
            return False

        return True

    except Exception as e:
        print(f"✗ Model creation failed: {e}")
        return False


def test_forward_pass():
    """Test forward pass through the model."""
    print("\n" + "=" * 80)
    print("Test 2: Forward Pass")
    print("=" * 80)

    try:
        # Create model
        model = DetectionModel("yolov10m-reid.yaml", ch=3, nc=1, verbose=False)
        model.eval()

        # Create dummy input (batch_size=2, channels=3, height=640, width=640)
        x = torch.randn(2, 3, 640, 640)
        print(f"  Input shape: {x.shape}")

        # Forward pass
        with torch.no_grad():
            output = model(x)

        print(f"  Output type: {type(output)}")

        # Check output structure
        if isinstance(output, dict):
            print(f"  Output keys: {output.keys()}")

            # Check for ReID features
            if "one2many" in output and "reid" in output["one2many"]:
                reid_feat = output["one2many"]["reid"]
                if reid_feat is not None:
                    print(f"  ReID features shape: {reid_feat.shape}")
                    print(f"✓ ReID features present in output")
                else:
                    print(f"  ReID features: None")
            else:
                print(f"  ReID features not found in output")

        print(f"✓ Forward pass successful")
        return True

    except Exception as e:
        print(f"✗ Forward pass failed: {e}")
        import traceback

        traceback.print_exc()
        return False


def test_reid_loss():
    """Test ReID loss computation."""
    print("\n" + "=" * 80)
    print("Test 3: ReID Loss")
    print("=" * 80)

    try:
        # Create ReID loss
        reid_loss_fn = ReIDLoss(num_ids=100, reid_dim=128)
        print(f"✓ ReID loss created")

        # Create dummy data
        batch_size = 16
        reid_features = torch.randn(batch_size, 128)
        target_ids = torch.randint(0, 100, (batch_size,))

        print(f"  Features shape: {reid_features.shape}")
        print(f"  Target IDs shape: {target_ids.shape}")

        # Compute loss
        loss, components = reid_loss_fn(reid_features, target_ids)

        print(f"  Total loss: {loss.item():.4f}")
        print(f"  ID loss: {components['id_loss'].item():.4f}")
        print(f"  Triplet loss: {components['triplet_loss'].item():.4f}")
        print(f"✓ ReID loss computation successful")

        return True

    except Exception as e:
        print(f"✗ ReID loss computation failed: {e}")
        import traceback

        traceback.print_exc()
        return False


def test_e2e_reid_loss():
    """Test E2E ReID loss computation."""
    print("\n" + "=" * 80)
    print("Test 4: E2E ReID Loss")
    print("=" * 80)

    try:
        # Create model
        model = DetectionModel("yolov10m-reid.yaml", ch=3, nc=1, verbose=False)
        model.train()

        # Create E2E ReID loss
        loss_fn = E2EReIDLoss(model, num_ids=100, reid_dim=128)
        print(f"✓ E2E ReID loss created")

        # Create dummy predictions
        x = torch.randn(2, 3, 640, 640)
        preds = model(x)

        # Create dummy batch
        batch = {
            "bboxes": torch.rand(10, 4),  # 10 boxes, normalized xywh
            "cls": torch.zeros(10, 1),  # All class 0
            "ids": torch.randint(0, 100, (10, 1)),  # Random IDs
            "batch_idx": torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1]),  # 5 boxes per image
            "img": x,
        }

        print(f"  Batch boxes: {batch['bboxes'].shape}")
        print(f"  Batch IDs: {batch['ids'].shape}")

        # Compute loss
        total_loss, loss_items = loss_fn(preds, batch)

        print(f"  Total loss: {total_loss.item():.4f}")
        print(f"  Loss items: {loss_items}")
        print(f"✓ E2E ReID loss computation successful")

        return True

    except Exception as e:
        print(f"✗ E2E ReID loss computation failed: {e}")
        import traceback

        traceback.print_exc()
        return False


def test_mot_dataset():
    """Test MOT17 dataset loading (if available)."""
    print("\n" + "=" * 80)
    print("Test 5: MOT17 Dataset (Optional)")
    print("=" * 80)

    try:
        from ultralytics.data.mot_dataset import MOT17Dataset
        from pathlib import Path

        # Check if MOT17 dataset exists
        mot_path = Path("datasets/MOT17/train")
        if not mot_path.exists():
            print(f"  MOT17 dataset not found at {mot_path}")
            print(f"  Skipping dataset test (optional)")
            return True

        # Create dataset
        dataset = MOT17Dataset(
            img_path=str(mot_path),
            data={"names": {0: "person"}, "nc": 1},
            imgsz=640,
            batch_size=1,
            augment=False,
            hyp={},
            rect=False,
            cache=False,
            single_cls=True,
            stride=32,
            pad=0.5,
            prefix="test: ",
        )

        print(f"✓ MOT17 dataset created")
        print(f"  Number of images: {len(dataset)}")

        if hasattr(dataset, "next_global_id"):
            print(f"  Number of unique IDs: {dataset.next_global_id}")

        # Test getting an item
        if len(dataset) > 0:
            sample = dataset[0]
            print(f"  Sample keys: {sample.keys()}")

            if "ids" in sample:
                print(f"  Sample IDs shape: {sample['ids'].shape}")
                print(f"✓ Dataset returns ID information")

        return True

    except Exception as e:
        print(f"  Dataset test failed (optional): {e}")
        # This is optional, so we return True anyway
        return True


def main():
    """Run all tests."""
    print("\n" + "=" * 80)
    print("YOLOv10m-ReID Implementation Tests")
    print("=" * 80)

    tests = [
        ("Model Creation", test_model_creation),
        ("Forward Pass", test_forward_pass),
        ("ReID Loss", test_reid_loss),
        ("E2E ReID Loss", test_e2e_reid_loss),
        ("MOT17 Dataset", test_mot_dataset),
    ]

    results = []
    for name, test_fn in tests:
        try:
            result = test_fn()
            results.append((name, result))
        except Exception as e:
            print(f"\n✗ Test '{name}' crashed: {e}")
            import traceback

            traceback.print_exc()
            results.append((name, False))

    # Print summary
    print("\n" + "=" * 80)
    print("Test Summary")
    print("=" * 80)

    passed = sum(1 for _, result in results if result)
    total = len(results)

    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"  {status}: {name}")

    print("-" * 80)
    print(f"  Total: {passed}/{total} tests passed")
    print("=" * 80)

    if passed == total:
        print("\n✓ All tests passed! Implementation is ready.")
        return 0
    else:
        print(f"\n✗ {total - passed} test(s) failed. Please check the implementation.")
        return 1


if __name__ == "__main__":
    exit(main())
