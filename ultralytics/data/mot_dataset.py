# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

"""MOT (Multi-Object Tracking) dataset classes for training tracking models with ReID."""

from __future__ import annotations

import configparser
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from ultralytics.utils import LOGGER

from .dataset import YOLODataset


class MOT17Dataset(YOLODataset):
    """MOT17 Dataset class for multi-object tracking with ReID.

    This class extends YOLODataset to support MOT17 format, which includes:
    - Sequential frames from video sequences
    - Object IDs for tracking across frames
    - Bounding box annotations per frame

    The dataset handles the conversion from MOT17 format to YOLO format and provides
    identity labels for ReID training.

    Attributes:
        sequence_dirs (list): List of sequence directories.
        frame_to_sequence (dict): Mapping from global frame index to sequence info.
        id_mapping (dict): Global ID mapping across sequences to avoid ID conflicts.

    Args:
        img_path (str): Path to MOT17 dataset root directory.
        data (dict): Dataset configuration dictionary.
        **kwargs: Additional arguments passed to YOLODataset.

    Examples:
        >>> dataset = MOT17Dataset(img_path="MOT17/train", data={"names": {0: "person"}})
        >>> sample = dataset[0]
    """

    def __init__(self, *args, data: dict | None = None, **kwargs):
        """Initialize MOT17Dataset with path and configuration.

        Args:
            data (dict, optional): Dataset configuration dictionary.
            *args: Additional positional arguments for parent class.
            **kwargs: Additional keyword arguments for parent class.
        """
        self.sequence_dirs = []
        self.frame_to_sequence = {}
        self.id_mapping = {}
        self.next_global_id = 0

        # MOT17 is single-class (person) detection
        if data is None:
            data = {"names": {0: "person"}, "nc": 1}

        super().__init__(*args, data=data, task="detect", **kwargs)

    def cache_labels(self, path: Path = Path("./labels.cache")) -> dict:
        """Cache MOT17 dataset labels.

        Converts MOT17 format annotations to YOLO format and caches them.
        MOT17 format: <frame>, <id>, <bb_left>, <bb_top>, <bb_width>, <bb_height>, <conf>, <x>, <y>, <z>

        Args:
            path (Path): Path where to save the cache file.

        Returns:
            (dict): Dictionary containing cached labels with identity information.
        """
        # Try to load from cache first
        try:
            cache, exists = self.check_cache_ram(path)
            if exists:
                return cache
        except Exception:
            pass

        # Build labels from MOT17 format
        x = {"labels": []}
        nm, nf, ne, nc = 0, 0, 0, 0  # number missing, found, empty, corrupt

        # Get all sequence directories
        img_path = Path(self.im_files[0]).parent.parent if self.im_files else Path(self.img_path)

        # Check if we're in a sequence directory or parent directory
        if (img_path / "gt" / "gt.txt").exists():
            # Single sequence
            self.sequence_dirs = [img_path]
        else:
            # Multiple sequences - find all sequence directories
            self.sequence_dirs = sorted([d for d in img_path.iterdir() if d.is_dir() and (d / "gt" / "gt.txt").exists()])

        LOGGER.info(f"Found {len(self.sequence_dirs)} MOT17 sequences")

        all_im_files = []
        all_labels = []
        global_idx = 0

        for seq_dir in self.sequence_dirs:
            seq_name = seq_dir.name

            # Read sequence info
            seqinfo_path = seq_dir / "seqinfo.ini"
            if seqinfo_path.exists():
                config = configparser.ConfigParser()
                config.read(seqinfo_path)
                seq_length = int(config["Sequence"]["seqLength"])
                im_width = int(config["Sequence"]["imWidth"])
                im_height = int(config["Sequence"]["imHeight"])
                im_ext = config["Sequence"]["imExt"]
            else:
                LOGGER.warning(f"seqinfo.ini not found in {seq_dir}, using defaults")
                seq_length = len(list((seq_dir / "img1").glob("*")))
                im_width, im_height = 1920, 1080
                im_ext = ".jpg"

            # Read ground truth annotations
            gt_path = seq_dir / "gt" / "gt.txt"
            annotations = defaultdict(list)

            with open(gt_path, "r") as f:
                for line in f:
                    parts = line.strip().split(",")
                    if len(parts) < 7:
                        continue

                    frame_id = int(parts[0])
                    track_id = int(parts[1])
                    bb_left = float(parts[2])
                    bb_top = float(parts[3])
                    bb_width = float(parts[4])
                    bb_height = float(parts[5])
                    conf = float(parts[6]) if len(parts) > 6 else 1.0
                    class_id = int(parts[7]) if len(parts) > 7 else 1
                    visibility = float(parts[8]) if len(parts) > 8 else 1.0

                    # Filter out low confidence and certain classes
                    # class_id 1 = pedestrian, we keep only pedestrians
                    # conf < 0 means this is a ground truth box
                    if class_id != 1 or visibility < 0.3:
                        continue

                    # Create global unique ID
                    seq_id_key = f"{seq_name}_{track_id}"
                    if seq_id_key not in self.id_mapping:
                        self.id_mapping[seq_id_key] = self.next_global_id
                        self.next_global_id += 1

                    global_id = self.id_mapping[seq_id_key]

                    # Convert to YOLO format (normalized xywh)
                    x_center = (bb_left + bb_width / 2) / im_width
                    y_center = (bb_top + bb_height / 2) / im_height
                    w_norm = bb_width / im_width
                    h_norm = bb_height / im_height

                    annotations[frame_id].append([0, x_center, y_center, w_norm, h_norm, global_id])

            # Process each frame
            for frame_id in range(1, seq_length + 1):
                img_file = seq_dir / "img1" / f"{frame_id:06d}{im_ext}"

                if not img_file.exists():
                    nm += 1
                    continue

                all_im_files.append(str(img_file))

                # Store frame to sequence mapping
                self.frame_to_sequence[global_idx] = {
                    "sequence": seq_name,
                    "frame": frame_id,
                    "width": im_width,
                    "height": im_height,
                }

                # Get annotations for this frame
                frame_labels = annotations.get(frame_id, [])

                if len(frame_labels) == 0:
                    ne += 1

                # Format: [class, x_center, y_center, width, height, track_id]
                label_array = np.array(frame_labels, dtype=np.float32) if frame_labels else np.zeros((0, 6), dtype=np.float32)

                all_labels.append(
                    {
                        "im_file": str(img_file),
                        "shape": (im_height, im_width),
                        "cls": label_array[:, 0:1] if len(label_array) else np.zeros((0, 1), dtype=np.float32),
                        "bboxes": label_array[:, 1:5] if len(label_array) else np.zeros((0, 4), dtype=np.float32),
                        "ids": label_array[:, 5:6] if len(label_array) else np.zeros((0, 1), dtype=np.float32),
                        "normalized": True,
                        "bbox_format": "xywh",
                    }
                )

                nf += 1
                global_idx += 1

        # Update image files
        self.im_files = all_im_files

        x["labels"] = all_labels
        x["hash"] = ""
        x["results"] = nf, nm, ne, nc, len(all_labels)
        x["msgs"] = []
        x["version"] = "1.0.0"

        LOGGER.info(
            f"MOT17 dataset cached: {nf} images, {nm} missing, {ne} empty, "
            f"{self.next_global_id} unique IDs across {len(self.sequence_dirs)} sequences"
        )

        # Save cache
        if path.parent.exists():
            try:
                np.save(str(path), x)
                path.with_suffix(".cache.npy").rename(path)
            except Exception as e:
                LOGGER.warning(f"Failed to save cache to {path}: {e}")

        return x

    def get_labels(self) -> dict:
        """Returns dictionary of labels for YOLO training with identity information.

        Returns:
            (dict): Label dictionary with cls, bboxes, ids, and other metadata.
        """
        label_dict = self.labels[self.indices[self.ni]]

        # Create instances with identity information
        labels_out = {
            "im_file": label_dict["im_file"],
            "shape": label_dict["shape"],
            "cls": label_dict["cls"].copy(),
            "bboxes": label_dict["bboxes"].copy(),
            "ids": label_dict["ids"].copy() if "ids" in label_dict else np.zeros((len(label_dict["cls"]), 1)),
            "normalized": label_dict.get("normalized", True),
            "bbox_format": label_dict.get("bbox_format", "xywh"),
        }

        return labels_out

    def update_labels_info(self, label: dict) -> dict:
        """Update label info with identity tracking information.

        Args:
            label (dict): Label dictionary.

        Returns:
            (dict): Updated label dictionary with instances containing IDs.
        """
        # Get bounding boxes and IDs
        bboxes = label.pop("bboxes")
        ids = label.pop("ids") if "ids" in label else None

        # Create custom label format that includes IDs
        label["instances"] = {
            "bboxes": bboxes,
            "ids": ids if ids is not None else np.zeros((len(bboxes), 1)),
        }

        return label

    def collate_fn(self, batch: list) -> dict:
        """Collate function for MOT17 dataloader with identity information.

        Args:
            batch (list): List of samples.

        Returns:
            (dict): Batched data with img, cls, bboxes, ids, and batch indices.
        """
        new_batch = {}
        keys = batch[0].keys()
        values = list(zip(*[list(b.values()) for b in batch]))

        for i, k in enumerate(keys):
            value = values[i]
            if k == "img":
                value = torch.stack(value, 0)
            elif k in {"masks", "keypoints", "bboxes", "cls", "ids"}:
                value = torch.cat(value, 0)
            new_batch[k] = value

        # Add batch index for each detection
        new_batch["batch_idx"] = list(new_batch.get("batch_idx", []))
        for i in range(len(batch)):
            num_items = len(batch[i].get("cls", []))
            new_batch["batch_idx"].extend([i] * num_items)
        new_batch["batch_idx"] = torch.tensor(new_batch["batch_idx"])

        return new_batch
