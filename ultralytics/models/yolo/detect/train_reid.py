# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

"""Detection trainer with ReID support for multi-object tracking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ultralytics.data.mot_dataset import MOT17Dataset
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.utils import LOGGER
from ultralytics.utils.loss import E2ELoss, E2EReIDLoss


class DetectionReIDTrainer(DetectionTrainer):
    """A trainer class for detection models with ReID head for multi-object tracking.

    This trainer extends DetectionTrainer to support ReID (Re-Identification) heads for
    tracking applications. It handles MOT17 dataset format and uses combined detection + ReID loss.

    Attributes:
        model (DetectionModel): The YOLO detection model with ReID head.
        data (dict): Dictionary containing dataset information.
        loss_names (tuple): Names of the loss components (box_loss, cls_loss, dfl_loss, reid_loss).

    Examples:
        >>> from ultralytics.models.yolo.detect.train_reid import DetectionReIDTrainer
        >>> args = dict(model="yolov10m-reid.yaml", data="mot17.yaml", epochs=100)
        >>> trainer = DetectionReIDTrainer(overrides=args)
        >>> trainer.train()
    """

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
        """Build MOT17 Dataset for training or validation.

        Args:
            img_path (str): Path to the folder containing MOT17 sequences.
            mode (str): 'train' mode or 'val' mode.
            batch (int, optional): Size of batches for 'rect' mode.

        Returns:
            (MOT17Dataset): MOT17 dataset object configured for the specified mode.
        """
        # Check if we should use MOT17Dataset or standard YOLODataset
        dataset_type = self.data.get("type", "yolo")

        if dataset_type == "mot17" or "MOT17" in str(img_path):
            LOGGER.info(f"Using MOT17Dataset for {mode}")
            return MOT17Dataset(
                img_path=img_path,
                data=self.data,
                imgsz=self.args.imgsz,
                batch_size=batch,
                augment=mode == "train",  # augmentation
                hyp=self.args,  # hyperparameters
                rect=mode == "val",  # rectangular batches
                cache=self.args.cache or None,
                single_cls=self.args.single_cls or False,
                stride=int(self.stride),
                pad=0.0 if mode == "train" else 0.5,
                prefix=f"{mode}: ",
            )
        else:
            # Use standard detection dataset
            return super().build_dataset(img_path, mode, batch)

    def get_model(self, cfg: str | None = None, weights: str | None = None, verbose: bool = True):
        """Return a YOLO detection model with ReID head.

        Args:
            cfg (str, optional): Path to model configuration file (should contain v10DetectReID head).
            weights (str, optional): Path to model weights.
            verbose (bool): Whether to display model information.

        Returns:
            (DetectionModel): YOLO detection model with ReID head.
        """
        model = super().get_model(cfg, weights, verbose)

        # Store reid_dim for loss initialization
        if hasattr(model.model[-1], "reid_dim"):
            self.reid_dim = model.model[-1].reid_dim
        else:
            self.reid_dim = 128  # default

        return model

    def get_validator(self):
        """Return a DetectionValidator for YOLO model validation.

        Note: ReID validation metrics could be added in future (mAP for ReID).
        """
        self.loss_names = "box_loss", "cls_loss", "dfl_loss", "reid_loss"
        from ultralytics.models.yolo.detect import DetectionValidator

        return DetectionValidator(
            self.test_loader, save_dir=self.save_dir, args=self.args.copy(), _callbacks=self.callbacks
        )

    def set_model_attributes(self):
        """Set model attributes based on dataset information including ReID settings."""
        super().set_model_attributes()

        # Set ReID-specific attributes
        if hasattr(self.model.model[-1], "reid_dim"):
            LOGGER.info(f"Model has ReID head with dimension: {self.model.model[-1].reid_dim}")

    def setup_criterion(self):
        """Setup loss criterion for detection with ReID.

        Returns:
            (E2EReIDLoss | E2ELoss): Loss criterion based on model type.
        """
        # Check if model has ReID head
        model_head = self.model.model[-1]
        has_reid = hasattr(model_head, "reid_dim")

        if has_reid and getattr(model_head, "end2end", False):
            # Get number of unique IDs from dataset
            num_ids = 1000  # default
            if hasattr(self.train_loader.dataset, "next_global_id"):
                num_ids = max(self.train_loader.dataset.next_global_id, 1000)

            LOGGER.info(f"Using E2EReIDLoss with {num_ids} identities, reid_dim={self.reid_dim}")
            return E2EReIDLoss(self.model, num_ids=num_ids, reid_dim=self.reid_dim)
        elif getattr(model_head, "end2end", False):
            # Standard E2E detection without ReID
            return E2ELoss(self.model)
        else:
            # Standard detection loss
            from ultralytics.utils.loss import v8DetectionLoss

            return v8DetectionLoss(self.model)

    def set_model_attributes(self):
        """Set model attributes including number of classes and ReID dimension."""
        super().set_model_attributes()

        # Additional setup for ReID models
        model_head = self.model.model[-1]
        if hasattr(model_head, "reid_dim"):
            LOGGER.info(f"ReID feature dimension: {model_head.reid_dim}")


def train(cfg=None, **kwargs):
    """Train a YOLO detection model with ReID head for tracking.

    Args:
        cfg (str | dict, optional): Path to configuration file or dict of settings.
        **kwargs: Additional arguments passed to the trainer.

    Examples:
        >>> from ultralytics.models.yolo.detect.train_reid import train
        >>> train(model="yolov10m-reid.yaml", data="mot17.yaml", epochs=100)
    """
    from ultralytics import DEFAULT_CFG

    overrides = kwargs.copy()
    if cfg:
        if isinstance(cfg, str):
            overrides["cfg"] = cfg
        elif isinstance(cfg, dict):
            overrides.update(cfg)

    trainer = DetectionReIDTrainer(overrides=overrides)
    trainer.train()


if __name__ == "__main__":
    train()
