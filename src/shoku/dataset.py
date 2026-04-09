"""
dataset.py

ShokuDataset — extends YOLODataset to load per-box weight (grams) from the
6th column of YOLO label files and carry it through the full augmentation
pipeline into batch["weights"] for v8WeightDetectionLoss.

ShokuTrainer — extends DetectionTrainer to use ShokuDataset and
WeightDetectionModel.

The weight column flows through three augmentation transforms that combine
boxes from multiple images:

  WeightMosaic  — replaces Mosaic;  concatenates weights and applies the same
                  zero-area-box filter as Mosaic._cat_labels
  WeightMixUp   — replaces MixUp;   concatenates weights from both images
  WeightCutMix  — replaces CutMix;  weights for the cut-in region are -1
                  (sentinel) because the exact boxes selected are internal to
                  CutMix.  Default CutMix p=0, so this path is rarely taken.

-1.0 is the sentinel for "no weight data available". The loss function filters
these out before computing the Huber loss.
"""

import numpy as np
import torch
from pathlib import Path

from .ultralytics.data.dataset import YOLODataset
from .ultralytics.data.augment import Compose, CutMix, LetterBox, MixUp, Mosaic
from .ultralytics.models.yolo.detect.train import DetectionTrainer
from .ultralytics.nn.tasks import WeightDetectionModel
from .ultralytics.utils import RANK, colorstr
from .ultralytics.utils.instance import Instances
from .ultralytics.utils.torch_utils import unwrap_model


# ---------------------------------------------------------------------------
# Weight-aware augmentation replacements
# ---------------------------------------------------------------------------

class WeightMosaic(Mosaic):
    """Mosaic augmentation that also concatenates per-box gram weights."""

    def _cat_labels(self, mosaic_labels: list[dict]) -> dict:
        if not mosaic_labels:
            return {}
        cls = []
        instances = []
        weights_list = []
        imgsz = self.imgsz * 2
        for lb in mosaic_labels:
            cls.append(lb["cls"])
            instances.append(lb["instances"])
            n = len(lb["cls"])
            weights_list.append(lb.get("weights", np.full(n, -1.0, dtype=np.float32)))
        final_labels = {
            "im_file":       mosaic_labels[0]["im_file"],
            "ori_shape":     mosaic_labels[0]["ori_shape"],
            "resized_shape": (imgsz, imgsz),
            "cls":           np.concatenate(cls, 0),
            "instances":     Instances.concatenate(instances, axis=0),
            "mosaic_border": self.border,
        }
        final_labels["instances"].clip(imgsz, imgsz)
        good = final_labels["instances"].remove_zero_area_boxes()
        final_labels["cls"]     = final_labels["cls"][good]
        final_labels["weights"] = np.concatenate(weights_list, 0)[good]
        if "texts" in mosaic_labels[0]:
            final_labels["texts"] = mosaic_labels[0]["texts"]
        return final_labels


class WeightMixUp(MixUp):
    """MixUp augmentation that also concatenates per-box gram weights."""

    def _mix_transform(self, labels: dict) -> dict:
        labels2 = labels["mix_labels"][0]
        w1 = labels.get("weights",  np.full(len(labels["cls"]),  -1.0, dtype=np.float32))
        w2 = labels2.get("weights", np.full(len(labels2["cls"]), -1.0, dtype=np.float32))
        labels = super()._mix_transform(labels)
        labels["weights"] = np.concatenate([w1, w2], 0)
        return labels


class WeightCutMix(CutMix):
    """CutMix augmentation that carries weights; cut-in boxes get sentinel -1."""

    def _mix_transform(self, labels: dict) -> dict:
        n_before = len(labels["cls"])
        w1 = labels.get("weights", np.full(n_before, -1.0, dtype=np.float32))
        labels = super()._mix_transform(labels)
        n_added = len(labels["cls"]) - n_before
        if n_added > 0:
            labels["weights"] = np.concatenate(
                [w1, np.full(n_added, -1.0, dtype=np.float32)], 0
            )
        else:
            labels["weights"] = w1
        return labels


# ---------------------------------------------------------------------------
# Transform tree patcher
# ---------------------------------------------------------------------------

def _patch_weight_augmentations(transforms: Compose, dataset: "ShokuDataset") -> Compose:
    """Recursively replace Mosaic / MixUp / CutMix with weight-aware variants."""
    for i, t in enumerate(transforms.transforms):
        if isinstance(t, Compose):
            _patch_weight_augmentations(t, dataset)
        elif isinstance(t, Mosaic):
            transforms.transforms[i] = WeightMosaic(
                dataset, imgsz=t.imgsz, p=t.p, n=t.n
            )
        elif isinstance(t, MixUp):
            pre = t.pre_transform
            if isinstance(pre, Compose):
                _patch_weight_augmentations(pre, dataset)
            transforms.transforms[i] = WeightMixUp(dataset, pre_transform=pre, p=t.p)
        elif isinstance(t, CutMix):
            pre = t.pre_transform
            if isinstance(pre, Compose):
                _patch_weight_augmentations(pre, dataset)
            transforms.transforms[i] = WeightCutMix(
                dataset, pre_transform=pre, p=t.p,
                beta=t.beta, num_areas=t.num_areas,
            )
        elif hasattr(t, "pre_transform") and isinstance(t.pre_transform, Compose):
            # e.g. CopyPaste with a nested pre_transform Compose
            _patch_weight_augmentations(t.pre_transform, dataset)
    return transforms


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class ShokuDataset(YOLODataset):
    """
    YOLODataset extended to load gram weights from the 6th label column.

    Each label file has lines:  class_id cx cy w h weight_g
    weight_g is read here and attached as lb["weights"] (float32, shape (n,)).
    -1.0 means the 6th column was absent for that box.

    The weights array is carried through augmentation (mosaic, mixup, cutmix)
    by the Weight* transform wrappers and eventually lands in
    batch["weights"] as a flat float32 tensor aligned with batch["cls"].
    """

    def get_labels(self) -> list[dict]:
        """Load labels + attach per-box gram weights from the 6th column."""
        labels = super().get_labels()
        for lb in labels:
            im_path = Path(lb["im_file"])
            # YOLO convention: .../images/split/foo.jpg → .../labels/split/foo.txt
            lf = Path(str(im_path).replace("/images/", "/labels/")).with_suffix(".txt")
            n = len(lb["cls"])
            weights = np.full(n, -1.0, dtype=np.float32)
            if lf.exists():
                for i, line in enumerate(lf.read_text().splitlines()):
                    if i >= n:
                        break
                    parts = line.strip().split()
                    if len(parts) >= 6:
                        weights[i] = float(parts[5])
            lb["weights"] = weights
        return labels

    def build_transforms(self, hyp=None):
        """Build transforms, replacing Mosaic/MixUp/CutMix with weight-aware versions."""
        transforms = super().build_transforms(hyp)
        if self.augment:
            _patch_weight_augmentations(transforms, self)
        return transforms

    @staticmethod
    def collate_fn(batch: list[dict]) -> dict:
        """Collate a batch, converting per-sample weight arrays into a flat tensor."""
        new_batch = YOLODataset.collate_fn(batch)
        if "weights" in new_batch:
            # After base collate_fn, "weights" is a tuple of numpy arrays (one per sample)
            ws = new_batch["weights"]
            new_batch["weights"] = torch.cat(
                [torch.from_numpy(w) if isinstance(w, np.ndarray) else w for w in ws], 0
            )
        return new_batch


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class ShokuTrainer(DetectionTrainer):
    """
    DetectionTrainer subclass that wires ShokuDataset and WeightDetectionModel.

    Usage:
        trainer = ShokuTrainer(overrides={
            "model": "src/shoku/ultralytics/cfg/models/shoku/shoku.yaml",
            "data":  "data/yolo_dataset/data.yaml",
            "epochs": 100,
            "batch": 16,
            "imgsz": 640,
            "device": "0",       # GPU index, or "cpu"
            "weight_loss": 1.0,  # gain for the Huber weight term
        })
        trainer.train()
    """

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
        """Return a ShokuDataset for the given image path and mode."""
        gs = max(int(unwrap_model(self.model).stride.max()), 32)
        return ShokuDataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch,
            augment=mode == "train",
            hyp=self.args,
            rect=self.args.rect or (mode == "val"),
            cache=self.args.cache or None,
            single_cls=self.args.single_cls or False,
            stride=gs,
            pad=0.0 if mode == "train" else 0.5,
            prefix=colorstr(f"{mode}: "),
            task=self.args.task,
            classes=self.args.classes,
            data=self.data,
            fraction=self.args.fraction if mode == "train" else 1.0,
        )

    def get_model(self, cfg: str | None = None, weights: str | None = None, verbose: bool = True):
        """Return a WeightDetectionModel (YOLO26 backbone + weight head)."""
        model = WeightDetectionModel(
            cfg, nc=self.data["nc"], verbose=verbose and RANK == -1
        )
        if weights:
            model.load(weights)
        return model
