"""
dataset.py

ShokuDataset — extends YOLODataset to load per-box gram weights from the 6th
column of YOLO label files and feed them into batch["weights"] for
v8WeightDetectionLoss.

Strategy: pack the weight as a 2nd column in `cls` so it automatically
survives every transform that filters labels (RandomPerspective, Mosaic
zero-area removal, etc.) without any per-transform overrides.  The collate_fn
unpacks them back into separate tensors before the batch hits the loss.

    get_labels   → cls shape (n, 2): col 0 = class_id, col 1 = weight_g
    all transforms operate on cls normally (filtering rows is automatic)
    Format       → cls becomes (n, 2) tensor  [or (0, 1) for empty images]
    collate_fn   → splits cls back into (total_n, 1) + weights (total_n,)

ShokuTrainer — extends DetectionTrainer to use ShokuDataset and
WeightDetectionModel.
"""

import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path

from .ultralytics.data.dataset import YOLODataset
from .ultralytics.models.yolo.detect import DetectionValidator
from .ultralytics.models.yolo.detect.train import DetectionTrainer
from .ultralytics.nn.tasks import WeightDetectionModel
from .ultralytics.utils import RANK, colorstr
from .ultralytics.utils.metrics import box_iou
from .ultralytics.utils.torch_utils import unwrap_model


class ShokuDataset(YOLODataset):
    """
    YOLODataset that reads gram weights from the 6th label column.

    Weights are packed as column 1 of `cls` so every existing transform
    (mosaic, perspective, flip, mixup …) propagates and filters them
    automatically.  The collate_fn splits them apart before the batch is
    passed to the loss.

    -1.0 is the sentinel for "no weight data"; the loss filters these out.
    """

    def get_labels(self) -> list[dict]:
        labels = super().get_labels()
        for lb in labels:
            im_path = Path(lb["im_file"])
            # YOLO convention: .../images/split/foo.jpg → .../labels/split/foo.txt
            # Use Path.parts for cross-platform compatibility (Windows backslash safe)
            parts_list = list(im_path.parts)
            for i, part in enumerate(parts_list):
                if part == "images":
                    parts_list[i] = "labels"
                    break
            lf = Path(*parts_list).with_suffix(".txt")
            n = len(lb["cls"])
            weights = np.full(n, -1.0, dtype=np.float32)
            if lf.exists():
                for i, line in enumerate(lf.read_text().splitlines()):
                    if i >= n:
                        break
                    parts = line.strip().split()
                    if len(parts) >= 6:
                        weights[i] = float(parts[5]) / 1000.0  # grams → kg
            # Pack weight into cls: (n, 1) → (n, 2)
            lb["cls"] = np.concatenate([lb["cls"], weights.reshape(-1, 1)], axis=1)
        return labels

    @staticmethod
    def collate_fn(batch: list[dict]) -> dict:
        # Format writes torch.zeros(0, 1) for background images (no labels).
        # All other images have cls shape (n, 2). Normalise to (0, 2) so
        # torch.cat succeeds across the batch.
        for b in batch:
            c = b.get("cls")
            if isinstance(c, torch.Tensor) and c.ndim == 2 and c.shape[1] == 1:
                b["cls"] = c[:, :0].new_zeros(0, 2)  # (0, 2)

        new_batch = YOLODataset.collate_fn(batch)

        # Unpack: cls is (total_n, 2) → class IDs + weights
        cls_ww = new_batch["cls"]                      # (total_n, 2)
        new_batch["cls"]     = cls_ww[:, :1]           # (total_n, 1)  class IDs
        new_batch["weights"] = cls_ww[:, 1].float()    # (total_n,)    kg
        return new_batch



class ShokuValidator(DetectionValidator):
    """
    DetectionValidator extended to track weight prediction MAE on the val set.

    For each image, predicted boxes are IoU-matched to GT boxes (threshold 0.5).
    The mean absolute error between matched predicted weights and GT weights is
    accumulated and reported as metrics/weight_mae(kg) in results.csv.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.weight_errors: list[float] = []

    def update_metrics(self, preds, batch):
        super().update_metrics(preds, batch)

        if "weights" not in batch:
            return

        batch_idx = batch["batch_idx"].long()
        gt_weights_flat = batch["weights"]  # (total_labels,)

        for si, pred in enumerate(preds):
            if pred["extra"].shape[0] == 0:
                continue

            # GT weights for this image, filter sentinel -1
            idx = batch_idx == si
            gt_w = gt_weights_flat[idx]       # (M,)
            valid = gt_w >= 0
            if not valid.any():
                continue

            pbatch = self._prepare_batch(si, batch)
            gt_boxes = pbatch["bboxes"]       # (M, 4) xyxy in letterboxed imgsz space
            pred_boxes = pred["bboxes"]       # (N, 4)
            if gt_boxes.shape[0] == 0:
                continue

            # IoU-match each GT box to its best prediction
            iou = box_iou(gt_boxes, pred_boxes)   # (M, N)
            best_iou, best_idx = iou.max(dim=1)   # (M,)
            matched = (best_iou >= 0.5) & valid

            if not matched.any():
                continue

            pred_w = F.softplus(pred["extra"][:, 0])          # (N,) → strictly positive
            matched_pred_w = pred_w[best_idx[matched]]
            matched_gt_w   = gt_w[matched].float().to(pred_w.device)

            self.weight_errors.append((matched_pred_w - matched_gt_w).abs().mean().item())

    def get_stats(self):
        stats = super().get_stats()
        stats["metrics/weight_mae(kg)"] = (
            sum(self.weight_errors) / len(self.weight_errors) if self.weight_errors else 0.0
        )
        self.weight_errors.clear()
        return stats


class ShokuTrainer(DetectionTrainer):
    """
    DetectionTrainer that uses ShokuDataset and WeightDetectionModel.

    Usage (via main.py):
        python src/shoku/main.py train --epochs 100 --batch 16 --device 0
    """

    def get_validator(self):
        self.loss_names = "box_loss", "cls_loss", "dfl_loss", "weight_loss"
        from copy import copy
        return ShokuValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks)

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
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
        if cfg and not isinstance(cfg, dict):
            from .ultralytics.nn.tasks import yaml_model_load
            cfg = yaml_model_load(cfg)
            cfg["scale"] = getattr(self.args, "model_scale", "n") or "n"
        model = WeightDetectionModel(
            cfg, nc=self.data["nc"], verbose=verbose and RANK == -1
        )
        if weights:
            model.load(weights)
        return model
