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
from pathlib import Path

from .ultralytics.data.dataset import YOLODataset
from .ultralytics.models.yolo.detect.train import DetectionTrainer
from .ultralytics.nn.tasks import WeightDetectionModel
from .ultralytics.utils import RANK, colorstr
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
        new_batch["weights"] = cls_ww[:, 1].float()    # (total_n,)    grams
        return new_batch


class ShokuTrainer(DetectionTrainer):
    """
    DetectionTrainer that uses ShokuDataset and WeightDetectionModel.

    Usage (via main.py):
        python src/shoku/main.py train --epochs 100 --batch 16 --device 0
    """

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
        model = WeightDetectionModel(
            cfg, nc=self.data["nc"], verbose=verbose and RANK == -1
        )
        if weights:
            model.load(weights)
        return model
