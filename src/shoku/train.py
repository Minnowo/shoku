"""
train.py — Shoku training entry point

Trains WeightDetectionModel (YOLO26 backbone + weight regression head) on the
Shoku food dataset.  Weights from the 6th label column are loaded by
ShokuDataset and supervised with a Huber loss alongside standard detection.

Usage (from repo root, inside the Docker container):
    # CPU (slow, for smoke-testing the pipeline):
    python src/shoku/train.py --epochs 1 --batch 4 --device cpu

    # GPU:
    python src/shoku/train.py --epochs 100 --batch 16 --device 0

    # Resume from a checkpoint:
    python src/shoku/train.py --resume runs/shoku/train/weights/last.pt

    # Fine-tune from official YOLO26n weights (transfers backbone/neck):
    python src/shoku/train.py --pretrained yolo26n.pt
"""

import argparse
from pathlib import Path

from .dataset import ShokuTrainer

# ---------------------------------------------------------------------------
# Paths (relative to the repo root; change if your layout differs)
# ---------------------------------------------------------------------------
REPO_ROOT  = Path(__file__).parent.parent.parent          # /workspace
DATA_YAML  = REPO_ROOT / "data" / "yolo_dataset" / "data.yaml"
MODEL_YAML = Path(__file__).parent / "ultralytics" / "cfg" / "models" / "shoku" / "shoku.yaml"


def train(
    epochs: int = 100,
    batch: int = 16,
    imgsz: int = 640,
    device: str = "0",
    pretrained: str | None = None,
    resume: str | None = None,
    weight_loss: float = 1.0,
    project: str = "runs/shoku",
    name: str = "train",
    workers: int = 8,
):
    overrides = {
        "model":       str(MODEL_YAML),
        "data":        str(DATA_YAML),
        "epochs":      epochs,
        "batch":       batch,
        "imgsz":       imgsz,
        "device":      device,
        "workers":     workers,
        "weight_loss": weight_loss,   # gain for the Huber weight regression term
        "project":     project,
        "name":        name,
        # Standard YOLO26 hypers — tweak as needed:
        "lr0":         0.01,
        "lrf":         0.01,
        "momentum":    0.937,
        "weight_decay": 4e-5,
        "warmup_epochs": 3,
        "warmup_momentum": 0.8,
        "box":         7.5,
        "cls":         0.5,
        "dfl":         1.5,
        "mosaic":      1.0,
        "mixup":       0.0,
        "cutmix":      0.0,
        "degrees":     0.0,
        "translate":   0.1,
        "scale":       0.5,
        "shear":       0.0,
        "perspective": 0.0,
        "flipud":      0.0,
        "fliplr":      0.5,
        "hsv_h":       0.015,
        "hsv_s":       0.7,
        "hsv_v":       0.4,
        "copy_paste":  0.0,
        "close_mosaic": 10,   # disable mosaic for last N epochs
        "save":        True,
        "save_period": -1,    # save only best + last
        "plots":       True,
        "val":         True,
    }

    if resume:
        overrides["resume"] = resume

    # weight_loss is a Shoku-specific hyperparameter unknown to Ultralytics'
    # config validator. Pop it before construction and inject it afterward;
    # set_model_attributes() copies trainer.args onto model.args, so the loss
    # function will find it via getattr(model.args, "weight_loss", 1.0).
    weight_loss = overrides.pop("weight_loss", 1.0)
    trainer = ShokuTrainer(overrides=overrides)
    trainer.args.weight_loss = weight_loss

    if pretrained and not resume:
        trainer.args.pretrained = pretrained

    trainer.train()


def main():
    parser = argparse.ArgumentParser(description="Train Shoku weight-prediction model")
    parser.add_argument("--epochs",      type=int,   default=100)
    parser.add_argument("--batch",       type=int,   default=16)
    parser.add_argument("--imgsz",       type=int,   default=640)
    parser.add_argument("--device",      type=str,   default="0",
                        help="Device index (e.g. '0') or 'cpu'")
    parser.add_argument("--pretrained",  type=str,   default=None,
                        help="Path to yolo26n.pt for backbone transfer learning")
    parser.add_argument("--resume",      type=str,   default=None,
                        help="Resume training from this checkpoint (.pt file)")
    parser.add_argument("--weight-loss", type=float, default=1.0,
                        help="Gain applied to the Huber weight regression loss")
    parser.add_argument("--workers",     type=int,   default=8)
    parser.add_argument("--project",     type=str,   default="runs/shoku")
    parser.add_argument("--name",        type=str,   default="train")
    args = parser.parse_args()

    train(
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        pretrained=args.pretrained,
        resume=args.resume,
        weight_loss=args.weight_loss,
        project=args.project,
        name=args.name,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
