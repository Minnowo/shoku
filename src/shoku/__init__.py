import argparse
from pathlib import Path

import torch

from .ultralytics.nn.tasks import WeightDetectionModel

_NC      = 12   # number of food classes in data.yaml
_BATCH   = 2
_IMG_SIZE = 640

REPO_ROOT  = Path(__file__).parent.parent.parent
DATA_YAML  = REPO_ROOT / "data" / "yolo_dataset" / "data.yaml"
MODEL_YAML = Path(__file__).parent / "ultralytics" / "cfg" / "models" / "shoku" / "shoku.yaml"


# ---------------------------------------------------------------------------
# Smoke test — model forward pass with random data
# ---------------------------------------------------------------------------

def run_smoke_test(device: torch.device) -> None:
    print(f"\n{'='*60}")
    print("SMOKE TEST — WeightDetectionModel forward pass")
    print(f"{'='*60}")

    print(f"Building WeightDetectionModel (nc={_NC}) from:\n  {MODEL_YAML}")
    model = WeightDetectionModel(cfg=str(MODEL_YAML), nc=_NC, verbose=False)
    model.to(device).eval()

    x = torch.randn(_BATCH, 3, _IMG_SIZE, _IMG_SIZE, device=device)
    print(f"\nInput  shape: {tuple(x.shape)}")

    with torch.no_grad():
        y, _preds = model(x)

    # YOLO26 end2end=True: postprocess selects top max_det anchors.
    # y shape: (batch, max_det, 7)
    #   [:, :, 0:4] = box (x1 y1 x2 y2)
    #   [:, :,   4] = class confidence
    #   [:, :,   5] = class id
    #   [:, :,   6] = weight in grams (softplus → always > 0)
    max_det = y.shape[1]
    print(f"Output shape: {tuple(y.shape)}  "
          f"(batch={_BATCH}, max_det={max_det}, cols=4+1+1+1)")

    boxes   = y[:, :, :4]
    conf    = y[:, :,  4]
    cls_id  = y[:, :,  5]
    weights = y[:, :,  6]

    print(f"\n  boxes   min={boxes.min():.1f}  max={boxes.max():.1f}")
    print(f"  conf    min={conf.min():.4f}  max={conf.max():.4f}")
    print(f"  cls_id  unique={cls_id.unique().tolist()}")
    print(f"  weight  min={weights.min():.2f}  max={weights.max():.2f}  mean={weights.mean():.2f}")

    assert y.shape == (_BATCH, max_det, 7), f"Bad output shape: {y.shape}"
    assert weights.min() > 0, "Weight predictions must be positive (softplus)"

    print("\n[PASS] Smoke test")


# ---------------------------------------------------------------------------
# Data loader test — ShokuDataset + batch["weights"]
# ---------------------------------------------------------------------------

def run_data_test(batch_size: int = 4, workers: int = 0) -> None:
    print(f"\n{'='*60}")
    print("DATA TEST — ShokuDataset batch loading")
    print(f"{'='*60}")

    from .dataset import ShokuDataset
    from torch.utils.data import DataLoader

    if not DATA_YAML.exists():
        print(f"[SKIP] data.yaml not found at {DATA_YAML}")
        return

    import yaml
    with open(DATA_YAML) as f:
        data_cfg = yaml.safe_load(f)

    # Resolve dataset root relative to data.yaml's own directory so it works
    # regardless of what absolute path is written in the "path" field.
    dataset_root = DATA_YAML.parent
    train_img_dir = dataset_root / data_cfg.get("train", "images/train")

    if not train_img_dir.exists():
        print(f"[SKIP] train image dir not found: {train_img_dir}")
        return

    # Minimal hyp namespace required by YOLODataset/build_transforms
    from .ultralytics.utils import IterableSimpleNamespace
    hyp = IterableSimpleNamespace(
        mosaic=0.0, mixup=0.0, cutmix=0.0, copy_paste=0.0,
        copy_paste_mode="flip",
        degrees=0.0, translate=0.1, scale=0.5, shear=0.0,
        perspective=0.0, flipud=0.0, fliplr=0.5,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        mask_ratio=4, overlap_mask=True, bgr=0.0,
    )

    print(f"Loading train split from: {train_img_dir}")
    ds = ShokuDataset(
        img_path=str(train_img_dir),
        imgsz=_IMG_SIZE,
        batch_size=batch_size,
        augment=False,          # no mosaic during data test
        hyp=hyp,
        rect=False,
        cache=False,
        single_cls=False,
        stride=32,
        pad=0.5,
        prefix="data-test: ",
        task="detect",
        classes=None,
        data=data_cfg,
        fraction=1.0,
    )

    print(f"Dataset size: {len(ds)} images")

    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        collate_fn=ShokuDataset.collate_fn,
    )

    batch = next(iter(loader))

    print(f"\nBatch keys:      {sorted(batch.keys())}")
    print(f"  img            {tuple(batch['img'].shape)}  dtype={batch['img'].dtype}")
    print(f"  cls            {tuple(batch['cls'].shape)}  dtype={batch['cls'].dtype}")
    print(f"  bboxes         {tuple(batch['bboxes'].shape)}")
    print(f"  batch_idx      {tuple(batch['batch_idx'].shape)}")

    if "weights" in batch:
        w = batch["weights"]
        n_valid   = (w >= 0).sum().item()
        n_sentinel = (w < 0).sum().item()
        print(f"  weights        {tuple(w.shape)}  dtype={w.dtype}")
        print(f"    valid (≥0):  {n_valid}   sentinel (<0): {n_sentinel}")
        print(f"    min={w[w>=0].min():.1f}g  max={w[w>=0].max():.1f}g  "
              f"mean={w[w>=0].mean():.1f}g" if n_valid else "    (no valid weights)")
        assert w.dtype == torch.float32, f"weights dtype should be float32, got {w.dtype}"
        assert len(w) == len(batch["cls"]), "weights length must match cls length"
        print("\n[PASS] Data loader test")
    else:
        print("\n[WARN] 'weights' key missing from batch — check ShokuDataset.get_labels()")


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

# Class names matching data.yaml
_CLASS_NAMES = [
    "salmon", "peanut butter", "banana", "milk", "apple",
    "blackberries", "kiwi", "chicken", "rice", "broccoli", "onion", "egg",
]


def run_infer(
    checkpoint: str,
    image_path: str,
    conf_thresh: float = 0.25,
    imgsz: int = 640,
    device_str: str = "cpu",
    save: str | None = None,
) -> None:
    import cv2
    import numpy as np
    from .ultralytics.nn.tasks import load_checkpoint
    from .ultralytics.data.augment import LetterBox

    device = torch.device(device_str if device_str == "cpu" else f"cuda:{device_str}")

    # Load model
    print(f"Loading checkpoint: {checkpoint}")
    model, _ = load_checkpoint(checkpoint, device=device, fuse=True)
    model.eval()
    print(f"Model loaded ({sum(p.numel() for p in model.parameters()):,} params)\n")

    # Load and preprocess image
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    orig_h, orig_w = img_bgr.shape[:2]

    lb = LetterBox(new_shape=(imgsz, imgsz), auto=False)
    img_lb = lb(image=img_bgr)               # still BGR, uint8, (imgsz, imgsz, 3)
    lb_h, lb_w = img_lb.shape[:2]

    img_rgb = img_lb[:, :, ::-1].copy()      # BGR → RGB
    tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
    tensor = tensor.unsqueeze(0).to(device)  # (1, 3, H, W)

    # Run model
    with torch.no_grad():
        out, _ = model(tensor)               # (1, max_det, 7)

    dets = out[0]  # (max_det, 7): x1 y1 x2 y2 conf cls weight

    # Filter by confidence
    mask = dets[:, 4] >= conf_thresh
    dets = dets[mask]

    if len(dets) == 0:
        print(f"No detections above conf={conf_thresh}")
        return

    # Scale boxes from letterboxed space back to original image size
    # LetterBox pads symmetrically; recover the scale and padding offsets
    scale = min(lb_w / orig_w, lb_h / orig_h)
    pad_x = (lb_w - orig_w * scale) / 2
    pad_y = (lb_h - orig_h * scale) / 2

    boxes  = dets[:, :4].cpu().numpy()
    confs  = dets[:, 4].cpu().numpy()
    cls_ids = dets[:, 5].cpu().numpy().astype(int)
    weights = dets[:, 6].cpu().numpy()

    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / scale
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / scale
    boxes = boxes.clip(0)
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, orig_w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, orig_h)

    # Print results
    print(f"{'#':<4} {'class':<16} {'conf':>6} {'weight_kg':>10}  box (x1 y1 x2 y2)")
    print("-" * 70)
    for i, (box, conf, cls_id, wg) in enumerate(zip(boxes, confs, cls_ids, weights)):
        name = _CLASS_NAMES[cls_id] if cls_id < len(_CLASS_NAMES) else str(cls_id)
        x1, y1, x2, y2 = box.round().astype(int)
        print(f"{i:<4} {name:<16} {conf:>6.3f} {wg:>9.3f}kg  [{x1} {y1} {x2} {y2}]")

    # Optionally save annotated image
    if save:
        ann = img_bgr.copy()
        for box, conf, cls_id, wg in zip(boxes, confs, cls_ids, weights):
            x1, y1, x2, y2 = box.round().astype(int)
            name = _CLASS_NAMES[cls_id] if cls_id < len(_CLASS_NAMES) else str(cls_id)
            cv2.rectangle(ann, (x1, y1), (x2, y2), (0, 200, 0), 2)
            label = f"{name} {conf:.2f} {wg:.3f}kg"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(ann, (x1, y1 - th - 6), (x1 + tw + 2, y1), (0, 200, 0), -1)
            cv2.putText(ann, label, (x1 + 1, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(save, ann)
        print(f"\nAnnotated image saved to: {save}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description="Shoku — run diagnostics, training, or inference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  python src/shoku/main.py                          # run all diagnostics\n"
            "  python src/shoku/main.py smoke                    # model forward-pass only\n"
            "  python src/shoku/main.py data                     # dataloader only\n"
            "  python src/shoku/main.py train --epochs 3 --batch 4 --device cpu\n"
            "  python src/shoku/main.py train --epochs 100 --device 0\n"
            "  python src/shoku/main.py infer --checkpoint runs/shoku/train/weights/best.pt --image food.jpg\n"
            "  python src/shoku/main.py infer --checkpoint best.pt --image food.jpg --save out.jpg\n"
        ),
    )
    parser.add_argument(
        "cmd",
        nargs="?",
        choices=["smoke", "data", "all", "train", "infer"],
        default="all",
        help="Command to run (default: all)",
    )
    # Diagnostic options
    parser.add_argument("--batch",   type=int, default=4,  help="Batch size (diagnostics default: 4)")
    parser.add_argument("--workers", type=int, default=0,  help="DataLoader workers (default: 0)")
    # Training options (only used when cmd=train)
    parser.add_argument("--epochs",      type=int,   default=100)
    parser.add_argument("--imgsz",       type=int,   default=640)
    parser.add_argument("--device",      type=str,   default="0")
    parser.add_argument("--pretrained",  type=str,   default=None)
    parser.add_argument("--resume",      type=str,   default=None)
    parser.add_argument("--weight-loss", type=float, default=1.0)
    parser.add_argument("--scale",       type=str,   default="n",
                        choices=["n", "s", "m", "l", "x"],
                        help="Model scale: n=nano s=small m=medium l=large x=xlarge (default: n)")
    parser.add_argument("--project",     type=str,   default="runs/shoku")
    parser.add_argument("--name",        type=str,   default="train")
    # Inference options (only used when cmd=infer)
    parser.add_argument("--checkpoint", type=str,   default=None, help="Path to .pt checkpoint")
    parser.add_argument("--image",      type=str,   default=None, help="Path to input image")
    parser.add_argument("--conf",       type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    parser.add_argument("--save",       type=str,   default=None, help="Save annotated image to this path")
    parsed = parser.parse_args(args)

    if parsed.cmd == "train":
        from .train import train
        train(
            epochs=parsed.epochs,
            batch=parsed.batch,
            imgsz=parsed.imgsz,
            device=parsed.device,
            pretrained=parsed.pretrained,
            resume=parsed.resume,
            weight_loss=parsed.weight_loss,
            model_scale=parsed.scale,
            project=parsed.project,
            name=parsed.name,
            workers=parsed.workers,
        )
        return 0

    if parsed.cmd == "infer":
        if not parsed.checkpoint:
            parser.error("--checkpoint is required for infer")
        if not parsed.image:
            parser.error("--image is required for infer")
        run_infer(
            checkpoint=parsed.checkpoint,
            image_path=parsed.image,
            conf_thresh=parsed.conf,
            imgsz=parsed.imgsz,
            device_str=parsed.device,
            save=parsed.save,
        )
        return 0

    print("PyTorch version:", torch.__version__)
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    else:
        print("  No CUDA-enabled GPUs — running on CPU")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if parsed.cmd in {"smoke", "all"}:
        run_smoke_test(device)
    if parsed.cmd in {"data", "all"}:
        run_data_test(batch_size=parsed.batch, workers=parsed.workers)

    return 0
