from pathlib import Path

import torch

from .ultralytics.nn.tasks import WeightDetectionModel

# Number of food classes used for the smoke test
_NC = 5
# Batch size and image resolution for the smoke test
_BATCH = 2
_IMG_SIZE = 640


def main(args: list[str]):
    print("PyTorch version:", torch.__version__)
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    else:
        print("  No CUDA-enabled GPUs available - running on CPU")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------------ #
    # Build WeightDetectionModel from the shoku YAML (YOLO26 backbone)   #
    # ------------------------------------------------------------------ #
    yaml_path = Path(__file__).parent / "ultralytics" / "cfg" / "models" / "shoku" / "shoku.yaml"
    print(f"\nBuilding WeightDetectionModel (nc={_NC}) from:\n  {yaml_path}")

    model = WeightDetectionModel(cfg=str(yaml_path), nc=_NC, verbose=False)
    model.to(device).eval()

    # ------------------------------------------------------------------ #
    # Smoke test: push random data through the model                      #
    # ------------------------------------------------------------------ #
    x = torch.randn(_BATCH, 3, _IMG_SIZE, _IMG_SIZE, device=device)
    print(f"\nInput:  shape={tuple(x.shape)}")

    with torch.no_grad():
        y, _preds = model(x)

    # YOLO26 runs end2end=True by default: postprocess() selects the top
    # max_det=300 anchors and returns a compact tensor.
    #
    # y shape: (batch, max_det, 7)
    #   [0:4]  = bounding box (x1, y1, x2, y2) in pixel coords
    #   [4]    = class confidence score
    #   [5]    = class id
    #   [6]    = predicted food weight in grams (softplus → always > 0)
    max_det = y.shape[1]
    print(f"Output: shape={tuple(y.shape)}")
    print(f"  Breakdown per detection: 4 box + 1 conf + 1 cls_id + 1 weight = 7 columns, {max_det} candidates")

    boxes   = y[:, :, :4]   # (batch, max_det, 4)
    conf    = y[:, :, 4]    # (batch, max_det)
    cls_id  = y[:, :, 5]    # (batch, max_det)
    weights = y[:, :, 6]    # (batch, max_det)

    print(f"\nBox coords - min={boxes.min():.1f}  max={boxes.max():.1f}")
    print(f"Confidence   - min={conf.min():.4f}  max={conf.max():.4f}")
    print(f"Class ids    - unique values: {cls_id.unique().tolist()}")
    print(f"Weight (g)   - min={weights.min():.2f}  max={weights.max():.2f}  mean={weights.mean():.2f}")

    assert y.shape == (_BATCH, max_det, 7), f"Unexpected output shape: {y.shape}"
    assert weights.min() > 0, "Weight predictions must be positive (softplus output)"

    print("\nAll checks passed.")
