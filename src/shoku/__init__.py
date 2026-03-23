

import torch

from .ultralytics import YOLO

def main(args: list[str]):

    print(f"Ultralytics version: {ultralytics.__version__}")

    print("PyTorch version:", torch.__version__)
    print("Available devices:")
    print("  CPU:", torch.device("cpu"))

    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    else:
        print("  No CUDA-enabled GPUs available")
    
    # Create a dummy model to check it runs
    model = YOLO("yolov8n.pt")
    print("YOLO model loaded successfully!")


