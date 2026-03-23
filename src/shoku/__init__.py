

from .ultralytics import YOLO

def main(args: list[str]):

    print(f"Ultralytics version: {ultralytics.__version__}")
    
    # Optional: create a dummy model to check it runs
    model = YOLO("yolov8n.pt")  # Replace with a small pretrained model
    print("YOLO model loaded successfully!")





