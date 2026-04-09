#!/bin/bash

CHECKPOINT="runs/shoku/train/weights/last.pt"


echo "Starting fresh training run"

# python src/shoku/main.py train --epochs 1 --batch 16 --device cuda --workers 0

# just a test to make sure pipeline works.
python src/shoku/main.py train \
    --scale "n" \
    --epochs 1 \
    --batch 16 \
    --imgsz 640 \
    --device 0 \
    --workers 8

# real deal, need actual hardware or it's gonna take forever
# python src/shoku/main.py train \
#     --scale "l" \
#     --epochs 100 \
#     --batch 4 \
#     --imgsz 640 \
#     --device 0 \
#     --workers 8

