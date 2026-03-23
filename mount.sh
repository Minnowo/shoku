#!/bin/bash

# need to run this first:
# docker build -t shoku .

docker run -it \
    --name shoku-dev-container \
    --shm-size=2g \
    --gpus all \
    --cap-add=SYS_ADMIN \
    -p 8888:8888 \
    -v $(pwd):/mnt \
    shoku bash

