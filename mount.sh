#!/bin/bash

#
# See the README.md for more information
#

# docker build -t shoku:cpu -f Dockerfile.cpu .

# docker build -t shoku:gpu -f Dockerfile.gpu .

# docker run -it \
#     --name shoku-dev-container \
#     --shm-size=2g \
#     --gpus all \
#     --cap-add=SYS_ADMIN \
#     -p 8888:8888 \
#     -v $(pwd):/mnt \
#     shoku:gpu bash

docker start -ia shoku-dev-container

