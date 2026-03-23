
FROM pytorch/pytorch:2.2.0-cuda11.8-cudnn8-runtime

ARG USERNAME=appuser
ARG UID=1000
ARG GID=1000

# Avoid interactive prompts
ENV DEBIAN_FRONTEND=noninteractive

# Install required system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

RUN groupadd -g "$GID" "$USERNAME" && \
    useradd -m -u "$UID" -g "$GID" -s /bin/bash "$USERNAME"

WORKDIR /mnt

RUN chown -R $USERNAME:$USERNAME /mnt

USER $USERNAME

# if you need root just use
# docker exec -it --user root <container> bash

CMD ["bash"]

