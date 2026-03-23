

## Development

Build the Docker containers:
```bash
docker build -t shoku:cpu -f Dockerfile.cpu .
docker build -t shoku:gpu -f Dockerfile.gpu .
```

Create the dev image:
```bash
docker run -it \
    --name shoku-dev-container \
    --shm-size=2g \
    --gpus all \
    --cap-add=SYS_ADMIN \
    -p 8888:8888 \
    -v $(pwd):/mnt \
    shoku:gpu bash
```

Install Python deps:
```bash
pip install -e .
```

Run the app:
```bash
python src/shoku/main.py
```


