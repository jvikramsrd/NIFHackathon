# CPU image of the web app. Build:  docker build -t geo-intel .
# Run:  docker run -p 7860:7860 -v "$PWD/checkpoints:/app/checkpoints:ro" geo-intel
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libexpat1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-deploy.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements-deploy.txt "gradio==5.49.1"

COPY app.py config.py models.py ./
COPY data/__init__.py data/dataset.py ./data/
COPY deploy ./deploy
COPY inference ./inference
COPY utils ./utils

# config.py creates its working folders at import time, so they must be writable.
RUN useradd --create-home app \
 && mkdir -p checkpoints logs outputs dataset \
 && chown -R app /app
USER app

ENV GRADIO_SERVER_NAME=0.0.0.0 GRADIO_SERVER_PORT=7860
EXPOSE 7860
CMD ["python", "app.py"]
