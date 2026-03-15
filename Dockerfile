# ── Stage 1: builder — install heavy deps into a prefix ──────────────────────
FROM python:3.11-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc g++ && \
    rm -rf /var/lib/apt/lists/*

# CPU-only torch (saves ~1 GB vs the default CUDA wheel)
RUN pip install --no-cache-dir --prefix=/install \
        torch==2.3.1 torchvision==0.18.1 \
        --index-url https://download.pytorch.org/whl/cpu

# All other runtime deps
RUN pip install --no-cache-dir --prefix=/install \
        fastapi==0.111.0 \
        "uvicorn[standard]==0.30.1" \
        python-multipart \
        numpy \
        opencv-python-headless \
        Pillow \
        matplotlib \
        sahi \
        ultralytics \
        segmentation-models-pytorch \
        scikit-image

# ── Stage 2: runtime — copy only what we need ────────────────────────────────
FROM python:3.11-slim

# Minimal system libs required by OpenCV & Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libgomp1 && \
    rm -rf /var/lib/apt/lists/*

COPY --from=builder /install /usr/local

WORKDIR /app
COPY main.py /app/

ENV DEVICE=cpu \
    YOLO_MODEL_PATH=/app/satellite_object_detection_ver2.pt \
    SEG_MODEL_PATH=/app/openearth_final.pth \
    PYTHONUNBUFFERED=1

EXPOSE 8000

COPY models/satellite_object_detection_ver2.pt /app/
COPY models/openearth_final.pth /app/

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]