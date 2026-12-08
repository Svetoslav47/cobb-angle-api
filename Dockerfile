# syntax=docker/dockerfile:1
# Self-hosted Cobb-angle service. CPU only, no torch.
#   docker build -t cobb-angle-api .
#   docker run --rm -p 8000:8000 cobb-angle-api
# Building on an Apple Silicon Mac for an x86-64 server: add --platform linux/amd64
# (do not benchmark that image on the Mac; emulated inference is very slow).
FROM python:3.11-slim

# Paths of the five ONNX models inside the build context. The crop framing
# calibrated for the centreline model ships inside the package
# (spinecobb/crop_framing.json) and matches weights/centerline.onnx.
# The photo corner model is used only for colour photos of a film; the alt and
# upstream corner models are the extra committee members.
ARG MODEL_PATH=weights/landmark.onnx
ARG PHOTO_MODEL_PATH=weights/landmark_photo.onnx
ARG ALT_MODEL_PATH=weights/landmark_alt.onnx
ARG UPSTREAM_MODEL_PATH=weights/landmark_upstream.onnx
ARG CENTERLINE_MODEL_PATH=weights/centerline.onnx

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    SPINECOBB_WEIGHTS=/app/weights/landmark.onnx \
    SPINECOBB_PHOTO_WEIGHTS=/app/weights/landmark_photo.onnx \
    SPINECOBB_CENTERLINE_WEIGHTS=/app/weights/centerline.onnx \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    SPINECOBB_THREADS=2 \
    SPINECOBB_MAX_CONCURRENCY=1 \
    SPINECOBB_RECTIFY=1 \
    SPINECOBB_PHOTO_GATE=1 \
    SPINECOBB_COMMITTEE=1 \
    SPINECOBB_SEVERE_RULE=1 \
    SPINECOBB_COMMITTEE_WEIGHTS=/app/weights/landmark_alt.onnx,/app/weights/landmark_upstream.onnx \
    SPINECOBB_COMMITTEE_PHOTO_WEIGHTS=/app/weights/landmark_alt.onnx,/app/weights/landmark.onnx \
    SPINECOBB_LOG_LEVEL=INFO

# libgomp1: OpenMP runtime used by onnxruntime / opencv wheels on slim images.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

RUN useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin app

COPY spinecobb/ ./spinecobb/
COPY api/ ./api/
COPY ${MODEL_PATH} /app/weights/landmark.onnx
COPY ${PHOTO_MODEL_PATH} /app/weights/landmark_photo.onnx
COPY ${ALT_MODEL_PATH} /app/weights/landmark_alt.onnx
COPY ${UPSTREAM_MODEL_PATH} /app/weights/landmark_upstream.onnx
COPY ${CENTERLINE_MODEL_PATH} /app/weights/centerline.onnx

# Byte-compile now so a read-only root filesystem works without __pycache__ writes.
RUN python -m compileall -q spinecobb api \
 && chown -R root:root /app && chmod -R a+rX /app

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD ["python", "-c", "import json,sys,urllib.request as u; r=json.load(u.urlopen('http://127.0.0.1:8000/api/health', timeout=4)); sys.exit(0 if r.get('model_loaded') else 1)"]

# One worker: the models are loaded once and requests are serialised inside the app.
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--proxy-headers", "--no-server-header"]
