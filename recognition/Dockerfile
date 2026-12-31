# SignBridge Recognition Service (Render Web Service)
# Set Render Root Directory to: recognition
# Build context stays small (~35 MB) and skips dataset-source/ and node_modules/.

FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PYTHONIOENCODING=utf-8 \
    MPLCONFIGDIR=/tmp/matplotlib

# Required Linux shared libraries for OpenCV + MediaPipe (LiteRT/XNNPACK)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libegl1 \
    libgles2 \
    libxcb1 \
    libglib2.0-0 \
    libgomp1 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libstdc++6 \
    libportaudio2 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Copy only recognition code, models, and required runtime reference metadata
COPY api.py predict_sign.py extract_landmarks.py normalize_landmarks.py combine_landmarks.py ./
COPY models/ ./models/
COPY output/viewpoint_metadata.json ./output/viewpoint_metadata.json
COPY output/combined_landmarks/ ./output/combined_landmarks/
COPY output/dtw_baseline/evaluate_dtw.py ./output/dtw_baseline/evaluate_dtw.py
COPY output/dtw_diagnostics/run_diagnostics.py ./output/dtw_diagnostics/run_diagnostics.py

# Render provides $PORT dynamically; keep --workers 1 so models/NPZs aren't duplicated in RAM
CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
