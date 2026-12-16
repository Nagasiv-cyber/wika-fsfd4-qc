# Cloud & Production Docker Web App (Hugging Face Spaces, Railway, Render, Docker)
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    PORT=7860 \
    WIKA_PHOTOS_DIR=/app/sample_photos \
    WIKA_OUTPUTS_DIR=/app/outputs/live_qc_logs

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    fonts-dejavu-core \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Non-root user UID 1000 (required by Hugging Face Spaces Docker)
RUN useradd -m -u 1000 appuser
WORKDIR /app

COPY requirements.docker.txt /app/requirements.docker.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements.docker.txt

COPY web_app.py seg_runtime.py guided_flow.py /app/
COPY checkpoints/wika_yolo11s_seg_v7/metrics.json checkpoints/wika_yolo11s_seg_v7/best_320_int8.onnx /app/checkpoints/wika_yolo11s_seg_v7/
COPY sample_photos/ /app/sample_photos/

RUN mkdir -p /app/outputs/live_qc_logs/guided_set_proofs /app/outputs/live_qc_logs/annotated_videos && \
    chown -R appuser:appuser /app

USER appuser
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=45s --retries=3 \
    CMD sh -c "curl -fsS http://127.0.0.1:${PORT:-7860}/api/health || exit 1"

CMD ["python", "web_app.py"]
