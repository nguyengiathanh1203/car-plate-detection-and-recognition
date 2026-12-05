FROM python:3.12-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user

ENV HOME=/home/user \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    YOLO_AUTOINSTALL=false \
    YOLO_CONFIG_DIR=/tmp/Ultralytics

WORKDIR /app

COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple \
    -r backend/requirements.txt

COPY --chown=user:user backend backend
COPY --chown=user:user frontend frontend
RUN python -c "from pathlib import Path; paths = [Path('/app/backend/models') / name for name in ['plate_detector.pt', 'character_detector.pt', 'resnet_training/best_model.pth']]; missing = [str(p) for p in paths if not p.is_file() or p.stat().st_size <= 1024]; assert not missing, 'Missing model or Git LFS pointer: ' + ', '.join(missing)"
RUN mkdir -p /app/.runtime && chown -R user:user /app

USER user
EXPOSE 7860

CMD ["sh", "-c", "exec python -m uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1 --proxy-headers"]
