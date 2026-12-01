FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# Keep the image CPU-only. Capture and optional pretrained weights stay on the host.
RUN python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml ./
COPY remoteplay ./remoteplay
COPY tests ./tests
RUN python -m pip install "numpy==1.26.4" "pytest==8.3.5" . \
    && python -m pip check

WORKDIR /work
CMD ["remoteplay", "--help"]
