# syntax=docker/dockerfile:1
# BacheScan: servidor FastAPI + interfaz web + modelos.
#   CPU (por defecto; es la que usa el Space de Hugging Face) o GPU NVIDIA con --build-arg TORCH_INDEX=cu126
#   (docker-compose.gpu.yml). Si models/ no trae los pesos, se descargan al construir desde el repositorio de modelos
#   de Hugging Face indicado en BACHESCAN_MODELS_REPO (en un Space: variable del Space con ese nombre).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib \
    HF_HOME=/tmp/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# PyTorch va aparte: el índice decide si se instala la versión de CPU o la de CUDA
ARG TORCH_INDEX=cpu
RUN pip install --index-url https://download.pytorch.org/whl/${TORCH_INDEX} torch==2.12.1 torchvision==0.27.1

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# Pesos: si ya están en models/ no se descarga nada. Para un repositorio de modelos privado, el token se pasa como
# secreto de construcción HF_TOKEN (no queda en la imagen).
ARG BACHESCAN_MODELS_REPO="VictorZA/bachescan-modelos"
RUN --mount=type=secret,id=HF_TOKEN,mode=0444,required=false \
    HF_TOKEN="$(cat /run/secrets/HF_TOKEN 2>/dev/null || true)" \
    python scripts/descargar_modelos.py --repo "${BACHESCAN_MODELS_REPO}"

# Usuario sin privilegios (uid 1000, el que usan los Spaces); solo data/ necesita escritura
RUN useradd --create-home --uid 1000 bachescan && mkdir -p data && chown -R bachescan:bachescan data
USER bachescan

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=90s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/models', timeout=4)"
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
