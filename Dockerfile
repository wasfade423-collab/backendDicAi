# Image légère pour Render (offre gratuite) : PyTorch CPU, 1 worker, utilisateur non-root.

FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && python -m venv /opt/venv

ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .

# PyTorch CPU d'abord : Render gratuit n'a pas de GPU, et la roue CUDA pèse plusieurs Go.
# On réinstalle ensuite la roue CPU au cas où pip aurait tiré la version CUDA depuis PyPI.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir --force-reinstall --no-deps torch --index-url https://download.pytorch.org/whl/cpu \
    && python -c "import torch; assert torch.version.cuda is None, torch.__version__" \
    && (pip freeze | grep -E '^(nvidia-|cuda-|triton==)' | cut -d= -f1 | xargs -r pip uninstall -y || true) \
    && python -c "import torch, sentence_transformers, chromadb, fitz, bs4, edge_tts, openai, fastapi; assert torch.version.cuda is None" \
    && rm -rf /root/.cache /tmp/*

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PORT=8000

WORKDIR /app

# Runtime minimal : certificats HTTPS, puis utilisateur non privilégié.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 dic

COPY --from=builder /opt/venv /opt/venv
COPY app ./app
COPY config ./config

RUN mkdir -p /app/chroma_data \
    && chown -R dic:dic /app

USER dic

EXPOSE 8000

# Render injecte PORT. Un seul worker : RAM limitée, APScheduler et limiteur cohérents.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
