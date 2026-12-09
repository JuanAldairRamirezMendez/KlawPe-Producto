FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app:/app/backend \
    KLAWPE_ML_DEVICE=cpu

WORKDIR /app

# Contexto de build = raíz del repo (ver docker-compose.yml → context: ..)
COPY backend/requirements.txt ./backend/requirements.txt
COPY backend/ml/requirements-cpu.txt ./backend/ml/requirements-cpu.txt
RUN pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r backend/requirements.txt \
    -r backend/ml/requirements-cpu.txt

COPY backend/ ./backend/

EXPOSE 8000

CMD ["uvicorn", "backend.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
