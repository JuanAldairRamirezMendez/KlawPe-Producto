import logging
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

# Importar los routers después de configurar logging para capturar sus logs.
from backend.api.routers import forecast, obras  # noqa: E402

app = FastAPI(title="Vaciado Andino API", version="1.0.0")

_default_origins = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8443"
_origins = [
    o.strip()
    for o in os.getenv("CORS_ORIGINS", _default_origins).split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(forecast.router, prefix="/api")
app.include_router(obras.router, prefix="/api")


@app.get("/health", tags=["system"])
async def health() -> dict:
    """Healthcheck para Docker/compose."""
    return {"status": "ok"}


@app.get("/", tags=["system"])
async def root() -> dict:
    return {"service": "Vaciado Andino API", "docs": "/docs", "health": "/health"}
