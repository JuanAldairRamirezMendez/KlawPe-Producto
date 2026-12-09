"""Contratos de datos, validación de timestamps y carga de grillas estáticas."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
from typing import Protocol, Sequence, runtime_checkable
from zoneinfo import ZoneInfo

import numpy as np

CHANNELS = ("RH", "T", "U", "V")
GFS_SHAPE = (17, 13)
WRF_SHAPE = (70, 35)
LIMA_TZ = ZoneInfo("America/Lima")
_UTC_COMPACT_RE = re.compile(r"^\d{10}$")


@runtime_checkable
class WeatherPredictor(Protocol):
    """Protocolo unificado que debe cumplir todo adaptador de modelo en inferencia."""

    past_hours: int

    def predict(
        self,
        x: np.ndarray,
        times: Sequence[str] | np.ndarray,
        *,
        terrain_features: np.ndarray | None = None,
        strict: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Recibe GFS físico (H, 17, 13, 4) y retorna (Y_3km (H', 70, 35, 4), times_utc)."""
        ...


def resolve_timezone(tz_name: str | None) -> timezone | ZoneInfo:
    """Resuelve nombres de zona horaria comunes sin depender de heurísticas implícitas."""
    if tz_name is None:
        raise ValueError("Zona horaria explícita requerida para timestamps sin offset")
    key = tz_name.strip()
    upper = key.upper()
    if upper in {"UTC", "GMT", "Z"}:
        return timezone.utc
    if upper in {"AMERICA/LIMA", "PET", "UTC-5", "UTC-05:00", "-05:00"}:
        return LIMA_TZ
    return ZoneInfo(key)


def parse_timestamp(value: str | datetime, *, naive_tz: str | None = None) -> datetime:
    """Convierte YYYYMMDDHH (UTC) o ISO-8601 explícito a datetime en UTC."""
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=resolve_timezone(naive_tz)).astimezone(timezone.utc)
        return value.astimezone(timezone.utc)

    raw = str(value).strip()
    if not raw:
        raise ValueError("Timestamp vacío")
    if _UTC_COMPACT_RE.match(raw):
        return datetime.strptime(raw, "%Y%m%d%H").replace(tzinfo=timezone.utc)

    iso_candidate = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    try:
        dt = datetime.fromisoformat(iso_candidate)
    except ValueError as exc:
        raise ValueError(f"Formato de timestamp inválido: {raw!r}") from exc

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=resolve_timezone(naive_tz))
    return dt.astimezone(timezone.utc)


def parse_times(
    times: Sequence[str | datetime] | np.ndarray,
    *,
    naive_tz: str | None = None,
) -> list[datetime]:
    """Parsea secuencia de timestamps verificando orden estrictamente creciente y unicidad."""
    seq = list(times)
    if not seq:
        raise ValueError("La lista de timestamps está vacía")
    parsed = [parse_timestamp(item, naive_tz=naive_tz) for item in seq]
    if any(prev >= curr for prev, curr in zip(parsed, parsed[1:])):
        raise ValueError("Timestamps duplicados o desordenados; deben ser estrictamente crecientes")
    return parsed


def format_utc_compact(dt: datetime) -> str:
    """Formatea un datetime a YYYYMMDDHH en UTC."""
    if dt.tzinfo is None:
        raise ValueError("Se requiere datetime con tzinfo para formatear en UTC")
    return dt.astimezone(timezone.utc).strftime("%Y%m%d%H")


def load_static(path: str | Path) -> dict[str, np.ndarray]:
    """Carga y valida static.npz oficial (grillas GFS 17x13, WRF 70x35 y DEM)."""
    static_path = Path(path)
    if not static_path.is_file():
        raise FileNotFoundError(f"No existe static.npz en '{static_path}'")

    with np.load(static_path, allow_pickle=False) as f:
        required = ("gfs_lats", "gfs_lons", "wrf_lats", "wrf_lons", "dem")
        missing = [k for k in required if k not in f]
        if missing:
            raise ValueError(f"Faltan claves en static.npz: {missing}")
        static = {k: f[k].astype(np.float32) for k in required}

    expected = [
        ("gfs_lats", GFS_SHAPE[0], -1),  # fila 0 = norte
        ("gfs_lons", GFS_SHAPE[1], 1),   # col 0 = oeste
        ("wrf_lats", WRF_SHAPE[0], 1),   # fila 0 = sur
        ("wrf_lons", WRF_SHAPE[1], 1),   # col 0 = oeste
    ]
    for key, length, sign in expected:
        arr = static[key]
        if arr.shape != (length,) or not np.isfinite(arr).all():
            raise ValueError(f"Grilla estática inválida en '{key}': forma {arr.shape}")
        diffs = np.diff(arr)
        if not (diffs * sign > 0).all():
            raise ValueError(f"Orientación inválida en '{key}' de static.npz")

    dem = static["dem"]
    if dem.shape != WRF_SHAPE or not np.isfinite(dem).all() or float(dem.std()) <= 0.0:
        raise ValueError(f"DEM inválido en static.npz: forma {dem.shape}")
    return static
