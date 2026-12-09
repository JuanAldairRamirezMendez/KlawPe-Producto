"""Fixtures sintéticos claramente identificados para pruebas unitarias y de integración.

Ningún fixture usa datos reales de Kaggle ni pesos definitivos de producción.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

import numpy as np
import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[2]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))


@pytest.fixture
def synthetic_static() -> dict[str, np.ndarray]:
    """Grillas sintéticas con las dimensiones y orientaciones oficiales (17x13 -> 70x35)."""
    dem = np.linspace(150.0, 5400.0, 70 * 35, dtype=np.float32).reshape(70, 35)
    return {
        "gfs_lats": np.linspace(-7.25, -11.25, 17, dtype=np.float32),     # Norte -> Sur
        "gfs_lons": np.linspace(-79.0, -76.0, 13, dtype=np.float32),      # Oeste -> Este
        "wrf_lats": np.linspace(-10.2642, -8.4031, 70, dtype=np.float32), # Sur -> Norte
        "wrf_lons": np.linspace(-78.0330, -77.1036, 35, dtype=np.float32),# Oeste -> Este
        "dem": dem,
    }


def make_synthetic_gfs_grid(
    static: dict[str, np.ndarray],
    *,
    n_hours: int = 74,
    start_utc: datetime = datetime(2026, 12, 7, 3, 0, tzinfo=timezone.utc),
    forecast_start_utc: datetime | None = datetime(2026, 12, 7, 5, 0, tzinfo=timezone.utc),
    forecast_hours: int | None = 72,
    flip_lat: bool = False,
    flip_lng: bool = False,
) -> dict:
    """Genera un diccionario gfs_grid sintético compatible con el contrato P2."""
    times = [(start_utc + timedelta(hours=i)).strftime("%Y%m%d%H") for i in range(n_hours)]
    lats = static["gfs_lats"].copy()
    lons = static["gfs_lons"].copy()

    t = np.full((n_hours, 17, 13), 10.0, dtype=np.float32)
    rh = np.full((n_hours, 17, 13), 72.0, dtype=np.float32)
    u = np.full((n_hours, 17, 13), 3.0, dtype=np.float32)
    v = np.full((n_hours, 17, 13), 4.0, dtype=np.float32)

    # Gradiente norte-sur / oeste-este para verificar orientación espacial en tests.
    lat_grad = np.linspace(0.0, 5.0, 17, dtype=np.float32)[None, :, None]
    lon_grad = np.linspace(0.0, 2.0, 13, dtype=np.float32)[None, None, :]
    t = t + lat_grad + lon_grad

    if flip_lat:
        lats = lats[::-1].copy()
        t = t[:, ::-1, :].copy()
        rh = rh[:, ::-1, :].copy()
        u = u[:, ::-1, :].copy()
        v = v[:, ::-1, :].copy()

    if flip_lng:
        lons = lons[::-1].copy()
        t = t[:, :, ::-1].copy()
        rh = rh[:, :, ::-1].copy()
        u = u[:, :, ::-1].copy()
        v = v[:, :, ::-1].copy()

    grid = {
        "lat": lats.tolist(),
        "lng": lons.tolist(),
        "times": times,
        "t": t,
        "rh": rh,
        "u": u,
        "v": v,
        "bounds": {
            "lat_min": float(lats.min()),
            "lat_max": float(lats.max()),
            "lng_min": float(lons.min()),
            "lng_max": float(lons.max()),
        },
    }
    if forecast_start_utc is not None:
        grid["forecast_start"] = forecast_start_utc.isoformat()
    if forecast_hours is not None:
        grid["forecast_hours"] = forecast_hours
    return grid
