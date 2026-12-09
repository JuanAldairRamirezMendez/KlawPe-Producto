"""Extracción puntual desde grilla WRF 3 km (70x35) a coordenadas de obra y contrato P2."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from typing import Sequence

import numpy as np

from .contracts import LIMA_TZ, WRF_SHAPE, parse_times
from .grid_builder import kelvin_to_celsius, wind_uv_to_speed_kmh


def validate_y(
    y: np.ndarray,
    times: Sequence[str] | np.ndarray,
    *,
    expected_grid_shape: tuple[int, int] = WRF_SHAPE,
) -> np.ndarray:
    """Valida salida física WRF 3 km (H, H_wrf, W_wrf, 4) finita."""
    arr = np.asarray(y, dtype=np.float32)
    parse_times(times)
    expected = (len(times), expected_grid_shape[0], expected_grid_shape[1], 4)
    if arr.shape != expected or not np.isfinite(arr).all():
        raise ValueError(f"Salida WRF inválida: esperado {expected} finito, recibido {arr.shape}")
    return arr


def _validate_coordinates_in_coverage(
    wrf_lats: np.ndarray,
    wrf_lons: np.ndarray,
    obra_lat: float,
    obra_lng: float,
) -> tuple[np.ndarray, np.ndarray]:
    lats = np.asarray(wrf_lats, dtype=np.float32)
    lons = np.asarray(wrf_lons, dtype=np.float32)
    if lats.ndim != 1 or lons.ndim != 1 or len(lats) < 2 or len(lons) < 2:
        raise ValueError("wrf_lats y wrf_lons deben ser vectores 1D con al menos 2 elementos")
    if not np.isfinite([obra_lat, obra_lng]).all():
        raise ValueError("obra_lat y obra_lng deben ser finitos")
    if not (float(lats.min()) <= obra_lat <= float(lats.max()) and float(lons.min()) <= obra_lng <= float(lons.max())):
        raise ValueError(
            f"Ubicación ({obra_lat}, {obra_lng}) fuera de la cobertura WRF 3 km "
            f"[{float(lats.min()):.4f}, {float(lats.max()):.4f}] x "
            f"[{float(lons.min()):.4f}, {float(lons.max()):.4f}]"
        )
    if not (np.diff(lats) > 0).all() or not (np.diff(lons) > 0).all():
        raise ValueError("wrf_lats y wrf_lons deben estar ordenados ascendentemente (fila 0 = sur, col 0 = oeste)")
    return lats, lons


def point_index(
    wrf_lats: np.ndarray,
    wrf_lons: np.ndarray,
    obra_lat: float,
    obra_lng: float,
) -> tuple[int, int]:
    """Retorna índice (row, col) de la celda WRF 3 km más cercana dentro de cobertura."""
    lats, lons = _validate_coordinates_in_coverage(wrf_lats, wrf_lons, obra_lat, obra_lng)
    return int(np.argmin(np.abs(lats - obra_lat))), int(np.argmin(np.abs(lons - obra_lng)))


def _bilinear_weights(axis: np.ndarray, value: float) -> tuple[int, int, float]:
    pos = float(np.interp(value, axis, np.arange(len(axis), dtype=np.float64)))
    idx0 = min(max(int(np.floor(pos)), 0), len(axis) - 2)
    idx1 = idx0 + 1
    alpha = pos - idx0
    return idx0, idx1, float(alpha)


def extract_point_series(
    y: np.ndarray,
    times: Sequence[str] | np.ndarray,
    wrf_lats: np.ndarray,
    wrf_lons: np.ndarray,
    obra_lat: float,
    obra_lng: float,
    *,
    dem: np.ndarray | None = None,
    mode: str = "nearest",
    reference_utc: datetime | None = None,
) -> tuple[dict, list[dict]]:
    """Extrae serie horaria en hora local de Lima (UTC-5) para la ubicación de la obra."""
    y_arr = validate_y(y, times, expected_grid_shape=(len(wrf_lats), len(wrf_lons)))
    lats, lons = _validate_coordinates_in_coverage(wrf_lats, wrf_lons, obra_lat, obra_lng)
    stamps = parse_times(times)
    ref_hour_utc = (
        reference_utc.astimezone(timezone.utc)
        if reference_utc is not None
        else datetime.now(timezone.utc)
    ).replace(minute=0, second=0, microsecond=0)

    norm_mode = mode.strip().lower()
    if norm_mode == "nearest":
        row_idx, col_idx = point_index(lats, lons, obra_lat, obra_lng)
        series_4d = y_arr[:, row_idx, col_idx, :]  # (N, 4)
        elev = float(dem[row_idx, col_idx]) if dem is not None else None
        cell_meta = {
            "mode": "nearest",
            "latitude": float(lats[row_idx]),
            "longitude": float(lons[col_idx]),
            "row": row_idx,
            "col": col_idx,
            "grid_elevation_m": elev,
        }
    elif norm_mode == "bilinear":
        i0, i1, di = _bilinear_weights(lats, obra_lat)
        j0, j1, dj = _bilinear_weights(lons, obra_lng)
        v00 = y_arr[:, i0, j0, :]
        v01 = y_arr[:, i0, j1, :]
        v10 = y_arr[:, i1, j0, :]
        v11 = y_arr[:, i1, j1, :]
        series_4d = (
            (v00 * (1.0 - dj) + v01 * dj) * (1.0 - di)
            + (v10 * (1.0 - dj) + v11 * dj) * di
        )
        elev = None
        if dem is not None:
            elev = float(
                (dem[i0, j0] * (1.0 - dj) + dem[i0, j1] * dj) * (1.0 - di)
                + (dem[i1, j0] * (1.0 - dj) + dem[i1, j1] * dj) * di
            )
        cell_meta = {
            "mode": "bilinear",
            "latitude": float(obra_lat),
            "longitude": float(obra_lng),
            "row": int(round(i0 + di)),
            "col": int(round(j0 + dj)),
            "grid_elevation_m": elev,
        }
    else:
        raise ValueError(f"Modo de extracción no soportado: {mode!r} (usar 'nearest' o 'bilinear')")

    rows: list[dict] = []
    for dt_utc, (rh_val, temp_k, u_ms, v_ms) in zip(stamps, series_4d):
        dt_lima = dt_utc.astimezone(LIMA_TZ)
        speed_kmh = float(wind_uv_to_speed_kmh(float(u_ms), float(v_ms)))
        flags = []
        if not 0.0 <= float(rh_val) <= 100.0:
            flags.append("RH_OUT_OF_RANGE")
        if not 180.0 <= float(temp_k) <= 340.0:
            flags.append("TEMP_OUT_OF_RANGE")
        is_elapsed = dt_utc < ref_hour_utc
        rows.append(
            {
                "h": int(dt_lima.hour),
                "t": float(kelvin_to_celsius(float(temp_k))),
                "rh": float(rh_val),
                "w": speed_kmh,
                "date_lima": dt_lima.date().isoformat(),
                "datetime_lima": dt_lima.isoformat(),
                "timestamp_utc": dt_utc.strftime("%Y%m%d%H"),
                "horizon_kind": "elapsed" if is_elapsed else "forecast",
                "is_elapsed": is_elapsed,
                "quality_flags": flags,
            }
        )
    return cell_meta, rows


def to_p2_hour_points(rows: Sequence[dict]) -> list[dict]:
    """Proyecta filas detalladas al contrato estricto P2/P3: {h, t, rh, w}."""
    return [
        {
            "h": int(row["h"]),
            "t": float(row["t"]),
            "rh": float(row["rh"]),
            "w": float(row["w"]),
        }
        for row in rows
    ]


def group_rows_by_lima_day(
    rows: Sequence[dict],
    *,
    expected_days: int | None = 3,
    require_complete_days: bool = True,
) -> list[dict]:
    """Agrupa puntos horarios en días locales de Lima (UTC-5) para ForecastDay de P2."""
    by_day: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_day[str(row["date_lima"])].append(row)

    days: list[dict] = []
    for date_str in sorted(by_day):
        day_rows = by_day[date_str]
        if require_complete_days:
            hours = [int(r["h"]) for r in day_rows]
            if hours != list(range(24)):
                raise ValueError(
                    f"Día local {date_str} incompleto: horas recibidas {hours} (se esperan 0..23)"
                )
        days.append(
            {
                "date": date_str,
                "local": to_p2_hour_points(day_rows),
            }
        )

    if expected_days is not None and len(days) != expected_days:
        raise ValueError(
            f"Se esperaban {expected_days} días completos en Lima (UTC-5), obtenidos {len(days)}"
        )
    return days
