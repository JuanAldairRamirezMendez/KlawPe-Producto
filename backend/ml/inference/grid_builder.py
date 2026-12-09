"""Construcción, validación, reorientación, normalización y ventanas temporales de grillas."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Mapping, Sequence

import numpy as np

from ml.architecture.terrain_encoder import compute_terrain_features
from .contracts import (
    GFS_SHAPE,
    WRF_SHAPE,
    format_utc_compact,
    parse_times,
    parse_timestamp,
)


@dataclass(frozen=True)
class BuiltGFSInput:
    """Tensor físico GFS validado y normalizado en orientación/unidades oficiales."""

    x: np.ndarray  # (H, H_lat, W_lon, 4) -> RH (%), T (K), U (m/s), V (m/s)
    times: np.ndarray  # (H,) strings YYYYMMDDHH en UTC
    lat: np.ndarray  # (H_lat,) Norte -> Sur
    lng: np.ndarray  # (W_lon,) Oeste -> Este
    target_start_utc: datetime | None = None
    target_hours: int | None = None


def celsius_to_kelvin(temp_c: np.ndarray | float) -> np.ndarray | float:
    return temp_c + 273.15


def kelvin_to_celsius(temp_k: np.ndarray | float) -> np.ndarray | float:
    return temp_k - 273.15


def wind_uv_to_speed_kmh(u_ms: np.ndarray | float, v_ms: np.ndarray | float) -> np.ndarray | float:
    return np.hypot(u_ms, v_ms) * 3.6


def wind_speed_dir_to_uv(
    speed_ms: np.ndarray,
    direction_deg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convierte velocidad (m/s) y dirección meteorológica (grados desde donde sopla) a (U, V)."""
    ang = np.deg2rad(direction_deg)
    return -speed_ms * np.sin(ang), -speed_ms * np.cos(ang)


def validate_physical_x(
    x: np.ndarray,
    times: Sequence[str] | np.ndarray,
    *,
    expected_grid_shape: tuple[int, int] = GFS_SHAPE,
) -> np.ndarray:
    """Valida tensor físico GFS (H, H_gfs, W_gfs, 4) con canales RH (%), T (K), U, V (m/s)."""
    arr = np.asarray(x, dtype=np.float32)
    parse_times(times)
    expected = (len(times), expected_grid_shape[0], expected_grid_shape[1], 4)
    if arr.shape != expected or not np.isfinite(arr).all():
        raise ValueError(f"GFS inválido: esperado {expected} finito, recibido {arr.shape}")
    if (arr[..., 0] < 0).any() or (arr[..., 0] > 100).any():
        raise ValueError("Humedad relativa fuera de rango [0, 100] %")
    if (arr[..., 1] < 180).any() or (arr[..., 1] > 340).any():
        raise ValueError("Temperatura en Kelvin fuera de rango [180, 340] K; verificar unidades")
    return arr


def canonicalize_gfs_axes(
    lat: Sequence[float] | np.ndarray,
    lng: Sequence[float] | np.ndarray,
    *fields: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Valida monotonicidad y estandariza GFS a fila 0 = Norte, columna 0 = Oeste."""
    lat_arr = np.asarray(lat, dtype=np.float32)
    lng_arr = np.asarray(lng, dtype=np.float32)
    if lat_arr.ndim != 1 or lng_arr.ndim != 1 or len(lat_arr) < 2 or len(lng_arr) < 2:
        raise ValueError("lat y lng deben ser arreglos 1D con al menos 2 coordenadas")
    if not np.isfinite(lat_arr).all() or not np.isfinite(lng_arr).all():
        raise ValueError("lat y lng deben contener solo valores finitos")

    lat_diffs = np.diff(lat_arr)
    if (lat_diffs < 0).all():
        flip_lat = False
    elif (lat_diffs > 0).all():
        flip_lat = True
        lat_arr = lat_arr[::-1].copy()
    else:
        raise ValueError("El eje lat de gfs_grid no es estrictamente monótono")

    lng_diffs = np.diff(lng_arr)
    if (lng_diffs > 0).all():
        flip_lng = False
    elif (lng_diffs < 0).all():
        flip_lng = True
        lng_arr = lng_arr[::-1].copy()
    else:
        raise ValueError("El eje lng de gfs_grid no es estrictamente monótono")

    out_fields: list[np.ndarray] = []
    for field in fields:
        arr = np.asarray(field, dtype=np.float32)
        if flip_lat:
            arr = arr[:, ::-1, ...]
        if flip_lng:
            arr = arr[:, :, ::-1, ...]
        out_fields.append(np.ascontiguousarray(arr))

    return lat_arr, lng_arr, out_fields


def _extract_grid_timestamps(gfs_grid: Mapping[str, Any], n_steps: int) -> list[datetime]:
    naive_tz = gfs_grid.get("timezone")
    for key in ("times", "timestamps", "time"):
        if key in gfs_grid and gfs_grid[key] is not None:
            raw_times = gfs_grid[key]
            if len(raw_times) != n_steps:
                raise ValueError(
                    f"Longitud de '{key}' ({len(raw_times)}) no coincide con pasos temporales ({n_steps})"
                )
            return parse_times(raw_times, naive_tz=naive_tz)

    if "start_time" in gfs_grid and gfs_grid["start_time"] is not None:
        step_hours = int(gfs_grid.get("step_hours", 1))
        if step_hours <= 0:
            raise ValueError("step_hours debe ser entero positivo")
        start_dt = parse_timestamp(gfs_grid["start_time"], naive_tz=naive_tz)
        return [start_dt + timedelta(hours=i * step_hours) for i in range(n_steps)]

    raise ValueError(
        "gfs_grid debe incluir timestamps explícitos ('times', 'timestamps', 'time' o 'start_time') "
        "para preservar contexto temporal y mapear a hora local Lima (UTC-5)."
    )


def _validate_bounds(bounds: Any, lat_arr: np.ndarray, lng_arr: np.ndarray) -> None:
    if bounds is None:
        return
    if not isinstance(bounds, Mapping):
        raise ValueError("bounds debe ser un diccionario con lat_min, lat_max, lng_min, lng_max")
    expected = {
        "lat_min": float(lat_arr.min()),
        "lat_max": float(lat_arr.max()),
        "lng_min": float(lng_arr.min()),
        "lng_max": float(lng_arr.max()),
    }
    for key, val in expected.items():
        if key in bounds and bounds[key] is not None:
            if abs(float(bounds[key]) - val) > 1e-2:
                raise ValueError(
                    f"Inconsistencia en bounds['{key}']={bounds[key]} vs grilla real {val:.4f}"
                )


def build_physical_gfs_tensor(
    gfs_grid: Mapping[str, Any],
    *,
    expected_grid_shape: tuple[int, int] = GFS_SHAPE,
    static: Mapping[str, np.ndarray] | None = None,
) -> BuiltGFSInput:
    """Valida el dict gfs_grid de P2, orienta ejes y convierte a tensor físico (H, 17, 13, 4)."""
    if not isinstance(gfs_grid, Mapping):
        raise TypeError("gfs_grid debe ser un diccionario")
    for req in ("lat", "lng", "t", "rh", "u", "v"):
        if req not in gfs_grid:
            raise ValueError(f"Falta clave requerida en gfs_grid: '{req}'")

    t_raw = np.asarray(gfs_grid["t"], dtype=np.float32)
    rh_raw = np.asarray(gfs_grid["rh"], dtype=np.float32)
    u_raw = np.asarray(gfs_grid["u"], dtype=np.float32)
    v_raw = np.asarray(gfs_grid["v"], dtype=np.float32)

    if t_raw.ndim != 3:
        raise ValueError(f"gfs_grid['t'] debe ser 3D (T, H, W), recibido {t_raw.shape}")
    for name, arr in (("rh", rh_raw), ("u", u_raw), ("v", v_raw)):
        if arr.shape != t_raw.shape:
            raise ValueError(f"Forma incompatible en '{name}': {arr.shape} vs 't' {t_raw.shape}")

    n_steps, h_dim, w_dim = t_raw.shape
    lat_arr, lng_arr, [t_canon, rh_canon, u_canon, v_canon] = canonicalize_gfs_axes(
        gfs_grid["lat"],
        gfs_grid["lng"],
        t_raw,
        rh_raw,
        u_raw,
        v_raw,
    )
    if (h_dim, w_dim) != expected_grid_shape or lat_arr.shape != (expected_grid_shape[0],) or lng_arr.shape != (expected_grid_shape[1],):
        raise ValueError(
            f"Dimensiones GFS incompatibles: grilla ({len(lat_arr)}, {len(lng_arr)}) y campos {(h_dim, w_dim)}; "
            f"esperado {expected_grid_shape}"
        )

    _validate_bounds(gfs_grid.get("bounds"), lat_arr, lng_arr)

    if static is not None:
        if not np.allclose(lat_arr, static["gfs_lats"], atol=1e-2) or not np.allclose(
            lng_arr, static["gfs_lons"], atol=1e-2
        ):
            raise ValueError("Las coordenadas de gfs_grid no coinciden con las coordenadas GFS de static.npz")

    if not all(np.isfinite(arr).all() for arr in (t_canon, rh_canon, u_canon, v_canon)):
        raise ValueError("gfs_grid contiene NaN o Inf")

    t_unit = str(gfs_grid.get("t_unit", "C")).strip().upper()
    if t_unit == "C":
        if (t_canon < -90.0).any() or (t_canon > 65.0).any():
            raise ValueError(
                "Temperatura fuera de rango [-90, 65] °C en gfs_grid['t']; "
                "si ya viene en Kelvin, especificar t_unit='K'"
            )
        t_kelvin = celsius_to_kelvin(t_canon)
    elif t_unit == "K":
        t_kelvin = t_canon
    else:
        raise ValueError(f"Unidad de temperatura no soportada: {t_unit!r}")

    x = np.stack([rh_canon, t_kelvin, u_canon, v_canon], axis=-1).astype(np.float32)
    stamps = _extract_grid_timestamps(gfs_grid, n_steps)
    times_utc = np.asarray([format_utc_compact(dt) for dt in stamps], dtype=str)
    x = validate_physical_x(x, times_utc, expected_grid_shape=expected_grid_shape)

    naive_tz = gfs_grid.get("timezone")
    target_start = (
        parse_timestamp(gfs_grid["forecast_start"], naive_tz=naive_tz)
        if gfs_grid.get("forecast_start") is not None
        else None
    )
    target_hours = (
        int(gfs_grid["forecast_hours"]) if gfs_grid.get("forecast_hours") is not None else None
    )
    if target_hours is not None and target_hours <= 0:
        raise ValueError("forecast_hours debe ser entero positivo")

    return BuiltGFSInput(
        x=x,
        times=times_utc,
        lat=lat_arr,
        lng=lng_arr,
        target_start_utc=target_start,
        target_hours=target_hours,
    )


def build_temporal_windows(
    x: np.ndarray,
    times: Sequence[str] | np.ndarray,
    *,
    past_hours: int = 2,
    strict: bool = True,
    target_start_utc: datetime | None = None,
    target_hours: int | None = None,
    expected_grid_shape: tuple[int, int] = GFS_SHAPE,
) -> tuple[np.ndarray, np.ndarray]:
    """Construye ventanas [t - past_hours, ..., t] alineadas por timestamp UTC.

    strict=True es obligatorio en producción para no rellenar ni ocultar huecos temporales.
    """
    if not strict:
        raise ValueError(
            "strict=False está deshabilitado en el servicio de producción para no ocultar huecos ni lags faltantes"
        )
    if past_hours < 0:
        raise ValueError("past_hours debe ser >= 0")

    x_arr = validate_physical_x(x, times, expected_grid_shape=expected_grid_shape)
    stamps = parse_times(times)
    pos = {dt: idx for idx, dt in enumerate(stamps)}

    windows_list: list[np.ndarray] = []
    times_out: list[str] = []
    for idx, dt in enumerate(stamps):
        if target_start_utc is not None and dt < target_start_utc:
            continue
        lag_indices = [pos.get(dt - timedelta(hours=lag)) for lag in range(past_hours, -1, -1)]
        if any(lag_idx is None for lag_idx in lag_indices):
            continue
        windows_list.append(x_arr[lag_indices])
        times_out.append(str(times[idx]))

    if not windows_list:
        raise ValueError(
            f"No hay ventanas temporales válidas con past_hours={past_hours}; "
            "asegura horas previas de contexto continuo antes del inicio objetivo"
        )

    if target_hours is not None:
        if target_start_utc is not None:
            expected_range = [
                format_utc_compact(target_start_utc + timedelta(hours=h))
                for h in range(target_hours)
            ]
            pos_out = {ts: i for i, ts in enumerate(times_out)}
            missing_target = [ts for ts in expected_range if ts not in pos_out]
            if missing_target:
                raise ValueError(
                    f"Horizonte objetivo incompleto o con huecos desde {expected_range[0]}: "
                    f"faltan {len(missing_target)} horas (p. ej. {missing_target[:3]})"
                )
            sel = [pos_out[ts] for ts in expected_range]
            return np.stack([windows_list[i] for i in sel], axis=0), np.asarray(expected_range, dtype=str)

        if len(times_out) < target_hours:
            raise ValueError(
                f"Horizonte incompleto: se obtuvieron {len(times_out)} ventanas válidas y se "
                f"solicitaron {target_hours} horas (verificar past_hours={past_hours} de contexto previo)"
            )
        windows_list = windows_list[:target_hours]
        times_out = times_out[:target_hours]

    return np.stack(windows_list, axis=0), np.asarray(times_out, dtype=str)


def normalize_gfs_windows(
    windows: np.ndarray,
    mu_x: np.ndarray,
    sd_x: np.ndarray,
) -> np.ndarray:
    """Normaliza ventanas (N, T, H, W, 4) por canal usando estadísticas del entrenamiento."""
    w = np.asarray(windows, dtype=np.float32)
    mu = np.asarray(mu_x, dtype=np.float32)
    sd = np.asarray(sd_x, dtype=np.float32)
    if mu.shape != (4,) or sd.shape != (4,):
        raise ValueError(f"mu_x y sd_x deben tener forma (4,), recibido {mu.shape}, {sd.shape}")
    if not np.isfinite(mu).all() or not np.isfinite(sd).all() or (sd <= 0).any():
        raise ValueError("Estadísticas de normalización inválidas o desviación no positiva")
    return ((w - mu) / sd).astype(np.float32)


def build_terrain_tensor(
    terrain_patch: Mapping[str, Any] | None,
    *,
    static: Mapping[str, np.ndarray] | None = None,
    expected_wrf_shape: tuple[int, int] = WRF_SHAPE,
) -> np.ndarray | None:
    """Prepara tensor topográfico (4, H_wrf, W_wrf) desde terrain_patch o static.npz."""
    if terrain_patch is None:
        if static is None:
            return None
        return compute_terrain_features(
            static["dem"],
            wrf_lats=static.get("wrf_lats"),
            wrf_lons=static.get("wrf_lons"),
        )

    if not isinstance(terrain_patch, Mapping):
        raise TypeError("terrain_patch debe ser un diccionario o None")
    if "dem" not in terrain_patch:
        raise ValueError("terrain_patch debe incluir 'dem'")

    dem = np.asarray(terrain_patch["dem"], dtype=np.float32)
    if dem.shape != expected_wrf_shape or not np.isfinite(dem).all():
        raise ValueError(f"terrain_patch['dem'] inválido: esperado {expected_wrf_shape}, recibido {dem.shape}")

    wrf_lats = terrain_patch.get("wrf_lats")
    wrf_lons = terrain_patch.get("wrf_lons")
    if wrf_lats is None and static is not None:
        wrf_lats = static.get("wrf_lats")
    if wrf_lons is None and static is not None:
        wrf_lons = static.get("wrf_lons")

    flip_lat = False
    flip_lon = False
    if wrf_lats is not None:
        lats_arr = np.asarray(wrf_lats, dtype=np.float32)
        if lats_arr.shape != (expected_wrf_shape[0],) or not np.isfinite(lats_arr).all():
            raise ValueError("wrf_lats inválido en terrain_patch")
        diffs = np.diff(lats_arr)
        if (diffs < 0).all():
            lats_arr = lats_arr[::-1].copy()
            dem = dem[::-1, :].copy()
            flip_lat = True
        elif not (diffs > 0).all():
            raise ValueError("wrf_lats en terrain_patch no es monótono")
        wrf_lats = lats_arr

    if wrf_lons is not None:
        lons_arr = np.asarray(wrf_lons, dtype=np.float32)
        if lons_arr.shape != (expected_wrf_shape[1],) or not np.isfinite(lons_arr).all():
            raise ValueError("wrf_lons inválido en terrain_patch")
        diffs = np.diff(lons_arr)
        if (diffs < 0).all():
            lons_arr = lons_arr[::-1].copy()
            dem = dem[:, ::-1].copy()
            flip_lon = True
        elif not (diffs > 0).all():
            raise ValueError("wrf_lons en terrain_patch no es monótono")
        wrf_lons = lons_arr

    if "slope" in terrain_patch and "aspect" in terrain_patch:
        slope = np.asarray(terrain_patch["slope"], dtype=np.float32)
        aspect = np.asarray(terrain_patch["aspect"], dtype=np.float32)
        if slope.shape != expected_wrf_shape or aspect.shape != expected_wrf_shape:
            raise ValueError("slope y aspect en terrain_patch deben coincidir con la forma de dem")
        if not np.isfinite(slope).all() or not np.isfinite(aspect).all():
            raise ValueError("slope o aspect contiene valores no finitos")
        if flip_lat:
            slope = slope[::-1, :].copy()
            aspect = aspect[::-1, :].copy()
        if flip_lon:
            slope = slope[:, ::-1].copy()
            aspect = aspect[:, ::-1].copy()
        dem_std = float(dem.std())
        dem_norm = (dem - float(dem.mean())) / dem_std if dem_std > 0 else np.zeros_like(dem)
        slope_std = float(slope.std())
        slope_norm = (slope - float(slope.mean())) / slope_std if slope_std > 0 else np.zeros_like(slope)
        return np.stack(
            [
                dem_norm.astype(np.float32),
                slope_norm.astype(np.float32),
                np.sin(aspect).astype(np.float32),
                np.cos(aspect).astype(np.float32),
            ],
            axis=0,
        )

    return compute_terrain_features(dem, wrf_lats=wrf_lats, wrf_lons=wrf_lons)
