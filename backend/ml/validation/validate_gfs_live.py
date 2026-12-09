"""Validación independiente de adquisición GFS en vivo (Open-Meteo) y contrato P2/P3.

Audita compatibilidad física/temporal contra las especificaciones oficiales de Open-Meteo,
verifica la cobertura de los 3 días locales de Lima (diferenciando horas ya transcurridas
de pronósticos futuros sin inventar faltantes) y valida caché regional entre dos obras.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np
import requests
import torch

from ml.architecture.convlstm_model import DownscalingConvLSTMModel
from ml.inference.contracts import LIMA_TZ, load_static, parse_times
from ml.inference.grid_builder import (
    build_physical_gfs_tensor,
    build_temporal_windows,
    kelvin_to_celsius,
)
from ml.inference.point_extractor import extract_point_series, group_rows_by_lima_day
from ml.inference.service import ConvLSTMInferenceService
from ml.model.registry import ModelConfig

ML_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_HOURLY = "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m"

OPEN_METEO_DOCS_AUDIT = {
    "model_selection": (
        "models='gfs_global' consulta la serie determinista global NOAA GFS de Open-Meteo "
        "(gfs013 ~0.11-0.13 deg / 13 km en corto plazo y gfs025 0.25 deg / ~27 km en mayor horizonte, "
        "interpolado a pasos horarios hasta ~120h)."
    ),
    "elevation_and_statistical_downscaling": (
        "Documentación Open-Meteo: OMITIR 'elevation' NO evita correcciones de altura; "
        "por defecto Open-Meteo aplica downscaling estadístico usando un DEM de 90 m para ajustar "
        "temperature_2m a la elevación de cada coordenada. Pasar elevation='nan' desactiva ese "
        "ajuste (y falla con HTTP 400 multipunto si no se repite por coordenada). En paridad contra "
        "data/test.npz (2024070200) se verificó que la data oficial coincide exactamente con el "
        "comportamiento por defecto (sin elevation='nan' ni elevation={alt} de una obra)."
    ),
    "cell_selection": (
        "Por defecto Open-Meteo usa cell_selection='land' (encuentra celdas en tierra usando el DEM 90 m; "
        "en la grilla 17x13 desplaza hasta ~0.172 deg en la costa, coincidiendo exactamente con test.npz). "
        "cell_selection='nearest' altera puntos costeros/valle hasta +4.0 C respecto a test.npz."
    ),
    "coordinates_and_units": (
        "Grilla GFS 17x13 (lat -7.25..-11.25 fila 0=Norte, lon -79.0..-76.0 col 0=Oeste). "
        "Se solicita wind_speed_unit='ms', temperatura en C (+273.15 -> K) y direccion meteorologica "
        "para obtener U=-ws*sin(wd), V=-ws*cos(wd) en m/s."
    ),
    "timestamps_and_past_hours": (
        "timezone='GMT' garantiza timestamps UTC fijos (utc_offset_seconds=0). "
        "Para cubrir los 3 días locales Lima (today 00:00-05:00 -> today+2 23:00-05:00 = 72 h) con "
        "ventanas strict=True de past_hours previas, se requieren horas desde (today_lima_00 - past_hours) "
        "en adelante; en mitad del día en Lima, las horas de hoy previas a now_utc ya transcurrieron."
    ),
}


def resolve_default_static_path(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit)
    env_static = os.environ.get("KLAWPE_STATIC_PATH")
    if env_static and Path(env_static).is_file():
        return Path(env_static)
    env_data = os.environ.get("KLAWPE_DATA_DIR")
    if env_data and (Path(env_data) / "static.npz").is_file():
        return Path(env_data) / "static.npz"
    candidates = [
        REPO_ROOT / "data" / "static.npz",
        ML_ROOT / "model" / "static.npz",
        REPO_ROOT / "backend" / "ml" / "model" / "static.npz",
        REPO_ROOT.parent / "KlawPe" / "data" / "static.npz",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return REPO_ROOT / "data" / "static.npz"


def _resolve_training_gfs_client(klawpe_root: Path | None = None):
    candidates: list[Path] = []
    if klawpe_root is not None:
        candidates.append(klawpe_root / "app" / "gfs_forecast.py")
    env_repo = os.environ.get("KLAWPE_TRAINING_REPO")
    if env_repo:
        candidates.append(Path(env_repo) / "app" / "gfs_forecast.py")
    candidates.append(REPO_ROOT.parent / "KlawPe" / "app" / "gfs_forecast.py")

    for client_path in candidates:
        if client_path.is_file():
            spec = importlib.util.spec_from_file_location("klawpe_training_gfs_forecast", client_path)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod, str(client_path)
    return None, None


def _portable_fetch_gfs(
    static: dict[str, np.ndarray],
    *,
    forecast_hours: int,
    past_hours: int,
    cache_path: Path | None,
    cache_max_age_h: float = 1.0,
    chunk: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    if cache_path is not None and cache_path.is_file():
        age_h = (time.time() - cache_path.stat().st_mtime) / 3600.0
        if age_h < cache_max_age_h:
            with np.load(cache_path, allow_pickle=False) as d:
                return d["X"], d["times"]

    lats = static["gfs_lats"]
    lons = static["gfs_lons"]
    la, lo = np.meshgrid(lats, lons, indexing="ij")
    pts = list(zip(la.ravel().tolist(), lo.ravel().tolist()))
    series: dict[tuple[float, float], np.ndarray] = {}
    times: list[str] | None = None

    for i in range(0, len(pts), chunk):
        sub = pts[i : i + chunk]
        params = {
            "latitude": ",".join(f"{a:.5f}" for a, _ in sub),
            "longitude": ",".join(f"{b:.5f}" for _, b in sub),
            "hourly": OPEN_METEO_HOURLY,
            "models": "gfs_global",
            "wind_speed_unit": "ms",
            "timezone": "GMT",
            "past_hours": past_hours,
            "forecast_hours": forecast_hours,
        }
        resp = requests.get(OPEN_METEO_URL, params=params, timeout=60)
        resp.raise_for_status()
        js = resp.json()
        items = js if isinstance(js, list) else [js]
        for (a, b), obj in zip(sub, items):
            h = obj["hourly"]
            times = h["time"]
            ws = np.array(h["wind_speed_10m"], dtype=float)
            wd = np.deg2rad(np.array(h["wind_direction_10m"], dtype=float))
            series[(a, b)] = np.stack(
                [
                    np.array(h["relative_humidity_2m"], dtype=float),
                    np.array(h["temperature_2m"], dtype=float) + 273.15,
                    -ws * np.sin(wd),
                    -ws * np.cos(wd),
                ],
                axis=1,
            )

    assert times is not None
    x = np.stack(
        [np.stack([series[(float(lats[r]), float(lons[c]))] for c in range(len(lons))], axis=1) for r in range(len(lats))],
        axis=1,
    ).astype(np.float32)
    t_arr = np.array([s.replace("-", "").replace("T", "")[:10] for s in times])
    ok = ~np.isnan(x).any(axis=(1, 2, 3))
    x, t_arr = x[ok], t_arr[ok]
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, X=x, times=t_arr)
    return x, t_arr


def _compute_today_three_lima_days_window(now_utc: datetime, model_past_hours: int) -> tuple[datetime, int, int]:
    """Calcula el inicio 00:00 Lima de hoy y las past_hours/forecast_hours reales necesarias desde now_utc."""
    now_hour_utc = now_utc.replace(minute=0, second=0, microsecond=0)
    today_lima_00 = now_hour_utc.astimezone(LIMA_TZ).replace(hour=0, minute=0, second=0, microsecond=0)
    today_start_utc = today_lima_00.astimezone(timezone.utc)
    target_end_utc = today_start_utc + timedelta(hours=71)

    hours_since_midnight = max(0, int((now_hour_utc - today_start_utc).total_seconds() // 3600))
    req_past_hours = hours_since_midnight + model_past_hours
    req_forecast_hours = max(1, int((target_end_utc - now_hour_utc).total_seconds() // 3600) + 1)
    return today_start_utc, req_past_hours, req_forecast_hours


def _find_three_full_lima_days_start(times_utc: np.ndarray, past_hours: int = 2) -> tuple[datetime, dict[str, Any]]:
    """Busca el rango de 3 días locales Lima empezando por hoy si está cubierto; si falta contexto previo, reporta explícitamente."""
    stamps = parse_times(times_utc)
    stamp_set = set(stamps)
    now_hour_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    today_lima_00_utc = now_hour_utc.astimezone(LIMA_TZ).replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc)

    for dt in stamps:
        if dt.astimezone(LIMA_TZ).hour != 0:
            continue
        has_context = all((dt - timedelta(hours=lag)) in stamp_set for lag in range(1, past_hours + 1))
        has_72h = all((dt + timedelta(hours=h)) in stamp_set for h in range(72))
        if has_context and has_72h:
            day_hours = [dt + timedelta(hours=h) for h in range(72)]
            elapsed = [h for h in day_hours if h < now_hour_utc]
            future = [h for h in day_hours if h >= now_hour_utc]
            return dt, {
                "covers_today_lima": dt == today_lima_00_utc,
                "target_start_lima": dt.astimezone(LIMA_TZ).isoformat(),
                "target_end_lima": (dt + timedelta(hours=71)).astimezone(LIMA_TZ).isoformat(),
                "total_hours": 72,
                "elapsed_hours_count": len(elapsed),
                "forecast_hours_count": len(future),
                "elapsed_range_lima": [elapsed[0].astimezone(LIMA_TZ).isoformat(), elapsed[-1].astimezone(LIMA_TZ).isoformat()] if elapsed else [],
                "forecast_range_lima": [future[0].astimezone(LIMA_TZ).isoformat(), future[-1].astimezone(LIMA_TZ).isoformat()] if future else [],
                "past_context_hours_utc": [
                    (dt - timedelta(hours=lag)).strftime("%Y%m%d%H") for lag in range(past_hours, 0, -1)
                ],
                "invented_missing_hours": 0,
            }

    raise RuntimeError(
        f"La descarga GFS no contiene 3 días locales completos (72 h desde 00:00 Lima) "
        f"con {past_hours} h de contexto previo. Rango recibido: {times_utc[0]} -> {times_utc[-1]}"
    )


def run_live_validation(
    *,
    klawpe_root: Path | None = None,
    static_path: Path | None = None,
    cache_path: Path | None = None,
    past_hours: int | None = None,
    forecast_hours: int | None = None,
    model_past_hours: int = 2,
) -> dict[str, Any]:
    s_path = resolve_default_static_path(static_path)
    static = load_static(s_path)

    _, req_past, req_forecast = _compute_today_three_lima_days_window(
        datetime.now(timezone.utc),
        model_past_hours=model_past_hours,
    )
    use_past = req_past if past_hours is None else int(past_hours)
    use_forecast = req_forecast if forecast_hours is None else int(forecast_hours)

    gfs_mod, client_source = _resolve_training_gfs_client(klawpe_root)
    if gfs_mod is not None:
        cache_file = str(cache_path) if cache_path is not None else None
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
        x_raw, times_raw = gfs_mod.get_gfs_forecast(
            forecast_hours=use_forecast,
            past_hours=use_past,
            cache_path=cache_file,
            cache_max_age_h=1.0,
        )
        gfs_lats = gfs_mod.LATS.tolist()
        gfs_lons = gfs_mod.LONS.tolist()
        source_label = client_source
    else:
        x_raw, times_raw = _portable_fetch_gfs(
            static,
            forecast_hours=use_forecast,
            past_hours=use_past,
            cache_path=cache_path,
            cache_max_age_h=1.0,
        )
        gfs_lats = static["gfs_lats"].tolist()
        gfs_lons = static["gfs_lons"].tolist()
        source_label = "portable_open_meteo_gfs_global"

    if not np.isfinite(x_raw).all():
        raise ValueError("La salida GFS contiene valores no finitos")

    forecast_start_utc, coverage_3d = _find_three_full_lima_days_start(times_raw, past_hours=model_past_hours)
    gfs_grid = {
        "lat": gfs_lats,
        "lng": gfs_lons,
        "times": [str(t) for t in times_raw],
        "forecast_start": forecast_start_utc.isoformat(),
        "forecast_hours": 72,
        "t": kelvin_to_celsius(x_raw[..., 1]),
        "rh": x_raw[..., 0],
        "u": x_raw[..., 2],
        "v": x_raw[..., 3],
        "bounds": {
            "lat_min": float(min(gfs_lats)),
            "lat_max": float(max(gfs_lats)),
            "lng_min": float(min(gfs_lons)),
            "lng_max": float(max(gfs_lons)),
        },
    }

    built = build_physical_gfs_tensor(gfs_grid, static=static)
    windows, ts_win = build_temporal_windows(
        built.x,
        built.times,
        past_hours=model_past_hours,
        strict=True,
        target_start_utc=built.target_start_utc,
        target_hours=built.target_hours,
    )

    gap_blocked = False
    if len(built.times) >= 6:
        idx_keep = [i for i in range(len(built.times)) if i != 2]
        try:
            build_temporal_windows(
                built.x[idx_keep],
                built.times[idx_keep],
                past_hours=model_past_hours,
                strict=True,
                target_start_utc=built.target_start_utc,
                target_hours=built.target_hours,
            )
        except ValueError:
            gap_blocked = True

    obras = [
        ("Los Pinos (Huaraz)", -9.5338, -77.5231),
        ("Willcahuain (Independencia)", -9.4905, -77.5075),
    ]
    extracted: dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        model = DownscalingConvLSTMModel(
            hidden_channels=4,
            num_layers=1,
            use_time_features=True,
            use_terrain=True,
            terrain_out_channels=4,
            gfs_lats=static["gfs_lats"],
            gfs_lons=static["gfs_lons"],
            wrf_lats=static["wrf_lats"],
            wrf_lons=static["wrf_lons"],
        ).eval()
        w_path = tmp_dir / "contract_check_only.pt"
        torch.save(model.state_dict(), w_path)
        n_path = tmp_dir / "contract_norm.npz"
        np.savez(
            n_path,
            mu_x=np.array([70.0, 285.0, 0.0, 0.0], dtype=np.float32),
            sd_x=np.array([15.0, 8.0, 3.0, 3.0], dtype=np.float32),
            mu_y=np.array([70.0, 285.0, 0.0, 0.0], dtype=np.float32),
            sd_y=np.array([10.0, 5.0, 2.0, 2.0], dtype=np.float32),
        )
        cfg = ModelConfig(
            model_version="contract-check-synthetic-only",
            adapter="convlstm",
            weights_path=w_path,
            normalization_path=n_path,
            past_hours=model_past_hours,
            model_params={
                "hidden_channels": 4,
                "num_layers": 1,
                "use_time_features": True,
                "use_terrain": True,
                "terrain_out_channels": 4,
                "prediction_mode": "direct",
            },
        )
        svc = ConvLSTMInferenceService(config=cfg, static=static, raise_on_error=True)

        for name, lat, lon in obras:
            res = svc.predict_days(gfs_grid, None, lat, lon, expected_days=3)
            extracted[name] = {
                "lat": lat,
                "lon": lon,
                "cell": res["cell"],
                "days": [(d["date"], len(d["local"])) for d in res["days"]],
                "coverage_summary": res["coverage_summary"],
                "cache_hit": res["cache_hit"],
                "inference_ms": res["inference_ms"],
                "total_ms": res["total_ms"],
            }

        cell_a = extracted[obras[0][0]]["cell"]
        cell_b = extracted[obras[1][0]]["cell"]
        if (cell_a["row"], cell_a["col"]) == (cell_b["row"], cell_b["col"]):
            raise AssertionError("Las dos obras de validación deben caer en celdas WRF distintas")

    return {
        "status": "OK",
        "source_client": source_label,
        "static_path_used": str(s_path),
        "requested_past_hours": use_past,
        "requested_forecast_hours": use_forecast,
        "gfs_raw_shape": list(x_raw.shape),
        "times_range_utc": [str(times_raw[0]), str(times_raw[-1])],
        "three_local_lima_days_coverage": coverage_3d,
        "gfs_coords_verified": {
            "lat_north_to_south": [float(built.lat[0]), float(built.lat[-1])],
            "lon_west_to_east": [float(built.lng[0]), float(built.lng[-1])],
        },
        "physical_ranges_gfs_input": {
            "rh_pct": [float(built.x[..., 0].min()), float(built.x[..., 0].max())],
            "t_celsius": [float(kelvin_to_celsius(built.x[..., 1]).min()), float(kelvin_to_celsius(built.x[..., 1]).max())],
            "u_ms": [float(built.x[..., 2].min()), float(built.x[..., 2].max())],
            "v_ms": [float(built.x[..., 3].min()), float(built.x[..., 3].max())],
        },
        "windows_shape_3days": list(windows.shape),
        "target_window_utc": [str(ts_win[0]), str(ts_win[-1])],
        "strict_gap_rejection_verified": gap_blocked,
        "open_meteo_docs_audit": OPEN_METEO_DOCS_AUDIT,
        "two_locations_extraction_and_cache_check": extracted,
    }


def main(argv: list[str] | None = None) -> int:
    default_cache = Path(tempfile.gettempdir()) / "klawpe_gfs_live_3days.npz"
    parser = argparse.ArgumentParser(description="Valida adquisición GFS Open-Meteo real y contrato 3 días Lima")
    parser.add_argument("--klawpe-root", default=None, help="Opcional: ruta a repo con app/gfs_forecast.py")
    parser.add_argument("--static", default=None, help="Opcional: ruta a static.npz (o env KLAWPE_STATIC_PATH)")
    parser.add_argument("--cache", default=str(default_cache), help="Archivo temporal de caché GFS")
    parser.add_argument("--past-hours", type=int, default=None)
    parser.add_argument("--forecast-hours", type=int, default=None)
    args = parser.parse_args(argv)

    import json

    report = run_live_validation(
        klawpe_root=Path(args.klawpe_root) if args.klawpe_root else None,
        static_path=Path(args.static) if args.static else None,
        cache_path=Path(args.cache) if args.cache else None,
        past_hours=args.past_hours,
        forecast_hours=args.forecast_hours,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
