"""Adaptador del ensamble oficial AIRE para el contrato WeatherPredictor."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ml.architecture.aire_downscaler import Downscaler as AireDownscaler
from ml.inference.contracts import GFS_SHAPE, WRF_SHAPE, format_utc_compact, parse_times
from ml.inference.grid_builder import validate_physical_x
from ml.inference.point_extractor import validate_y


def validate_aire_temporal_context(
    times: Sequence[str] | np.ndarray,
    *,
    past_hours: int,
    need_seq: bool,
    target_indices: Sequence[int] | None = None,
) -> tuple[list[datetime], list[int]]:
    """Valida continuidad horaria UTC, inicio en 00 UTC del día y lags sin inventar contexto."""
    stamps = parse_times(times)
    if any((curr - prev) != timedelta(hours=1) for prev, curr in zip(stamps, stamps[1:])):
        raise ValueError(
            "La serie temporal GFS para AIRE debe ser estrictamente continua paso a paso de 1 hora (sin huecos)"
        )

    pos = {dt: idx for idx, dt in enumerate(stamps)}
    min_lag = max(int(past_hours), 5 if need_seq else 2)

    if target_indices is None:
        selected: list[int] = []
        for idx, dt in enumerate(stamps):
            day_00 = dt.replace(hour=0, minute=0, second=0, microsecond=0)
            if day_00 not in pos:
                continue
            if (dt - timedelta(hours=min_lag)) not in pos:
                continue
            selected.append(idx)
        if not selected:
            raise ValueError(
                f"Contexto insuficiente para AIRE: se requiere historia continua desde las 00:00 UTC "
                f"y al menos {min_lag} horas previas (recibido {format_utc_compact(stamps[0])}..{format_utc_compact(stamps[-1])})"
            )
        return stamps, selected

    idx_list = [int(i) for i in target_indices]
    if not idx_list:
        raise ValueError("No hay índices objetivo para inferencia AIRE")
    for idx in idx_list:
        dt = stamps[idx]
        day_00 = dt.replace(hour=0, minute=0, second=0, microsecond=0)
        if day_00 not in pos:
            raise ValueError(
                f"Falta historia desde las 00:00 UTC ({format_utc_compact(day_00)}) requerida por AIRE "
                f"para '{format_utc_compact(dt)}' (media acumulada diaria sin datos inventados)"
            )
        req_prev = dt - timedelta(hours=min_lag)
        if req_prev not in pos:
            raise ValueError(
                f"Falta contexto previo de {min_lag} h ({format_utc_compact(req_prev)}) requerido por AIRE "
                f"para '{format_utc_compact(dt)}' (need_seq={need_seq})"
            )
    return stamps, idx_list


class AirePredictor:
    """Envuelve ``AireDownscaler`` cumpliendo ``WeatherPredictor`` y trazabilidad P3."""

    requires_utc_day_start: bool = True

    def __init__(
        self,
        *,
        weights_path: str | Path,
        static_override: Mapping[str, np.ndarray] | None = None,
        past_hours: int = 5,
        gfs_shape: tuple[int, int] = GFS_SHAPE,
        wrf_shape: tuple[int, int] = WRF_SHAPE,
        batch_size: int = 64,
        device: str = "cpu",
    ) -> None:
        if tuple(gfs_shape) != GFS_SHAPE or tuple(wrf_shape) != WRF_SHAPE:
            raise ValueError(
                f"AIRE solo opera sobre GFS {GFS_SHAPE} -> WRF {WRF_SHAPE}; "
                f"recibido {gfs_shape} -> {wrf_shape}"
            )

        self.weights_path = Path(weights_path)
        self.downscaler = AireDownscaler(self.weights_path, device=device)
        self.need_seq: bool = bool(self.downscaler.need_seq)
        self.min_lag_hours: int = 5 if self.need_seq else 2
        if int(past_hours) < self.min_lag_hours:
            raise ValueError(
                f"Configuración incompatible para AIRE: past_hours={past_hours} < {self.min_lag_hours} "
                f"(need_seq={self.need_seq})"
            )
        self.past_hours: int = int(past_hours)
        self.batch_size: int = int(batch_size)
        self.gfs_shape = GFS_SHAPE
        self.wrf_shape = WRF_SHAPE

        embedded_static = {
            k: np.asarray(self.downscaler.static[k], dtype=np.float32)
            for k in ("gfs_lats", "gfs_lons", "wrf_lats", "wrf_lons", "dem")
        }
        if static_override is not None:
            for coord_key in ("gfs_lats", "gfs_lons", "wrf_lats", "wrf_lons"):
                if coord_key in static_override:
                    ext = np.asarray(static_override[coord_key], dtype=np.float32)
                    if ext.shape != embedded_static[coord_key].shape or not np.allclose(
                        ext, embedded_static[coord_key], atol=1e-2
                    ):
                        raise ValueError(
                            f"Las coordenadas '{coord_key}' externas no coinciden con las estáticas embebidas de modelo_aire.pt"
                        )
        self.static: dict[str, np.ndarray] = embedded_static
        self.meta: dict[str, Any] = dict(self.downscaler.meta)
        self.last_uncertainty: np.ndarray | None = None
        self.provenance: dict[str, Any] = {
            "weights_sha256": self.downscaler.weights_sha256,
            "n_modelos": len(self.downscaler.models),
            "model_variants": sorted(set(v for v, _, _ in self.downscaler.models)),
            "need_seq": self.need_seq,
            "leaderboard_referencia": self.meta.get("leaderboard_referencia"),
            "ventana_sesgo": self.meta.get("ventana_sesgo"),
            "sesgo_hasta": self.meta.get("sesgo_hasta"),
        }

    def predict(
        self,
        x: np.ndarray,
        times: Sequence[str] | np.ndarray,
        *,
        terrain_features: np.ndarray | None = None,
        strict: bool = True,
        target_start_utc: datetime | None = None,
        target_hours: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        del terrain_features  # AIRE usa los 8 canales de terreno + estáticos embebidos en modelo_aire.pt.
        if not strict:
            raise ValueError(
                "strict=False está deshabilitado en AIRE para evitar inventar historia desde 00 UTC o lags"
            )

        x_phys = validate_physical_x(x, times, expected_grid_shape=self.gfs_shape)
        stamps_prelim = parse_times(times)
        pos_prelim = {dt: i for i, dt in enumerate(stamps_prelim)}

        explicit_indices: list[int] | None = None
        if target_start_utc is not None or target_hours is not None:
            start_dt = (
                target_start_utc.astimezone(timezone.utc)
                if target_start_utc is not None
                else stamps_prelim[self.past_hours]
            )
            if target_hours is not None:
                req_stamps = [start_dt + timedelta(hours=h) for h in range(int(target_hours))]
                missing = [format_utc_compact(dt) for dt in req_stamps if dt not in pos_prelim]
                if missing:
                    raise ValueError(
                        f"Horizonte objetivo incompleto para AIRE: faltan {len(missing)} horas (p. ej. {missing[:3]})"
                    )
                explicit_indices = [pos_prelim[dt] for dt in req_stamps]
            else:
                explicit_indices = [i for i, dt in enumerate(stamps_prelim) if dt >= start_dt]

        stamps, selected = validate_aire_temporal_context(
            times,
            past_hours=self.past_hours,
            need_seq=self.need_seq,
            target_indices=explicit_indices,
        )
        compact_times = np.asarray([format_utc_compact(dt) for dt in stamps], dtype=str)
        pred_mean, pred_std = self.downscaler.predict(
            x_phys,
            compact_times,
            horas=selected,
            batch_size=self.batch_size,
        )
        ts_out = compact_times[selected]
        y_phys = validate_y(pred_mean.astype(np.float32), ts_out, expected_grid_shape=self.wrf_shape)
        self.last_uncertainty = pred_std.astype(np.float32)
        return y_phys, ts_out
