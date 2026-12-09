"""Servicio público de inferencia ML para Vaciado Andino (contrato P2 <-> P3)."""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import logging
import os
from pathlib import Path
from threading import Lock
import time
from typing import Any, Mapping

import numpy as np

from ml.model.registry import ModelConfig, ModelRegistry
from .aire_adapter import validate_aire_temporal_context
from .contracts import GFS_SHAPE, WRF_SHAPE, WeatherPredictor, format_utc_compact, parse_times
from .grid_builder import (
    build_physical_gfs_tensor,
    build_temporal_windows,
    build_terrain_tensor,
)
from .point_extractor import (
    extract_point_series,
    group_rows_by_lima_day,
    to_p2_hour_points,
)

logger = logging.getLogger(__name__)


def _digest_array(arr: np.ndarray | None) -> str:
    if arr is None:
        return "none"
    contiguous = np.ascontiguousarray(arr)
    return hashlib.blake2b(contiguous.view(np.uint8), digest_size=16).hexdigest()


class ConvLSTMInferenceService:
    """Fachada estable para P2 con interfaz predict(gfs_grid, terrain_patch, obra_lat, obra_lng).

    Incluye caché regional en memoria reutilizable entre distintas obras que compartan
    corrida meteorológica, terreno, horizonte y versión del modelo (sin requerir Redis).
    Si no existen artefactos reales y compatibles, se inicializa con available=False.
    """

    def __init__(
        self,
        *,
        config_path: str | Path | None = None,
        config: ModelConfig | None = None,
        weights_path: str | Path | None = None,
        normalization_path: str | Path | None = None,
        static_path: str | Path | None = None,
        adapter: str | None = None,
        device: str | None = None,
        extraction_mode: str = "nearest",
        registry: ModelRegistry | None = None,
        predictor: WeatherPredictor | None = None,
        static: Mapping[str, Any] | None = None,
        model_version: str | None = None,
        cache_ttl_seconds: float = 1800.0,
        cache_max_entries: int = 4,
        raise_on_error: bool = False,
    ) -> None:
        self.available: bool = False
        self.unavailable_reason: str | None = None
        self.model_version: str | None = model_version
        self.adapter_name: str | None = adapter
        self.device: str = device or os.environ.get("KLAWPE_ML_DEVICE", "cpu")
        self.past_hours: int | None = None
        self.extraction_mode: str = extraction_mode
        self.gfs_shape: tuple[int, int] = GFS_SHAPE
        self.wrf_shape: tuple[int, int] = WRF_SHAPE
        self.predictor: WeatherPredictor | None = None
        self.static = dict(static) if static is not None else None
        self.registry = registry or ModelRegistry()
        self.provenance: dict[str, Any] = {}

        self.cache_ttl_seconds: float = float(cache_ttl_seconds)
        self.cache_max_entries: int = max(0, int(cache_max_entries))
        self._regional_cache: OrderedDict[tuple[Any, ...], tuple[float, np.ndarray, np.ndarray, float]] = OrderedDict()
        self._cache_lock = Lock()
        self._cache_hits: int = 0
        self._cache_misses: int = 0
        self.last_run_metrics: dict[str, Any] | None = None

        if predictor is not None:
            if not isinstance(predictor, WeatherPredictor):
                raise TypeError("predictor debe cumplir el protocolo WeatherPredictor")
            self.predictor = predictor
            self.past_hours = int(predictor.past_hours)
            self.provenance = {
                "model_version": self.model_version or "injected",
                "adapter": self.adapter_name or type(predictor).__name__,
                "device": self.device,
            }
            self.available = True
            return

        cfg_path = config_path or os.environ.get("KLAWPE_ML_CONFIG")

        try:
            loaded_cfg = config or self.registry.load_config(cfg_path)
            if weights_path is not None:
                loaded_cfg = loaded_cfg.with_overrides(weights_path=weights_path)
            elif os.environ.get("KLAWPE_WEIGHTS_PATH"):
                loaded_cfg = loaded_cfg.with_overrides(weights_path=os.environ["KLAWPE_WEIGHTS_PATH"])

            if normalization_path is not None:
                loaded_cfg = loaded_cfg.with_overrides(normalization_path=normalization_path)
            elif os.environ.get("KLAWPE_NORM_PATH"):
                loaded_cfg = loaded_cfg.with_overrides(normalization_path=os.environ["KLAWPE_NORM_PATH"])

            if static_path is not None:
                loaded_cfg = loaded_cfg.with_overrides(static_path=static_path)
            elif os.environ.get("KLAWPE_STATIC_PATH"):
                loaded_cfg = loaded_cfg.with_overrides(static_path=os.environ["KLAWPE_STATIC_PATH"])

            if adapter is not None:
                loaded_cfg = loaded_cfg.with_overrides(adapter=adapter)
            if model_version is not None:
                loaded_cfg = loaded_cfg.with_overrides(model_version=model_version)

            self.model_version = loaded_cfg.model_version
            self.adapter_name = loaded_cfg.adapter
            self.gfs_shape = loaded_cfg.gfs_shape
            self.wrf_shape = loaded_cfg.wrf_shape

            bundle = self.registry.load_bundle(
                loaded_cfg,
                device=self.device,
                static_override=self.static,
            )
            self.predictor = bundle.predictor
            self.static = bundle.static
            self.device = bundle.device
            self.provenance = dict(bundle.provenance)
            self.past_hours = int(bundle.predictor.past_hours)
            self.available = True
        except Exception as exc:
            self.available = False
            self.unavailable_reason = str(exc)
            logger.info("ConvLSTMInferenceService no disponible: %s", self.unavailable_reason)
            if raise_on_error:
                raise

    def clear_cache(self) -> None:
        """Limpia la caché regional en memoria."""
        with self._cache_lock:
            self._regional_cache.clear()
            self._cache_hits = 0
            self._cache_misses = 0

    def health(self) -> dict[str, Any]:
        """Estado estructurado para monitoreo y coordinación con P2."""
        with self._cache_lock:
            cache_stats = {
                "hits": self._cache_hits,
                "misses": self._cache_misses,
                "entries": len(self._regional_cache),
                "ttl_seconds": self.cache_ttl_seconds,
            }
        return {
            "available": self.available,
            "model_version": self.model_version,
            "adapter": self.adapter_name,
            "device": self.device,
            "past_hours": self.past_hours,
            "gfs_shape": list(self.gfs_shape),
            "wrf_shape": list(self.wrf_shape),
            "unavailable_reason": self.unavailable_reason,
            "provenance": dict(self.provenance),
            "cache": cache_stats,
            "last_run_metrics": dict(self.last_run_metrics) if self.last_run_metrics else None,
        }

    def _run_regional_with_cache(
        self,
        x_phys: np.ndarray,
        times: np.ndarray,
        terrain_features: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, bool, float]:
        assert self.predictor is not None
        times_digest = hashlib.blake2b(
            "|".join(str(t) for t in times).encode("utf-8"),
            digest_size=16,
        ).hexdigest()
        key = (
            self.model_version,
            self.adapter_name,
            self.provenance.get("weights_sha256"),
            self.device,
            times_digest,
            _digest_array(x_phys),
            _digest_array(terrain_features),
        )

        now_mono = time.monotonic()
        if self.cache_max_entries > 0 and self.cache_ttl_seconds > 0:
            with self._cache_lock:
                entry = self._regional_cache.get(key)
                if entry is not None:
                    created_at, y_cached, ts_cached, _ = entry
                    if (now_mono - created_at) < self.cache_ttl_seconds:
                        self._regional_cache.move_to_end(key)
                        self._cache_hits += 1
                        return y_cached, ts_cached, True, 0.0
                    del self._regional_cache[key]

        t0 = time.perf_counter()
        y_grid, ts_out = self.predictor.predict(
            x_phys,
            times,
            terrain_features=terrain_features,
            strict=True,
        )
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        if self.cache_max_entries > 0 and self.cache_ttl_seconds > 0:
            with self._cache_lock:
                self._cache_misses += 1
                self._regional_cache[key] = (time.monotonic(), y_grid, ts_out, inference_ms)
                while len(self._regional_cache) > self.cache_max_entries:
                    self._regional_cache.popitem(last=False)
        else:
            with self._cache_lock:
                self._cache_misses += 1

        return y_grid, ts_out, False, inference_ms

    def _run_point_inference(
        self,
        gfs_grid: dict,
        terrain_patch: dict | None,
        obra_lat: float,
        obra_lng: float,
    ) -> tuple[dict, list[dict], dict[str, Any]]:
        if not self.available or self.predictor is None:
            raise RuntimeError(
                f"Modelo ML no disponible ({self.unavailable_reason or 'sin artefactos cargados'})"
            )

        t_total_start = time.perf_counter()
        built = build_physical_gfs_tensor(
            gfs_grid,
            expected_grid_shape=self.gfs_shape,
            static=self.static,
        )
        terrain_features = build_terrain_tensor(
            terrain_patch,
            static=self.static,
            expected_wrf_shape=self.wrf_shape,
        )

        # Validación previa estricta de contexto temporal antes de invocar o reutilizar inferencia.
        _, expected_ts = build_temporal_windows(
            built.x,
            built.times,
            past_hours=self.predictor.past_hours,
            strict=True,
            target_start_utc=built.target_start_utc,
            target_hours=built.target_hours,
            expected_grid_shape=self.gfs_shape,
        )

        if getattr(self.predictor, "requires_utc_day_start", False):
            pos_built = {dt: idx for idx, dt in enumerate(parse_times(built.times))}
            expected_idx = [pos_built[dt] for dt in parse_times(expected_ts)]
            validate_aire_temporal_context(
                built.times,
                past_hours=self.predictor.past_hours,
                need_seq=bool(getattr(self.predictor, "need_seq", False)),
                target_indices=expected_idx,
            )

        y_grid, ts_out, cache_hit, inference_ms = self._run_regional_with_cache(
            built.x,
            built.times,
            terrain_features,
        )

        # Si la corrida regional tiene más horas que el horizonte objetivo (p. ej. caché multi-horizonte),
        # recortamos exactamente a expected_ts sin reejecutar el modelo.
        if built.target_start_utc is not None or built.target_hours is not None:
            index_by_ts = {format_utc_compact(dt): idx for idx, dt in enumerate(parse_times(ts_out))}
            expected_compact = np.asarray(
                [format_utc_compact(dt) for dt in parse_times(expected_ts)],
                dtype=str,
            )
            keep_indices = [index_by_ts[ts] for ts in expected_compact if ts in index_by_ts]
            if len(keep_indices) != len(expected_compact):
                raise RuntimeError("El adaptador no devolvió todas las horas del horizonte esperado")
            y_grid = y_grid[keep_indices]
            ts_out = expected_compact

        wrf_lats = (
            terrain_patch["wrf_lats"]
            if terrain_patch is not None and "wrf_lats" in terrain_patch
            else (self.static["wrf_lats"] if self.static is not None else None)
        )
        wrf_lons = (
            terrain_patch["wrf_lons"]
            if terrain_patch is not None and "wrf_lons" in terrain_patch
            else (self.static["wrf_lons"] if self.static is not None else None)
        )
        if wrf_lats is None or wrf_lons is None:
            raise ValueError(
                "Se requieren coordenadas wrf_lats y wrf_lons (en static.npz o terrain_patch) "
                "para extraer la serie de la obra"
            )

        dem = (
            terrain_patch["dem"]
            if terrain_patch is not None and "dem" in terrain_patch
            else (self.static["dem"] if self.static is not None else None)
        )

        t_ext_start = time.perf_counter()
        cell, rows = extract_point_series(
            y_grid,
            ts_out,
            wrf_lats,
            wrf_lons,
            float(obra_lat),
            float(obra_lng),
            dem=dem,
            mode=self.extraction_mode,
        )
        extraction_ms = round((time.perf_counter() - t_ext_start) * 1000.0, 3)
        total_ms = round((time.perf_counter() - t_total_start) * 1000.0, 3)
        run_meta = {
            "cache_hit": cache_hit,
            "inference_ms": inference_ms,
            "extraction_ms": extraction_ms,
            "total_ms": total_ms,
            "horizon_hours": len(rows),
            "model_version": self.model_version,
            "device": self.device,
        }
        self.last_run_metrics = run_meta
        return cell, rows, run_meta

    def predict(
        self,
        gfs_grid: dict,
        terrain_patch: dict | None,
        obra_lat: float,
        obra_lng: float,
    ) -> list[dict]:
        """Ejecuta inferencia ML y retorna [{'h': int, 't': float, 'rh': float, 'w': float}, ...]."""
        _, rows, _ = self._run_point_inference(gfs_grid, terrain_patch, obra_lat, obra_lng)
        return to_p2_hour_points(rows)

    def predict_days(
        self,
        gfs_grid: dict,
        terrain_patch: dict | None,
        obra_lat: float,
        obra_lng: float,
        *,
        expected_days: int | None = 3,
        require_complete_days: bool = True,
    ) -> dict[str, Any]:
        """Helper extendido para P2 que agrupa los días locales en Lima (p. ej. 3 x 24h) + procedencia."""
        cell, rows, run_meta = self._run_point_inference(gfs_grid, terrain_patch, obra_lat, obra_lng)
        days = group_rows_by_lima_day(
            rows,
            expected_days=expected_days,
            require_complete_days=require_complete_days,
        )
        elapsed_count = sum(1 for r in rows if r.get("is_elapsed"))
        forecast_count = len(rows) - elapsed_count
        return {
            "model_version": self.model_version,
            "adapter": self.adapter_name,
            "provenance": dict(self.provenance),
            "cache_hit": run_meta["cache_hit"],
            "inference_ms": run_meta["inference_ms"],
            "total_ms": run_meta["total_ms"],
            "cell": cell,
            "days": days,
            "coverage_summary": {
                "total_hours": len(rows),
                "elapsed_hours": elapsed_count,
                "forecast_hours": forecast_count,
            },
            "limitations": [
                "Estimación sobre celda WRF de 3 km, no microclima puntual exacto",
                "Viento modelado a 10 m de altura sobre superficie",
                "No predice lluvia, radiación solar ni nubosidad",
            ],
        }
