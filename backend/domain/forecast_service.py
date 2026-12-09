from __future__ import annotations

import asyncio
import logging
import os
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Union

import numpy as np

from backend.api.schemas import ForecastRequest, ForecastResponse, ForecastDay, HourPoint
from backend.infrastructure.cache import InMemoryCache
from backend.infrastructure.redis_cache import (
    CacheProtocol,
    InMemoryCacheAdapter,
    RedisCache,
    RedisCacheAdapter,
)
from backend.ml.inference.service import ConvLSTMInferenceService


logger = logging.getLogger("vaciado.forecast")

TZ = "America/Lima"
# Perú no tiene horario de verano: UTC-5 todo el año.
LIMA_TZ = timezone(timedelta(hours=-5))
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
HOURS_PER_DAY = 24
FORECAST_DAYS = 3


def _truthy(value: Optional[str]) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


class ForecastService:
    """Orquesta Open-Meteo + caché (Redis/InMemory) + fallback + modelo ML AIRE."""

    def __init__(
        self,
        cache: Union[InMemoryCache, RedisCache, CacheProtocol, None] = None,
        redis_url: str | None = None,
        ml_service: ConvLSTMInferenceService | None = None,
    ):
        # Cache: si se pasa explícito se usa; si no, Redis si hay URL, sino InMemory.
        if cache is not None:
            if isinstance(cache, RedisCache):
                self.cache: CacheProtocol = RedisCacheAdapter(cache)
            elif isinstance(cache, InMemoryCache):
                self.cache = InMemoryCacheAdapter(cache)
            else:
                self.cache = cache  # ya cumple CacheProtocol
        elif redis_url or os.getenv("REDIS_URL"):
            logger.info("Usando RedisCache (url=%s)", redis_url or os.getenv("REDIS_URL"))
            self.cache = RedisCacheAdapter(RedisCache(url=redis_url))
        else:
            logger.info("Usando InMemoryCache (sin REDIS_URL)")
            self.cache = InMemoryCacheAdapter(InMemoryCache(ttl_seconds=30 * 60))

        # El grid 3x3 y downscaling ML solo se ejecutan si ENABLE_ML_GRID=1.
        self.enable_ml_grid = _truthy(os.getenv("ENABLE_ML_GRID"))
        self.ml_service = ml_service or ConvLSTMInferenceService()
        self._gfs_grid_lock = asyncio.Lock()
        self._gfs_grid_cache: tuple[str, float, dict] | None = None

    def _is_in_ml_coverage(self, lat: float, lng: float) -> bool:
        """Verifica si la coordenada está dentro del dominio de cobertura WRF/AIRE."""
        if not self.ml_service or not self.ml_service.available or not self.ml_service.static:
            return False
        wrf_lats = self.ml_service.static.get("wrf_lats")
        wrf_lons = self.ml_service.static.get("wrf_lons")
        if wrf_lats is None or wrf_lons is None:
            return False
        lat_min, lat_max = float(np.min(wrf_lats)), float(np.max(wrf_lats))
        lng_min, lng_max = float(np.min(wrf_lons)), float(np.max(wrf_lons))
        return lat_min <= lat <= lat_max and lng_min <= lng <= lng_max

    # ─── API principal ───────────────────────────────────────────────
    async def get(self, req: ForecastRequest) -> ForecastResponse:
        """Main entry: cache → Open-Meteo → fallback → response."""
        dates = self._today_dates()

        # 1. Cache
        cached_data = await self.cache.get_multi(req.lat, req.lng, req.alt, dates)
        if all(cached_data.get(d) for d in dates):
            logger.info(
                "cache HIT lat=%.3f lng=%.3f alt=%.0f (%d días)",
                req.lat, req.lng, req.alt, len(dates),
            )
            return self._from_cache(cached_data, dates)

        logger.info(
            "cache MISS lat=%.3f lng=%.3f alt=%.0f",
            req.lat, req.lng, req.alt,
        )

        # 2. Open-Meteo
        try:
            days, forecast_status = await self._fetch_om(req)
        except Exception as exc:  # noqa: BLE001 - orquestación con fallback
            logger.warning("Open-Meteo falló (%s); usando fallback", exc)
            if any(cached_data.get(d) for d in dates):
                return await self._from_partial_cache(cached_data, dates, req.alt)
            return await self._demo_fallback(req.alt)

        # 3. Construir respuesta y cachear
        issued_at = datetime.now(LIMA_TZ).isoformat()
        source_local = (
            f"Modelo AIRE ({self.ml_service.model_version}), downscaling 3 km"
            if forecast_status == "ml"
            else self._source_local(req.alt)
        )
        cache_payload: Dict[str, Dict[str, Any]] = {}
        for day in days:
            cache_payload[day.date] = {
                "date": day.date,
                "local": [h.model_dump() for h in day.local],
                "gfs": [h.model_dump() for h in day.gfs],
                "issued_at": issued_at,
                "status": forecast_status,
                "source_local": source_local,
                "source_gfs": self._source_gfs(),
            }

        try:
            await self.cache.set_multi(req.lat, req.lng, req.alt, cache_payload)
        except Exception as exc:  # noqa: BLE001 - cache best-effort
            logger.warning("No se pudo escribir en caché: %s", exc)

        return ForecastResponse(
            days=days,
            issued_at=issued_at,
            status=forecast_status,
            source_local=source_local,
            source_gfs=self._source_gfs(),
        )

    # ─── Open-Meteo ──────────────────────────────────────────────────
    async def _fetch_om(self, req: ForecastRequest) -> tuple[List[ForecastDay], str]:
        """Obtiene 3 días de Open-Meteo. Si ENABLE_ML_GRID=1 y en cobertura, aplica downscaling ML AIRE."""
        import httpx

        lat, lng, alt = req.lat, req.lng, req.alt
        url_point = (
            f"{OPEN_METEO_URL}?"
            f"latitude={lat}&longitude={lng}"
            f"&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m"
            f"&wind_speed_unit=kmh"
            f"&timezone={TZ}&forecast_days={FORECAST_DAYS}&elevation={alt}"
        )
        url_gfs_point = (
            f"{OPEN_METEO_URL}?"
            f"latitude={lat}&longitude={lng}&models=gfs_global"
            f"&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m"
            f"&wind_speed_unit=kmh&timezone={TZ}&forecast_days={FORECAST_DAYS}"
        )

        use_ml = (
            self.enable_ml_grid
            and self.ml_service is not None
            and self.ml_service.available
            and self._is_in_ml_coverage(lat, lng)
        )

        async with httpx.AsyncClient(timeout=httpx.Timeout(45.0, connect=10.0)) as client:
            point_resp, gfs_resp = await asyncio.gather(
                client.get(url_point),
                client.get(url_gfs_point),
            )
            point_resp.raise_for_status()
            gfs_resp.raise_for_status()
            local_days = self._parse_days(point_resp.json()["hourly"])
            gfs_days = self._parse_days(gfs_resp.json()["hourly"])
            if len(local_days) != FORECAST_DAYS or len(gfs_days) != FORECAST_DAYS:
                raise ValueError("Open-Meteo no devolvió series locales y GFS completas")

            days = self._attach_gfs_days(local_days, gfs_days)
            if use_ml:
                try:
                    gfs_grid = await self._fetch_gfs_grid_17x13(client)
                    ml_points = self.ml_service.predict(gfs_grid, None, lat, lng)
                    days = self._build_ml_days(local_days, gfs_days, ml_points)
                    return days, "ml"
                except Exception:  # noqa: BLE001
                    logger.exception("Downscaling ML AIRE falló; usando Open-Meteo directo")

        return days, "live"

    async def _fetch_gfs_grid_17x13(self, client: Any) -> dict:
        cache_key = datetime.now(LIMA_TZ).date().isoformat()
        cached = self._gfs_grid_cache
        if cached and cached[0] == cache_key and cached[1] > time.monotonic():
            return cached[2]

        async with self._gfs_grid_lock:
            cached = self._gfs_grid_cache
            if cached and cached[0] == cache_key and cached[1] > time.monotonic():
                return cached[2]
            grid = await self._download_gfs_grid_17x13(client)
            self._gfs_grid_cache = (cache_key, time.monotonic() + 30 * 60, grid)
            return grid

    async def _download_gfs_grid_17x13(self, client: Any) -> dict:
        """Obtiene la grilla GFS 17x13 (221 puntos) desde Open-Meteo en solicitudes paralelas."""
        if not self.ml_service or not self.ml_service.static:
            raise ValueError("Metadatos estáticos del modelo ML no disponibles")

        gfs_lats = self.ml_service.static["gfs_lats"].tolist()
        gfs_lons = self.ml_service.static["gfs_lons"].tolist()

        coords = [(lat, lon) for lat in gfs_lats for lon in gfs_lons]
        chunks = [coords[i : i + 50] for i in range(0, len(coords), 50)]

        today_lima_00 = datetime.now(LIMA_TZ).replace(hour=0, minute=0, second=0, microsecond=0)
        today_lima_00_utc = today_lima_00.astimezone(timezone.utc)
        first_utc_day_00 = today_lima_00_utc

        start_str = first_utc_day_00.strftime("%Y-%m-%d")
        end_utc = today_lima_00_utc + timedelta(hours=71)
        end_str = end_utc.strftime("%Y-%m-%d")

        async def fetch_chunk(chunk: list[tuple[float, float]]) -> list[dict]:
            lats_str = ",".join(str(c[0]) for c in chunk)
            lons_str = ",".join(str(c[1]) for c in chunk)
            url = (
                f"{OPEN_METEO_URL}?"
                f"latitude={lats_str}&longitude={lons_str}"
                f"&models=gfs_global"
                f"&hourly=temperature_2m,relative_humidity_2m,wind_u_component_10m,wind_v_component_10m"
                f"&wind_speed_unit=ms&timezone=GMT"
                f"&start_date={start_str}&end_date={end_str}"
            )
            r = await client.get(url)
            r.raise_for_status()
            res_json = r.json()
            if isinstance(res_json, dict):
                return [res_json]
            return res_json

        chunk_results = await asyncio.gather(*(fetch_chunk(ch) for ch in chunks))
        all_responses: list[dict] = []
        for cr in chunk_results:
            all_responses.extend(cr)

        times_raw = all_responses[0]["hourly"]["time"]
        times_utc = [t.replace("-", "").replace(":", "").replace("T", "")[:10] for t in times_raw]
        n_steps = len(times_raw)

        t_grid = np.zeros((n_steps, len(gfs_lats), len(gfs_lons)), dtype=np.float32)
        rh_grid = np.zeros((n_steps, len(gfs_lats), len(gfs_lons)), dtype=np.float32)
        u_grid = np.zeros((n_steps, len(gfs_lats), len(gfs_lons)), dtype=np.float32)
        v_grid = np.zeros((n_steps, len(gfs_lats), len(gfs_lons)), dtype=np.float32)

        idx = 0
        for i, lat in enumerate(gfs_lats):
            for j, lon in enumerate(gfs_lons):
                h = all_responses[idx]["hourly"]
                t_grid[:, i, j] = h["temperature_2m"]
                rh_grid[:, i, j] = h["relative_humidity_2m"]
                u_grid[:, i, j] = h["wind_u_component_10m"]
                v_grid[:, i, j] = h["wind_v_component_10m"]
                idx += 1

        return {
            "lat": gfs_lats,
            "lng": gfs_lons,
            "times": times_utc,
            "forecast_start": today_lima_00_utc.isoformat(),
            "forecast_hours": 72,
            "t": t_grid,
            "rh": rh_grid,
            "u": u_grid,
            "v": v_grid,
            "t_unit": "C",
        }

    def _attach_gfs_days(
        self, local_days: List[ForecastDay], gfs_days: List[ForecastDay]
    ) -> List[ForecastDay]:
        if len(local_days) != len(gfs_days):
            raise ValueError("Las series local y GFS deben cubrir los mismos días")
        return [
            ForecastDay(date=local.date, local=local.local, gfs=gfs.local)
            for local, gfs in zip(local_days, gfs_days)
        ]

    def _build_ml_days(
        self,
        local_days: List[ForecastDay],
        gfs_days: List[ForecastDay],
        ml_points: list[dict],
    ) -> List[ForecastDay]:
        """Reemplaza la serie 'local' con las predicciones downscaled del modelo AIRE."""
        expected_points = len(local_days) * HOURS_PER_DAY
        if len(ml_points) != expected_points:
            raise ValueError(f"AIRE devolvió {len(ml_points)} puntos; se esperaban {expected_points}")

        ml_days: List[ForecastDay] = []
        for d_idx, (local_day, gfs_day) in enumerate(zip(local_days, gfs_days)):
            start = d_idx * HOURS_PER_DAY
            end = start + HOURS_PER_DAY
            day_points = ml_points[start:end]
            local_hours = [
                HourPoint(
                    h=pt["h"],
                    t=round(float(pt["t"]), 1),
                    rh=round(float(pt["rh"]), 1),
                    w=round(float(pt["w"]), 1),
                )
                for pt in day_points
            ]

            ml_days.append(
                ForecastDay(
                    date=gfs_day.date,
                    local=local_hours,
                    gfs=gfs_day.gfs,
                )
            )
        return ml_days

    def _parse_days(self, hourly: Dict[str, Any]) -> List[ForecastDay]:
        """Agrupa las horas en días reales usando el índice y la serie temporal.

        Open-Meteo con timezone=America/Lima devuelve 72 h empezando en la
        medianoche local; por día se toman las 24 horas correspondientes.
        """
        times = hourly.get("time") or []
        temps = hourly.get("temperature_2m") or []
        rhs = hourly.get("relative_humidity_2m") or []
        winds = hourly.get("wind_speed_10m") or []
        total = min(len(temps), len(rhs), len(winds))

        days: List[ForecastDay] = []
        for day_idx in range(FORECAST_DAYS):
            start = day_idx * HOURS_PER_DAY
            if start >= total:
                break
            date = (
                times[start][:10]
                if len(times) > start and times[start]
                else (datetime.now(LIMA_TZ) + timedelta(days=day_idx)).strftime("%Y-%m-%d")
            )
            hours: List[HourPoint] = []
            for h in range(HOURS_PER_DAY):
                i = start + h
                if i >= total:
                    break
                hours.append(
                    HourPoint(h=h, t=float(temps[i]), rh=float(rhs[i]), w=float(winds[i]))
                )
            if not hours:
                continue
            # Rellenar hasta 24 h repitiendo la última muestra (contrato estable).
            while len(hours) < HOURS_PER_DAY:
                last = hours[-1]
                hours.append(HourPoint(h=len(hours), t=last.t, rh=last.rh, w=last.w))

            gfs = [HourPoint(h=x.h, t=x.t, rh=x.rh, w=x.w) for x in hours]
            days.append(ForecastDay(date=date, local=hours, gfs=gfs))

        return days

    async def _fetch_grid(
        self, client: "Any", lat: float, lng: float, alt: float
    ) -> dict:
        """Grid 3x3 (~15 km) alrededor del punto para el futuro ConvLSTM.

        Se consulta en paralelo. Si un punto falla, se rellena con NaN.
        """
        offsets = [
            (0.0, 0.0),
            (-0.05, 0.0), (0.05, 0.0), (0.0, -0.05), (0.0, 0.05),
            (-0.05, -0.05), (-0.05, 0.05), (0.05, -0.05), (0.05, 0.05),
        ]

        async def fetch_point(pt_lat: float, pt_lng: float) -> Dict[str, List[float]]:
            url = (
                f"{OPEN_METEO_URL}?"
                f"latitude={pt_lat}&longitude={pt_lng}"
                f"&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m"
                f"&wind_speed_unit=kmh&timezone={TZ}"
                f"&forecast_days={FORECAST_DAYS}&elevation={alt}"
            )
            r = await client.get(url)
            r.raise_for_status()
            h = r.json()["hourly"]
            return {
                "t": h["temperature_2m"][:72],
                "rh": h["relative_humidity_2m"][:72],
                "w": h["wind_speed_10m"][:72],
            }

        results = await asyncio.gather(
            *(fetch_point(lat + dlat, lng + dlng) for dlat, dlng in offsets),
            return_exceptions=True,
        )

        data: Dict[str, List[List[float]]] = {"t": [], "rh": [], "w": []}
        for result in results:
            if isinstance(result, Exception):
                nan_row = [float("nan")] * 72
                data["t"].append(nan_row)
                data["rh"].append(list(nan_row))
                data["w"].append(list(nan_row))
            else:
                data["t"].append(result["t"])
                data["rh"].append(result["rh"])
                data["w"].append(result["w"])

        return {
            "points": len(offsets),
            "hours": 72,
            "variables": ["t", "rh", "w"],
            "data": data,
            "meta": {
                "center_lat": lat,
                "center_lng": lng,
                "alt": alt,
                "offsets": offsets,
            },
        }

    # ─── Reconstrucción desde caché ──────────────────────────────────
    def _from_cache(
        self, cached_data: Dict[str, Optional[Dict[str, Any]]], dates: List[str]
    ) -> ForecastResponse:
        days = [self._day_from_cache(d, cached_data[d]) for d in dates]
        first = cached_data[dates[0]] or {}
        return ForecastResponse(
            days=days,
            issued_at=first.get("issued_at", datetime.now(LIMA_TZ).isoformat()),
            status="cache",
            source_local=first.get("source_local", self._source_local(0)),
            source_gfs=first.get("source_gfs", self._source_gfs()),
        )

    async def _from_partial_cache(
        self,
        cached_data: Dict[str, Optional[Dict[str, Any]]],
        dates: List[str],
        alt: float,
    ) -> ForecastResponse:
        """Reconstruye response desde caché parcial; días faltantes → demo."""
        demo = await self._demo_fallback(alt)
        demo_by_date = {d.date: d for d in demo.days}

        days: List[ForecastDay] = []
        for d in dates:
            c = cached_data.get(d)
            if c:
                days.append(self._day_from_cache(d, c))
            else:
                days.append(demo_by_date.get(d, demo.days[0]))

        return ForecastResponse(
            days=days,
            issued_at=datetime.now(LIMA_TZ).isoformat(),
            status="cache",
            source_local="Caché parcial + demo",
            source_gfs="Caché parcial + demo",
        )

    def _day_from_cache(self, date: str, c: Dict[str, Any]) -> ForecastDay:
        local = [HourPoint(**h) for h in c["local"]]
        gfs = [HourPoint(**h) for h in c["gfs"]]
        return ForecastDay(date=date, local=local, gfs=gfs)

    # ─── Fallback offline ────────────────────────────────────────────
    async def _demo_fallback(self, alt: float) -> ForecastResponse:
        """Datos de demostración cuando no hay conexión al servicio meteorológico."""
        T = [3, 2, 2, 1, 1, 1, 2, 4, 7, 10, 12, 14, 16, 17, 17, 16, 14, 12, 9, 7, 6, 5, 4, 3]
        RH = [82, 84, 85, 86, 87, 87, 84, 78, 70, 64, 58, 52, 46, 40, 34, 30, 36, 44, 55, 64, 70, 75, 78, 80]
        W = [3, 3, 2, 2, 2, 2, 3, 3, 4, 5, 6, 8, 12, 16, 20, 24, 20, 14, 9, 6, 5, 4, 4, 3]

        dT = [0, -1.5, 1]
        dW = [1, 1.5, 0.8]
        dR = [0, 8, -8]

        days: List[ForecastDay] = []
        for day_idx, date in enumerate(self._today_dates()):
            local: List[HourPoint] = []
            for h in range(HOURS_PER_DAY):
                local.append(
                    HourPoint(
                        h=h,
                        t=round(T[h] + dT[day_idx] - (alt - 3120) * 0.0065, 1),
                        rh=max(15.0, min(98.0, float(RH[h] + dR[day_idx]))),
                        w=float(round(W[h] * dW[day_idx])),
                    )
                )
            gfs = [HourPoint(h=x.h, t=x.t, rh=x.rh, w=x.w) for x in local]
            days.append(ForecastDay(date=date, local=local, gfs=gfs))

        return ForecastResponse(
            days=days,
            issued_at=datetime.now(LIMA_TZ).isoformat(),
            status="demo",
            source_local="Datos de demostración (sin conexión al servicio meteorológico)",
            source_gfs="Datos de demostración",
        )

    # ─── Utilidades ──────────────────────────────────────────────────
    @staticmethod
    def _today_dates() -> List[str]:
        now = datetime.now(LIMA_TZ)
        return [
            (now + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(FORECAST_DAYS)
        ]

    @staticmethod
    def _source_local(alt: float) -> str:
        return f"Open-Meteo, corregido a {round(alt)} m s.n.m."

    @staticmethod
    def _source_gfs() -> str:
        return "GFS (NOAA) vía Open-Meteo, punto de malla"
