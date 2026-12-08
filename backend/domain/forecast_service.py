from __future__ import annotations

import asyncio
import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Union

from backend.api.schemas import ForecastRequest, ForecastResponse, ForecastDay, HourPoint
from backend.infrastructure.cache import InMemoryCache
from backend.infrastructure.redis_cache import (
    CacheProtocol,
    InMemoryCacheAdapter,
    RedisCache,
    RedisCacheAdapter,
)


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
    """Orquesta Open-Meteo + caché (Redis/InMemory) + fallback + futuro ML."""

    def __init__(
        self,
        cache: Union[InMemoryCache, RedisCache, CacheProtocol, None] = None,
        redis_url: str | None = None,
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

        # El grid 3x3 solo se pide cuando el modelo ML está habilitado.
        self.enable_ml_grid = _truthy(os.getenv("ENABLE_ML_GRID"))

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
            days = await self._fetch_om(req)
        except Exception as exc:  # noqa: BLE001 - orquestación con fallback
            logger.warning("Open-Meteo falló (%s); usando fallback", exc)
            if any(cached_data.get(d) for d in dates):
                return await self._from_partial_cache(cached_data, dates, req.alt)
            return await self._demo_fallback(req.alt)

        # 3. Construir respuesta y cachear
        issued_at = datetime.now(LIMA_TZ).isoformat()
        cache_payload: Dict[str, Dict[str, Any]] = {}
        for day in days:
            cache_payload[day.date] = {
                "date": day.date,
                "local": [h.model_dump() for h in day.local],
                "gfs": [h.model_dump() for h in day.gfs],
                "issued_at": issued_at,
                "status": "live",
                "source_local": self._source_local(req.alt),
                "source_gfs": self._source_gfs(),
            }

        try:
            await self.cache.set_multi(req.lat, req.lng, req.alt, cache_payload)
        except Exception as exc:  # noqa: BLE001 - cache best-effort
            logger.warning("No se pudo escribir en caché: %s", exc)

        return ForecastResponse(
            days=days,
            issued_at=issued_at,
            status="live",
            source_local=self._source_local(req.alt),
            source_gfs=self._source_gfs(),
        )

    # ─── Open-Meteo ──────────────────────────────────────────────────
    async def _fetch_om(self, req: ForecastRequest) -> List[ForecastDay]:
        """Obtiene 3 días de Open-Meteo. El grid ML es opcional (ENABLE_ML_GRID)."""
        import httpx

        lat, lng, alt = req.lat, req.lng, req.alt
        url_point = (
            f"{OPEN_METEO_URL}?"
            f"latitude={lat}&longitude={lng}"
            f"&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m"
            f"&wind_speed_unit=kmh"
            f"&timezone={TZ}&forecast_days={FORECAST_DAYS}&elevation={alt}"
        )

        async with httpx.AsyncClient(timeout=10.0) as client:
            if self.enable_ml_grid:
                # Grid y punto en paralelo; el grid se descarta si el ML no lo usa.
                point_resp, _grid = await asyncio.gather(
                    client.get(url_point),
                    self._fetch_grid(client, lat, lng, alt),
                )
            else:
                point_resp = await client.get(url_point)

        point_resp.raise_for_status()
        days = self._parse_days(point_resp.json()["hourly"])
        if not days:
            raise ValueError("Open-Meteo no devolvió datos horarios utilizables")
        return days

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
