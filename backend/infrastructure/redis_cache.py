from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional, Protocol, runtime_checkable

import redis.asyncio as redis


class RedisCache:
    """Caché Redis con TTL 30 min. Key: va:fc:{lat:.3f},{lng:.3f},{int(alt)}:{date}"""

    def __init__(
        self,
        url: str | None = None,
        ttl_seconds: int = 30 * 60,  # 30 min = 1800 segundos
    ):
        self.ttl = ttl_seconds
        self.url = url or os.getenv("REDIS_URL", "redis://localhost:6379/0")
        self._client: redis.Redis | None = None

    async def _get_client(self) -> redis.Redis:
        if self._client is None:
            self._client = redis.from_url(self.url, decode_responses=True)
        return self._client

    def _make_key(self, lat: float, lng: float, alt: float, date: str) -> str:
        """Key format: va:fc:{lat:.3f},{lng:.3f},{int(alt)}:{date}"""
        return f"va:fc:{lat:.3f},{lng:.3f},{int(round(alt))}:{date}"

    async def get(self, lat: float, lng: float, alt: float, date: str) -> Optional[Dict[str, Any]]:
        """Obtiene datos del caché para una fecha específica."""
        try:
            client = await self._get_client()
            key = self._make_key(lat, lng, alt, date)
            data = await client.get(key)
            if data:
                return json.loads(data)
        except Exception:
            # Silencioso: si Redis falla, se comporta como cache miss
            pass
        return None

    async def set(
        self, lat: float, lng: float, alt: float, date: str, value: Dict[str, Any]
    ) -> None:
        """Guarda datos en caché con TTL 30 min."""
        try:
            client = await self._get_client()
            key = self._make_key(lat, lng, alt, date)
            await client.setex(key, self.ttl, json.dumps(value))
        except Exception:
            # Silencioso: si Redis falla, simplemente no se cachea
            pass

    async def get_multi(
        self, lat: float, lng: float, alt: float, dates: list[str]
    ) -> Dict[str, Optional[Dict[str, Any]]]:
        """Obtiene múltiples fechas de una vez (pipeline)."""
        result: Dict[str, Optional[Dict[str, Any]]] = {}
        try:
            client = await self._get_client()
            keys = [self._make_key(lat, lng, alt, d) for d in dates]
            pipe = client.mget(keys)
            values = await pipe
            for date, val in zip(dates, values):
                result[date] = json.loads(val) if val else None
        except Exception:
            result = {d: None for d in dates}
        return result

    async def set_multi(
        self, lat: float, lng: float, alt: float, data: Dict[str, Dict[str, Any]]
    ) -> None:
        """Guarda múltiples fechas de una vez (pipeline)."""
        try:
            client = await self._get_client()
            pipe = client.pipeline()
            for date, value in data.items():
                key = self._make_key(lat, lng, alt, date)
                pipe.setex(key, self.ttl, json.dumps(value))
            await pipe.execute()
        except Exception:
            pass

    async def close(self) -> None:
        if self._client:
            try:
                await self._client.aclose()
            except AttributeError:  # versiones antiguas de redis-py
                await self._client.close()
            self._client = None


# ─── Interfaz común de caché ─────────────────────────────────────────
@runtime_checkable
class CacheProtocol(Protocol):
    """Protocolo común para que ForecastService funcione con ambos caches."""

    async def get_forecast(self, lat: float, lng: float, alt: float, date: str) -> Optional[Dict[str, Any]]:
        ...

    async def set_forecast(
        self, lat: float, lng: float, alt: float, date: str, value: Dict[str, Any]
    ) -> None:
        ...

    async def get_multi(
        self, lat: float, lng: float, alt: float, dates: list[str]
    ) -> Dict[str, Optional[Dict[str, Any]]]:
        ...

    async def set_multi(
        self, lat: float, lng: float, alt: float, data: Dict[str, Dict[str, Any]]
    ) -> None:
        ...


class RedisCacheAdapter(CacheProtocol):
    """Adapter para que RedisCache cumpla CacheProtocol."""

    def __init__(self, redis_cache: RedisCache):
        self.redis = redis_cache

    async def get_forecast(self, lat: float, lng: float, alt: float, date: str) -> Optional[Dict[str, Any]]:
        return await self.redis.get(lat, lng, alt, date)

    async def set_forecast(
        self, lat: float, lng: float, alt: float, date: str, value: Dict[str, Any]
    ) -> None:
        await self.redis.set(lat, lng, alt, date, value)

    async def get_multi(
        self, lat: float, lng: float, alt: float, dates: list[str]
    ) -> Dict[str, Optional[Dict[str, Any]]]:
        return await self.redis.get_multi(lat, lng, alt, dates)

    async def set_multi(
        self, lat: float, lng: float, alt: float, data: Dict[str, Dict[str, Any]]
    ) -> None:
        await self.redis.set_multi(lat, lng, alt, data)


class InMemoryCacheAdapter(CacheProtocol):
    """Adapter para InMemoryCache (mantiene compatibilidad)."""

    def __init__(self, cache):
        self.cache = cache

    def _make_key(self, lat: float, lng: float, alt: float) -> str:
        # Mismo formato lógico que RedisCache: va:fc:{lat},{lng},{alt}
        return f"va:fc:{lat:.3f},{lng:.3f},{int(round(alt))}"

    async def get_forecast(self, lat: float, lng: float, alt: float, date: str) -> Optional[Dict[str, Any]]:
        key = self._make_key(lat, lng, alt)
        data = self.cache.get(key)
        if data and data.get("days", {}).get(date):
            return data["days"][date]
        return None

    async def set_forecast(
        self, lat: float, lng: float, alt: float, date: str, value: Dict[str, Any]
    ) -> None:
        key = self._make_key(lat, lng, alt)
        existing = self.cache.get(key) or {"days": {}, "issued_at": value.get("issued_at")}
        existing["days"][date] = {**value, "date": date}
        self.cache.set(key, existing)

    async def get_multi(
        self, lat: float, lng: float, alt: float, dates: list[str]
    ) -> Dict[str, Optional[Dict[str, Any]]]:
        key = self._make_key(lat, lng, alt)
        data = self.cache.get(key)
        result: Dict[str, Optional[Dict[str, Any]]] = {}
        if data and "days" in data:
            for d in dates:
                result[d] = data["days"].get(d)
        else:
            for d in dates:
                result[d] = None
        return result

    async def set_multi(
        self, lat: float, lng: float, alt: float, data: Dict[str, Dict[str, Any]]
    ) -> None:
        key = self._make_key(lat, lng, alt)
        existing = self.cache.get(key) or {"days": {}, "issued_at": None}
        # Usar el issued_at del primer elemento
        first_key = next(iter(data))
        if existing.get("issued_at") is None:
            existing["issued_at"] = data[first_key].get("issued_at")
        for date, value in data.items():
            existing["days"][date] = {**value, "date": date}
        self.cache.set(key, existing)