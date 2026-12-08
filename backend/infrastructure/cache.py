from __future__ import annotations

from typing import Optional, Dict, Any
import time


class InMemoryCache:
    """Caché simple en memoria con TTL. Stretch: reemplazar por Redis."""

    def __init__(self, ttl_seconds: int = 30 * 60):
        self.ttl = ttl_seconds
        self._store: Dict[str, Dict[str, Any]] = {}
        self._timestamps: Dict[str, float] = {}

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        if key in self._store:
            if time.time() - self._timestamps.get(key, 0) < self.ttl:
                return self._store[key]
            else:
                # Expirado
                self._invalidate(key)
        return None

    def set(self, key: str, value: Dict[str, Any]) -> None:
        self._store[key] = value
        self._timestamps[key] = time.time()

    def _invalidate(self, key: str) -> None:
        self._store.pop(key, None)
        self._timestamps.pop(key, None)