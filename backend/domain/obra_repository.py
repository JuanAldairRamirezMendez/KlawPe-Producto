from __future__ import annotations

import sqlite3
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Optional, Dict, Any
from contextlib import contextmanager
from pathlib import Path


@dataclass
class ObraRecord:
    """Esquema de obra en BD (campos snake_case para SQL)."""
    id: str
    name: str
    location: str
    lat: float
    lng: float
    alt: float
    element: str
    mix: float
    notes: str
    created_at: str
    updated_at: str


_DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "obras.db"
DB_PATH = os.getenv("OBRAS_DB_PATH", str(_DEFAULT_DB_PATH))


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_db_path() -> str:
    """Obtiene ruta de BD, creando directorio si no existe."""
    path = Path(DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    return str(path)


@contextmanager
def db_connection():
    """Context manager para conexiones SQLite."""
    conn = sqlite3.connect(get_db_path())
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_db() -> None:
    """Inicializa la tabla de obras si no existe."""
    with db_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS obras (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                location TEXT NOT NULL,
                lat REAL NOT NULL,
                lng REAL NOT NULL,
                alt REAL NOT NULL,
                element TEXT NOT NULL,
                mix REAL NOT NULL,
                notes TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_obras_name ON obras(name)")
        conn.commit()


def _row_to_record(row: sqlite3.Row) -> ObraRecord:
    return ObraRecord(
        id=row["id"],
        name=row["name"],
        location=row["location"],
        lat=row["lat"],
        lng=row["lng"],
        alt=row["alt"],
        element=row["element"],
        mix=row["mix"],
        notes=row["notes"] or "",
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _record_to_dict(record: ObraRecord) -> Dict[str, Any]:
    """Convierte a dict con camelCase para API."""
    return {
        "id": record.id,
        "name": record.name,
        "location": record.location,
        "lat": str(record.lat),
        "lng": str(record.lng),
        "alt": str(record.alt),
        "element": record.element,
        "mix": record.mix,
        "notes": record.notes,
        "createdAt": record.created_at,
        "updatedAt": record.updated_at,
    }


class ObraRepository:
    """CRUD de obras en SQLite."""

    def __init__(self):
        init_db()

    def list_all(self) -> List[Dict[str, Any]]:
        with db_connection() as conn:
            rows = conn.execute("SELECT * FROM obras ORDER BY created_at DESC").fetchall()
            return [_record_to_dict(_row_to_record(r)) for r in rows]

    def get(self, obra_id: str) -> Optional[Dict[str, Any]]:
        with db_connection() as conn:
            row = conn.execute("SELECT * FROM obras WHERE id = ?", (obra_id,)).fetchone()
            return _record_to_dict(_row_to_record(row)) if row else None

    def create(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Crea obra. data viene con camelCase del frontend."""
        now = _utc_now_iso()
        obra_id = data.get("id") or str(uuid.uuid4())[:8]

        record = ObraRecord(
            id=obra_id,
            name=data["name"],
            location=data["location"],
            lat=float(data["lat"]),
            lng=float(data["lng"]),
            alt=float(data["alt"]),
            element=data["element"],
            mix=float(data["mix"]),
            notes=data.get("notes", ""),
            created_at=now,
            updated_at=now,
        )

        with db_connection() as conn:
            conn.execute("""
                INSERT INTO obras (id, name, location, lat, lng, alt, element, mix, notes, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                record.id, record.name, record.location, record.lat, record.lng,
                record.alt, record.element, record.mix, record.notes,
                record.created_at, record.updated_at
            ))
            conn.commit()

        return _record_to_dict(record)

    def update(self, obra_id: str, data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Actualiza obra parcial."""
        existing = self.get(obra_id)
        if not existing:
            return None

        now = _utc_now_iso()
        
        # Mezclar existentes con nuevos (solo campos permitidos)
        fields = ["name", "location", "lat", "lng", "alt", "element", "mix", "notes"]
        updates = []
        values = []
        
        for field in fields:
            if field in data:
                updates.append(f"{field} = ?")
                if field in ("lat", "lng", "alt", "mix"):
                    values.append(float(data[field]))
                else:
                    values.append(data[field])
        
        if not updates:
            return existing
            
        updates.append("updated_at = ?")
        values.append(now)
        values.append(obra_id)

        with db_connection() as conn:
            conn.execute(f"UPDATE obras SET {', '.join(updates)} WHERE id = ?", values)
            conn.commit()

        return self.get(obra_id)

    def delete(self, obra_id: str) -> bool:
        with db_connection() as conn:
            cursor = conn.execute("DELETE FROM obras WHERE id = ?", (obra_id,))
            conn.commit()
            return cursor.rowcount > 0


# Instancia global
obra_repository = ObraRepository()