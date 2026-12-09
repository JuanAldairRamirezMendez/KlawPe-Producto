/** ========================
 *  Contrato Pydantic ↔ TypeScript
 *  Espejo EXACTO de backend/api/schemas.py
 *  ======================== */

export interface ForecastRequest {
  lat: number;          // -90 ≤ lat ≤ 90
  lng: number;          // -180 ≤ lng ≤ 180
  alt: number;          // 0 ≤ alt ≤ 6800
  mix: number;          // -5 ≤ mix ≤ 45 (default 20)
}

export interface HourPoint {
  h: number;            // 0–23 hora local Lima
  t: number;            // temperatura °C
  rh: number;           // humedad relativa %
  w: number;            // viento km/h
}

export interface ForecastDay {
  date: string;         // YYYY-MM-DD
  local: HourPoint[];   // 24 horas — ConvLSTM o fallback
  gfs: HourPoint[];     // 24 horas — GFS crudo
}

export interface ForecastResponse {
  days: ForecastDay[];  // siempre 3 días
  issued_at: string;
  status: 'live' | 'cache' | 'ml' | 'fallback' | 'demo';
  source_local: string;
  source_gfs: string;
}

/** ========================
 *  Tipos del frontend (camelCase)
 *  Usados por src/lib/forecast.ts y src/lib/model.ts
 *  ======================== */

export interface HourFE { t: number; rh: number; w: number; }
export interface DayDataFE { date: string; local: HourFE[]; gfs: HourFE[]; }

export interface ForecastFE {
  days: DayDataFE[];
  issuedAt: string;
  status: 'live' | 'cache' | 'ml' | 'fallback' | 'demo';
  stale: boolean;
  sourceLocal: string;
  sourceGfs: string;
}

/** ========================
 *  Adaptadores snake_case ↔ camelCase
 *  ======================== */

function toHourFE(hp: HourPoint): HourFE {
  return { t: hp.t, rh: hp.rh, w: hp.w };
}

function toDayDataFE(d: ForecastDay): DayDataFE {
  return {
    date: d.date,
    local: d.local.map(toHourFE),
    gfs: d.gfs.map(toHourFE),
  };
}

export function toForecastFE(resp: ForecastResponse): ForecastFE {
  return {
    days: resp.days.map(toDayDataFE),
    issuedAt: resp.issued_at,
    // Se propaga tal cual: P1 puede mostrar 'ml' / 'fallback' / 'live' / 'cache' / 'demo'.
    status: resp.status,
    stale: resp.status === 'cache',
    sourceLocal: resp.source_local,
    sourceGfs: resp.source_gfs,
  };
}

/** ========================
 *  Cliente API — llama a POST /api/forecast
 *  ======================== */

const API_BASE = import.meta.env.VITE_API_BASE || 'http://localhost:8000';

export async function fetchForecast(req: ForecastRequest): Promise<ForecastFE> {
  const res = await fetch(`${API_BASE}/api/forecast`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
  });

  if (!res.ok) {
    if (res.status === 422) {
      const err = await res.json();
      throw new Error(`Parámetros inválidos: ${JSON.stringify(err.detail)}`);
    }
    throw new Error(`Error ${res.status}: ${res.statusText}`);
  }

  const data: ForecastResponse = await res.json();
  return toForecastFE(data);
}

/** ========================
 *  Helper: validación ligera en frontend (opcional)
 *  ======================== */

export function validateRequest(req: ForecastRequest): string[] {
  const errors: string[] = [];
  if (req.lat < -90 || req.lat > 90) errors.push('Latitud entre −90 y 90');
  if (req.lng < -180 || req.lng > 180) errors.push('Longitud entre −180 y 180');
  if (req.alt < 0 || req.alt > 6800) errors.push('Altitud entre 0 y 6800 m');
  if (req.mix < -5 || req.mix > 45) errors.push('Temperatura mezcla entre −5 y 45 °C');
  return errors;
}