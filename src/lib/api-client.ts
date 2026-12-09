import type { Obra } from './model'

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

const API_BASE = (import.meta.env.VITE_API_BASE || '').replace(/\/$/, '')

interface ObraRecord extends Obra {
  createdAt: string
  updatedAt: string
}

function fromObraRecord(record: ObraRecord): Obra {
  const { id, name, location, lat, lng, alt, element, mix, notes } = record
  return { id, name, location, lat, lng, alt, element, mix, notes }
}

async function readObraResponse<T>(response: Response): Promise<T> {
  if (!response.ok) throw new Error(`Error API de obras ${response.status}`)
  return response.json() as Promise<T>
}

export async function listObras(): Promise<Obra[]> {
  const response = await fetch(`${API_BASE}/api/obras`)
  const data = await readObraResponse<{ obras: ObraRecord[] }>(response)
  return data.obras.map(fromObraRecord)
}

export async function createObraRecord(obra: Obra): Promise<Obra> {
  const response = await fetch(`${API_BASE}/api/obras`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(obra),
  })
  return fromObraRecord(await readObraResponse<ObraRecord>(response))
}

export async function updateObraRecord(obra: Obra): Promise<Obra> {
  const { id, ...payload } = obra
  const response = await fetch(`${API_BASE}/api/obras/${encodeURIComponent(id)}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  return fromObraRecord(await readObraResponse<ObraRecord>(response))
}

export async function deleteObraRecord(id: string): Promise<void> {
  const response = await fetch(`${API_BASE}/api/obras/${encodeURIComponent(id)}`, { method: 'DELETE' })
  if (!response.ok) throw new Error(`Error API de obras ${response.status}`)
}

let obraSyncRequest: Promise<Obra[]> | undefined

export function synchronizeObras(localObras: Obra[]): Promise<Obra[]> {
  if (obraSyncRequest) return obraSyncRequest
  const request = (async () => {
    const remote = await listObras()
    const byId = new Map(remote.map((obra) => [obra.id, obra]))
    for (const local of localObras) {
      if (byId.has(local.id)) continue
      try {
        byId.set(local.id, await createObraRecord(local))
      } catch (error) {
        const latest = await listObras()
        const existing = latest.find((obra) => obra.id === local.id)
        if (!existing) throw error
        byId.set(existing.id, existing)
      }
    }
    return [...byId.values()]
  })()
  obraSyncRequest = request
  void request.catch(() => {
    if (obraSyncRequest === request) obraSyncRequest = undefined
  })
  return request
}

export async function downloadForecastPdf(req: ForecastRequest, obraId: string): Promise<void> {
  const query = new URLSearchParams({
    lat: String(req.lat),
    lng: String(req.lng),
    alt: String(req.alt),
    mix: String(req.mix),
    obra_id: obraId,
  })
  const response = await fetch(`${API_BASE}/api/forecast/export?${query}`)
  if (!response.ok) throw new Error(`No se pudo generar el PDF (${response.status})`)
  const blob = await response.blob()
  if (blob.type !== 'application/pdf') throw new Error('La API no devolvió un PDF válido')

  const filename = response.headers.get('Content-Disposition')?.match(/filename="([^"]+)"/)?.[1]
    ?? 'vaciado-andino.pdf'
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  document.body.append(link)
  link.click()
  link.remove()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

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

/** ========================
 *  Datos de demostración + getForecast (usado por src/lib/forecast.ts)
 *  ======================== */

export type ForecastStatus = ForecastResponse['status']
export const FORECAST_STATUSES: readonly ForecastStatus[] = ['ml', 'live', 'cache', 'fallback', 'demo']
const inFlightForecasts = new Map<string, Promise<ForecastResponse>>()
/**
 * Pronóstico para la UI (contrato del Día 0).
 * 1) `?mock=ml|live|cache|fallback|demo` fuerza datos de demostración con ese estado.
 * 2) Si no, llama a POST /api/forecast del backend.
 * 3) Si el backend no responde o devuelve algo fuera de contrato → datos de demostración (status 'demo').
 */
export async function getForecast(req: ForecastRequest): Promise<ForecastResponse> {
  const forced = new URLSearchParams(location.search).get('mock')
  if (FORECAST_STATUSES.includes(forced as ForecastStatus)) return mockResponse(req, forced as ForecastStatus)
  const key = `${req.lat}:${req.lng}:${req.alt}:${req.mix}`
  const pending = inFlightForecasts.get(key)
  if (pending) return pending

  const request = (async () => {
    const ctl = new AbortController()
    const to = setTimeout(() => ctl.abort(), 60_000)
    try {
      const res = await fetch(`${API_BASE}/api/forecast`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(req),
        signal: ctl.signal,
      })
      if (!res.ok) throw new Error(`POST /api/forecast ${res.status}`)
      const data: ForecastResponse = await res.json()
      const okDay = (d: ForecastDay) => d?.local?.length === 24 && d?.gfs?.length === 24
      if (!Array.isArray(data?.days) || data.days.length !== 3 || !data.days.every(okDay)) {
        throw new Error('fuera de contrato')
      }
      return data
    } catch {
      return mockResponse(req, 'demo')
    } finally {
      clearTimeout(to)
    }
  })()
  inFlightForecasts.set(key, request)
  try {
    return await request
  } finally {
    if (inFlightForecasts.get(key) === request) inFlightForecasts.delete(key)
  }
}

/* ---------- Mock (datos de demostración, mismo shape que el backend) ---------- */
const TZ = 'America/Lima'
const T = [3, 2, 2, 1, 1, 1, 2, 4, 7, 10, 12, 14, 16, 17, 17, 16, 14, 12, 9, 7, 6, 5, 4, 3]
const RH = [82, 84, 85, 86, 87, 87, 84, 78, 70, 64, 58, 52, 46, 40, 34, 30, 36, 44, 55, 64, 70, 75, 78, 80]
const W = [3, 3, 2, 2, 2, 2, 3, 3, 4, 5, 6, 8, 12, 16, 20, 24, 20, 14, 9, 6, 5, 4, 4, 3]

const MOCK_SOURCES: Record<ForecastStatus, { local: string; gfs: string }> = {
  ml: { local: 'Modelo AIRE (mock)', gfs: 'GFS 0.25° (NOAA), punto de malla (mock)' },
  live: { local: 'Open-Meteo, mejor modelo disponible (mock)', gfs: 'GFS 0.25° (NOAA), punto de malla (mock)' },
  cache: { local: 'Open-Meteo desde caché < 30 min (mock)', gfs: 'GFS 0.25° (NOAA), punto de malla (mock)' },
  fallback: { local: 'GFS corregido por gradiente térmico 6.5 °C/km (mock)', gfs: 'GFS 0.25° (NOAA), punto de malla (mock)' },
  demo: { local: 'Datos de demostración (sin backend)', gfs: 'Datos de demostración (sin backend)' },
}

function limaToday() {
  return new Intl.DateTimeFormat('en-CA', { timeZone: TZ, year: 'numeric', month: '2-digit', day: '2-digit' }).format(new Date())
}
function addDays(d: string, n: number) {
  const x = new Date(`${d}T12:00:00Z`)
  x.setUTCDate(x.getUTCDate() + n)
  return x.toISOString().slice(0, 10)
}

function mockResponse(req: ForecastRequest, status: ForecastStatus): ForecastResponse {
  const today = limaToday()
  const dT = [0, -1.5, 1], dW = [1, 1.5, 0.8], dR = [0, 8, -8]
  const days: ForecastDay[] = [0, 1, 2].map((d) => {
    const local = T.map((t, h) => ({
      h,
      t: +(t + dT[d] - (req.alt - 3120) * 0.0065).toFixed(1),
      rh: Math.max(15, Math.min(98, RH[h] + dR[d])),
      w: Math.round(W[h] * dW[d]),
    }))
    const gfs = local.map((x) => ({ h: x.h, t: +(x.t + (x.t > 8 ? 2.6 : 1.4)).toFixed(1), rh: x.rh, w: Math.round(x.w * 0.7 + 1) }))
    return { date: addDays(today, d), local, gfs }
  })
  return {
    days,
    issued_at: new Date().toISOString(),
    status,
    source_local: MOCK_SOURCES[status].local,
    source_gfs: MOCK_SOURCES[status].gfs,
  }
}
