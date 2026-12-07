import { useCallback, useEffect, useState } from 'react'
import type { DayData, Hour, Obra } from './model'

const TZ = 'America/Lima'
export type Status = 'live' | 'cache' | 'demo'
export interface Forecast {
  days: DayData[]
  issuedAt: string // ISO
  status: Status
  stale: boolean
  sourceLocal: string
  sourceGfs: string
}

export function limaNow() {
  const p = new Intl.DateTimeFormat('en-CA', { timeZone: TZ, year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', hour12: false }).formatToParts(new Date())
  const g = (t: string) => p.find((x) => x.type === t)!.value
  return { date: `${g('year')}-${g('month')}-${g('day')}`, hour: Number(g('hour')) % 24 }
}
const addDays = (d: string, n: number) => {
  const x = new Date(`${d}T12:00:00Z`)
  x.setUTCDate(x.getUTCDate() + n)
  return x.toISOString().slice(0, 10)
}
export const fmtTime = (iso: string) => new Date(iso).toLocaleTimeString('es-PE', { timeZone: TZ, hour: '2-digit', minute: '2-digit', hour12: false })
export const fmtDateTime = (iso: string) => `${new Date(iso).toLocaleDateString('es-PE', { timeZone: TZ, day: '2-digit', month: '2-digit' })} ${fmtTime(iso)}`
export const VALID_HOURS = 6
export const validUntil = (iso: string) => new Date(new Date(iso).getTime() + VALID_HOURS * 3600e3).toISOString()
export function dayLabel(date: string, i: number) {
  if (i === 0) return 'Hoy'
  if (i === 1) return 'Mañana'
  return new Date(`${date}T12:00:00Z`).toLocaleDateString('es-PE', { weekday: 'long', timeZone: 'UTC' }).replace(/^./, (c) => c.toUpperCase())
}
export const dayShort = (date: string) => `${date.slice(8)}/${date.slice(5, 7)}`

/* ---------- Open-Meteo ---------- */
async function om(lat: number, lng: number, extra: string): Promise<Hour[][]> {
  const url = `https://api.open-meteo.com/v1/forecast?latitude=${lat}&longitude=${lng}&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m&wind_speed_unit=kmh&timezone=${TZ}&forecast_days=3${extra}`
  const ctl = new AbortController()
  const to = setTimeout(() => ctl.abort(), 9000)
  try {
    const r = await fetch(url, { signal: ctl.signal })
    if (!r.ok) throw new Error(String(r.status))
    const j = await r.json()
    const h = j.hourly
    const hours: Hour[] = h.time.map((_: string, i: number) => ({
      t: h.temperature_2m[i] ?? 0, rh: h.relative_humidity_2m[i] ?? 50, w: h.wind_speed_10m[i] ?? 0,
    }))
    if (hours.length < 72) throw new Error('incompleto')
    return [0, 1, 2].map((d) => hours.slice(d * 24, d * 24 + 24))
  } finally {
    clearTimeout(to)
  }
}

/* ---------- Respaldo de demostración (claramente etiquetado) ---------- */
const T = [3, 2, 2, 1, 1, 1, 2, 4, 7, 10, 12, 14, 16, 17, 17, 16, 14, 12, 9, 7, 6, 5, 4, 3]
const RH = [82, 84, 85, 86, 87, 87, 84, 78, 70, 64, 58, 52, 46, 40, 34, 30, 36, 44, 55, 64, 70, 75, 78, 80]
const W = [3, 3, 2, 2, 2, 2, 3, 3, 4, 5, 6, 8, 12, 16, 20, 24, 20, 14, 9, 6, 5, 4, 4, 3]
function demo(alt: number): { local: Hour[][]; gfs: Hour[][] } {
  const dT = [0, -1.5, 1], dW = [1, 1.5, 0.8], dR = [0, 8, -8]
  const local = [0, 1, 2].map((d) => T.map((t, h) => ({
    t: +(t + dT[d] - (alt - 3120) * 0.0065).toFixed(1),
    rh: Math.max(15, Math.min(98, RH[h] + dR[d])),
    w: Math.round(W[h] * dW[d]),
  })))
  const gfs = local.map((d) => d.map((x) => ({ t: +(x.t + (x.t > 8 ? 2.6 : 1.4)).toFixed(1), rh: x.rh, w: Math.round(x.w * 0.7 + 1) })))
  return { local, gfs }
}

/* ---------- Carga con caché ---------- */
const TTL = 30 * 60e3
const key = (o: Obra) => `va.fc.${Number(o.lat).toFixed(3)},${Number(o.lng).toFixed(3)},${Math.round(Number(o.alt))}`
const read = (k: string): Forecast | null => { try { return JSON.parse(localStorage.getItem(k) || 'null') } catch { return null } }

export async function loadForecast(o: Obra, force = false): Promise<Forecast> {
  const k = key(o)
  const cached = read(k)
  const today = limaNow().date
  const sameDay = cached && cached.days[0]?.date === today
  if (!force && cached && sameDay && Date.now() - new Date(cached.issuedAt).getTime() < TTL) return { ...cached, status: 'cache', stale: false }
  const lat = Number(o.lat), lng = Number(o.lng), alt = Math.round(Number(o.alt))
  try {
    const [local, gfs] = await Promise.all([om(lat, lng, `&elevation=${alt}`), om(lat, lng, '&models=gfs_seamless')])
    const dates = [0, 1, 2].map((i) => addDays(today, i))
    const f: Forecast = {
      days: dates.map((date, i) => ({ date, local: local[i], gfs: gfs[i] })),
      issuedAt: new Date().toISOString(), status: 'live', stale: false,
      sourceLocal: `Open-Meteo, mejor modelo disponible, corregido a ${alt} m s.n.m.`,
      sourceGfs: 'GFS (NOAA) vía Open-Meteo, punto de malla',
    }
    try { localStorage.setItem(k, JSON.stringify(f)) } catch { /* sin almacenamiento */ }
    return f
  } catch {
    if (cached && sameDay) return { ...cached, status: 'cache', stale: true }
    const d = demo(alt)
    const dates = [0, 1, 2].map((i) => addDays(today, i))
    return {
      days: dates.map((date, i) => ({ date, local: d.local[i], gfs: d.gfs[i] })),
      issuedAt: new Date().toISOString(), status: 'demo', stale: false,
      sourceLocal: 'Datos de demostración (sin conexión al servicio meteorológico)',
      sourceGfs: 'Datos de demostración',
    }
  }
}

export function useForecast(o: Obra | undefined) {
  const [state, set] = useState<{ data?: Forecast; loading: boolean }>({ loading: true })
  const [tick, setTick] = useState(0)
  useEffect(() => {
    if (!o) return
    let off = false
    set((s) => ({ ...s, loading: true }))
    loadForecast(o, tick > 0).then((d) => !off && set({ data: d, loading: false }))
    return () => { off = true }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [o?.id, o?.lat, o?.lng, o?.alt, tick])
  const refresh = useCallback(() => setTick((t) => t + 1), [])
  return { ...state, refresh }
}
