import { useCallback, useEffect, useState } from 'react'
import type { DayData, Obra } from './model'
import { getForecast, type ForecastStatus, type HourPoint } from './api-client'

const TZ = 'America/Lima'
export type Status = ForecastStatus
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
const localeTag = (locale: string) => locale === 'qu' ? 'qu-PE' : locale === 'ay' ? 'ay-PE' : 'es-PE'
export const fmtTime = (iso: string, locale = 'es') => new Date(iso).toLocaleTimeString(localeTag(locale), { timeZone: TZ, hour: '2-digit', minute: '2-digit', hour12: false })
export const fmtDateTime = (iso: string, locale = 'es') => `${new Date(iso).toLocaleDateString(localeTag(locale), { timeZone: TZ, day: '2-digit', month: '2-digit' })} ${fmtTime(iso, locale)}`
export const VALID_HOURS = 6
export const validUntil = (iso: string) => new Date(new Date(iso).getTime() + VALID_HOURS * 3600e3).toISOString()
export function dayLabel(date: string, i: number, locale = 'es') {
  const localeTag = locale === 'qu' ? 'qu-PE' : locale === 'ay' ? 'ay-PE' : 'es-PE'
  if (i === 0) return locale === 'qu' ? 'Kunan' : locale === 'ay' ? 'Jichha' : 'Hoy'
  if (i === 1) return locale === 'qu' ? 'Paqarin' : locale === 'ay' ? 'Qharüru' : 'Mañana'
  if (locale === 'qu') return `P’unchay ${date.slice(8, 10)}/${date.slice(5, 7)}`
  if (locale === 'ay') return `Uru ${date.slice(8, 10)}/${date.slice(5, 7)}`
  return new Date(`${date}T12:00:00Z`).toLocaleDateString(localeTag, { weekday: 'long', timeZone: 'UTC' }).replace(/^./, (c) => c.toUpperCase())
}
export const dayShort = (date: string) => `${date.slice(8)}/${date.slice(5, 7)}`

/* ---------- Carga vía api-client (contrato del Día 0) ---------- */
const byHour = (xs: HourPoint[]) => [...xs].sort((a, b) => a.h - b.h)

export async function loadForecast(o: Obra): Promise<Forecast> {
  const r = await getForecast({ lat: Number(o.lat), lng: Number(o.lng), alt: Math.round(Number(o.alt)), mix: Number.isFinite(o.mix) ? o.mix : 20 })
  return {
    days: r.days.map((d) => ({ date: d.date, local: byHour(d.local), gfs: byHour(d.gfs) })),
    issuedAt: r.issued_at,
    status: r.status,
    stale: false,
    sourceLocal: r.source_local,
    sourceGfs: r.source_gfs,
  }
}

export function useForecast(o: Obra | undefined) {
  const [state, set] = useState<{ data?: Forecast; loading: boolean }>({ loading: true })
  const [tick, setTick] = useState(0)
  useEffect(() => {
    if (!o) return
    let off = false
    set((s) => ({ ...s, loading: true }))
    loadForecast(o)
      .then((d) => !off && set({ data: d, loading: false }))
      .catch(() => !off && set((s) => ({ ...s, loading: false })))
    return () => { off = true }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [o?.id, o?.lat, o?.lng, o?.alt, tick])
  const refresh = useCallback(() => setTick((t) => t + 1), [])
  return { ...state, refresh }
}
