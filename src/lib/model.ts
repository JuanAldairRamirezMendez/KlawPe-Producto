export type Level = 0 | 1 | 2
export const LEVEL_LABEL = ['FAVORABLE', 'INTERMEDIO', 'REVISAR'] as const
export const STATE_LABEL = ['CONDICIONES ESTABLES', 'ATENCIÓN', 'RIESGO'] as const
export const ELEMENTS = ['Losa', 'Columna', 'Viga', 'Vereda']

export interface Hour { t: number; rh: number; w: number }
export interface DayData { date: string; local: Hour[]; gfs: Hour[] }

export interface Obra {
  id: string
  name: string
  location: string
  lat: string
  lng: string
  alt: string
  element: string
  mix: number
  notes: string
}

export interface Thresholds {
  coldRev: number // T aire por debajo: REVISAR
  coldInt: number // T aire por debajo: INTERMEDIO
  evapInt: number // kg/m²/h desde: INTERMEDIO
  evapRev: number // kg/m²/h desde: REVISAR
  workStart: number
  workEnd: number
}
export const DEFAULT_TH: Thresholds = { coldRev: 5, coldInt: 8, evapInt: 0.5, evapRev: 1.0, workStart: 6, workEnd: 18 }

export const pad = (h: number) => `${String(h).padStart(2, '0')}:00`
export const fmtAlt = (a: string | number) => String(Math.round(Number(a))).replace(/\B(?=(\d{3})+(?!\d))/g, '\u00a0')

/** Ecuación de Uno: E en kg/m²/h; V en km/h. [VERIFICAR contra fuente técnica / nomograma ACI 305] */
export const evapRate = (mix: number, t: number, rh: number, w: number) =>
  Math.max(0, 5 * (Math.pow(mix + 18, 2.5) - (rh / 100) * Math.pow(t + 18, 2.5)) * (w + 4) * 1e-6)

export interface Row extends Hour {
  h: number
  e: number
  cold: Level
  ev: Level
  level: Level
  gfsT: number
  gfsW: number
}
export interface Win { start: number; end: number; level: Level; score: number; eAvg: number; tMin: number }

export function analyzeDay(day: DayData, mixIn: number, th: Thresholds, minHour = 0) {
  const mix = Number.isFinite(mixIn) ? mixIn : 20
  const rows: Row[] = day.local.map((x, h) => {
    const e = evapRate(mix, x.t, x.rh, x.w)
    const cold: Level = x.t >= th.coldInt ? 0 : x.t >= th.coldRev ? 1 : 2
    const ev: Level = e < th.evapInt ? 0 : e < th.evapRev ? 1 : 2
    return { ...x, h, e, cold, ev, level: Math.max(cold, ev) as Level, gfsT: day.gfs[h].t, gfsW: day.gfs[h].w }
  })
  const wins: Win[] = []
  for (let s = Math.max(th.workStart, minHour); s + 2 <= th.workEnd; s++) {
    const w = rows.slice(s, s + 3)
    wins.push({
      start: s, end: s + 2,
      level: Math.max(...w.map((r) => r.level)) as Level,
      score: w.reduce((a, r) => a + r.level, 0) * 100 + w.reduce((a, r) => a + r.e, 0),
      eAvg: w.reduce((a, r) => a + r.e, 0) / 3,
      tMin: Math.min(...w.map((r) => r.t)),
    })
  }
  wins.sort((a, b) => a.score - b.score)
  const ranking: Win[] = []
  for (const w of wins) if (ranking.length < 5 && ranking.every((r) => Math.abs(r.start - w.start) >= 3)) ranking.push(w)
  const best = ranking[0] ?? null
  const ts = rows.map((r) => r.t)
  const ws = rows.map((r) => r.w)
  return {
    rows, ranking, best,
    state: (best ? best.level : 1) as Level,
    tMin: Math.min(...ts), tMax: Math.max(...ts),
    wMax: Math.max(...ws), wMaxHour: ws.indexOf(Math.max(...ws)),
    rhMin: Math.min(...rows.map((r) => r.rh)),
    nightMin: Math.min(...ts.slice(18), ...ts.slice(0, 1)),
  }
}
export type Analysis = ReturnType<typeof analyzeDay>

/** Evalúa un vaciado que inicia a la hora h con duración dur. */
export function verdict(rows: Row[], h: number, dur = 3) {
  const w = rows.slice(h, Math.min(24, h + dur))
  const level = Math.max(...w.map((r) => r.level)) as Level
  const minT = Math.min(...w.map((r) => r.t))
  const maxE = Math.max(...w.map((r) => r.e))
  const maxW = Math.max(...w.map((r) => r.w))
  return { level, minT, maxE, maxW, cold: Math.max(...w.map((r) => r.cold)) as Level, ev: Math.max(...w.map((r) => r.ev)) as Level }
}

export function bestAcross(days: DayData[], mix: number, th: Thresholds, nowHour: number) {
  let out: { dayIdx: number; win: Win } | null = null
  days.forEach((d, i) => {
    const b = analyzeDay(d, mix, th, i === 0 ? nowHour + 1 : 0).best
    if (b && (!out || b.score < out.win.score)) out = { dayIdx: i, win: b }
  })
  return out as { dayIdx: number; win: Win } | null
}

export function num(v: string) {
  const n = Number(v)
  return v.trim() !== '' && Number.isFinite(n) ? n : NaN
}
export function validateObra(o: Obra) {
  const e: Partial<Record<keyof Obra, string>> = {}
  if (!o.name.trim()) e.name = 'Ingrese el nombre de la obra.'
  const la = num(o.lat), lo = num(o.lng), al = num(o.alt)
  if (!(la >= -90 && la <= 90)) e.lat = 'Latitud entre −90 y 90.'
  if (!(lo >= -180 && lo <= 180)) e.lng = 'Longitud entre −180 y 180.'
  if (!(al >= 0 && al <= 6800)) e.alt = 'Altitud entre 0 y 6 800 m.'
  if (!Number.isFinite(o.mix) || o.mix < -5 || o.mix > 45) e.mix = 'Entre −5 y 45 °C.'
  return e
}
