import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from 'react'
import { analyzeDay, DEFAULT_TH, type Analysis, type Obra, type Thresholds } from './model'
import { limaNow, useForecast, type Forecast } from './forecast'

const SEED: Obra[] = [
  { id: 'o1', name: 'Edificio Multifamiliar Los Pinos', location: 'Huaraz, Áncash', lat: '-9.5338', lng: '-77.5231', alt: '3120', element: 'Losa', mix: 22, notes: 'Losa aligerada 2.º piso. Mixer programado a las 07:00.' },
  { id: 'o2', name: 'Los Pinos – lote en ladera alta', location: 'Willcahuain, Independencia', lat: '-9.4905', lng: '-77.5075', alt: '3520', element: 'Losa', mix: 22, notes: 'Ubicación alterna para comparar efecto de altitud.' },
]

function persisted<T>(k: string, init: T): [T, (v: T) => void] {
  const [v, set] = useState<T>(() => {
    try { const s = localStorage.getItem(k); return s ? JSON.parse(s) : init } catch { return init }
  })
  useEffect(() => { try { localStorage.setItem(k, JSON.stringify(v)) } catch { /* noop */ } }, [k, v])
  return [v, set]
}

interface Ctx {
  obras: Obra[]
  obra: Obra
  setActive: (id: string) => void
  saveObra: (o: Obra) => void
  removeObra: (id: string) => void
  updateActive: (p: Partial<Obra>) => void
  th: Thresholds
  setTh: (t: Thresholds) => void
  dayIdx: number
  setDayIdx: (i: number) => void
  fc: Forecast | undefined
  loading: boolean
  refresh: () => void
  a: Analysis | null
  nowHour: number
}
const C = createContext<Ctx>(null as never)
export const useApp = () => useContext(C)

export function AppProvider({ children }: { children: ReactNode }) {
  const [obras, setObras] = persisted<Obra[]>('va.obras', SEED)
  const [activeId, setActive] = persisted('va.active', SEED[0].id)
  const [th, setTh] = persisted<Thresholds>('va.th', DEFAULT_TH)
  const [dayIdx, setDayIdx] = useState(0)
  const obra = obras.find((o) => o.id === activeId) ?? obras[0]
  const { data: fc, loading, refresh } = useForecast(obra)
  const nowHour = limaNow().hour
  const a = useMemo(() => {
    const d = fc?.days[dayIdx]
    return d ? analyzeDay(d, obra.mix, th, dayIdx === 0 ? nowHour + 1 : 0) : null
  }, [fc, dayIdx, obra.mix, th, nowHour])

  const value: Ctx = {
    obras, obra, setActive, th, setTh, dayIdx, setDayIdx, fc, loading, refresh, a, nowHour,
    saveObra: (o) => {
      setObras(obras.some((x) => x.id === o.id) ? obras.map((x) => (x.id === o.id ? o : x)) : [...obras, o])
      setActive(o.id)
    },
    removeObra: (id) => {
      const rest = obras.filter((o) => o.id !== id)
      if (rest.length) { setObras(rest); setActive(rest[0].id) }
    },
    updateActive: (p) => setObras(obras.map((o) => (o.id === obra.id ? { ...o, ...p } : o))),
  }
  return <C.Provider value={value}>{children}</C.Provider>
}
