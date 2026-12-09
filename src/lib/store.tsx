import { createContext, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { analyzeDay, DEFAULT_TH, type Analysis, type Obra, type Thresholds } from './model'
import { limaNow, useForecast, type Forecast } from './forecast'
import { createObraRecord, deleteObraRecord, synchronizeObras, updateObraRecord } from './api-client'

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
  saveObra: (o: Obra) => Promise<void>
  removeObra: (id: string) => Promise<void>
  updateActive: (p: Partial<Obra>) => void
  obraSyncError: string | null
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
  const [obraSyncError, setObraSyncError] = useState<string | null>(null)
  const remoteIds = useRef(new Set<string>())
  const remoteReady = useRef(false)
  const syncPromise = useRef<Promise<void>>(Promise.resolve())
  const updateTimers = useRef(new Map<string, ReturnType<typeof setTimeout>>())
  const obra = obras.find((o) => o.id === activeId) ?? obras[0]
  const { data: fc, loading, refresh } = useForecast(obra)
  const nowHour = limaNow().hour

  useEffect(() => {
    let cancelled = false
    syncPromise.current = synchronizeObras(obras)
      .then((remoteObras) => {
        if (cancelled) return
        remoteIds.current = new Set(remoteObras.map((item) => item.id))
        remoteReady.current = true
        setObras(remoteObras)
        if (!remoteObras.some((item) => item.id === activeId)) setActive(remoteObras[0].id)
        setObraSyncError(null)
      })
      .catch(() => {
        if (cancelled) return
        setObraSyncError('No se pudo sincronizar las obras con el backend; se conservaron en este navegador.')
      })

    return () => {
      cancelled = true
      for (const timer of updateTimers.current.values()) clearTimeout(timer)
      updateTimers.current.clear()
    }
  }, [])
  const a = useMemo(() => {
    const d = fc?.days[dayIdx]
    return d ? analyzeDay(d, obra.mix, th, dayIdx === 0 ? nowHour + 1 : 0) : null
  }, [fc, dayIdx, obra.mix, th, nowHour])

  const value: Ctx = {
    obras, obra, setActive, th, setTh, dayIdx, setDayIdx, fc, loading, refresh, a, nowHour, obraSyncError,
    saveObra: async (o) => {
      await syncPromise.current
      let saved = o
      if (remoteReady.current) {
        try {
          saved = remoteIds.current.has(o.id) ? await updateObraRecord(o) : await createObraRecord(o)
          remoteIds.current.add(saved.id)
          setObraSyncError(null)
        } catch {
          setObraSyncError('No se pudo guardar la obra en el backend; el cambio quedó solo en este navegador.')
        }
      }
      setObras(obras.some((x) => x.id === saved.id) ? obras.map((x) => (x.id === saved.id ? saved : x)) : [...obras, saved])
      setActive(saved.id)
    },
    removeObra: async (id) => {
      await syncPromise.current
      if (remoteReady.current && remoteIds.current.has(id)) {
        try {
          await deleteObraRecord(id)
          remoteIds.current.delete(id)
        } catch {
          setObraSyncError('No se pudo eliminar la obra del backend; no se quitó de la lista.')
          return
        }
      }
      const rest = obras.filter((o) => o.id !== id)
      if (rest.length) { setObras(rest); setActive(rest[0].id) }
      setObraSyncError(null)
    },
    updateActive: (p) => {
      const updated = { ...obra, ...p }
      setObras(obras.map((o) => (o.id === obra.id ? updated : o)))
      if (!remoteReady.current || !remoteIds.current.has(obra.id)) return
      const previous = updateTimers.current.get(obra.id)
      if (previous) clearTimeout(previous)
      const timer = setTimeout(() => {
        void updateObraRecord(updated)
          .then(() => setObraSyncError(null))
          .catch(() => setObraSyncError('No se pudo sincronizar la configuración de la obra.'))
          .finally(() => updateTimers.current.delete(obra.id))
      }, 400)
      updateTimers.current.set(obra.id, timer)
    },
  }
  return <C.Provider value={value}>{children}</C.Provider>
}
