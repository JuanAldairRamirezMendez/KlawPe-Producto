import { useEffect, useState } from 'react'
import { Check } from 'lucide-react'
import { pad } from './lib/model'
import { dayLabel } from './lib/forecast'
import { useApp } from './lib/store'
import { useI18n } from './lib/i18n'
import { DayTabs, DemoNotice } from './parts'

interface Item { id: string; text: string; note?: string; flag?: 'frio' | 'evap' }

export default function Checklist() {
  const { obra, a, fc, dayIdx, th } = useApp()
  const { locale, t } = useI18n()
  const date = fc?.days[dayIdx].date ?? ''
  const key = `va.check.${obra.id}.${date}`
  const [done, setDone] = useState<Record<string, boolean>>({})
  useEffect(() => { try { setDone(JSON.parse(localStorage.getItem(key) || '{}')) } catch { setDone({}) } }, [key])
  const toggle = (id: string) => {
    const n = { ...done, [id]: !done[id] }
    setDone(n)
    try { localStorage.setItem(key, JSON.stringify(n)) } catch { /* noop */ }
  }
  if (!a || !fc) return null
  const b = a.best
  const w = b ? a.rows.slice(b.start, b.end + 1) : []
  const cold = w.some((r) => r.cold > 0) || a.nightMin < th.coldInt
  const evap = w.some((r) => r.ev > 0) || a.rows.slice(12, 18).some((r) => r.ev > 0)

  const phases: { title: string; items: Item[] }[] = [
    { title: 'Antes del vaciado', items: [
      { id: 'a1', text: 'Confirmar pronóstico local vigente', note: t('Emitido {time}; contrastar si tiene más de {hours} h.', { time: new Date(fc.issuedAt).toLocaleTimeString(locale === 'qu' ? 'qu-PE' : locale === 'ay' ? 'ay-PE' : 'es-PE', { hour: '2-digit', minute: '2-digit' }), hours: 6 }) },
      { id: 'a2', text: 'Revisar la ficha técnica del concreto', note: 'Tiempo de fraguado, aditivos y rango de temperatura de colocación.' },
      { id: 'a3', text: 'Confirmar mixer, cuadrilla y hora de llegada', note: b ? t('Franja sugerida {start} — {end}.', { start: pad(b.start), end: pad(b.end) }) : undefined },
      { id: 'a4', text: t('Medir la temperatura de la mezcla y compararla con la ingresada ({mix} °C)', { mix: obra.mix }) },
      { id: 'a5', text: t('Revisar encofrado, acero y limpieza del elemento ({element})', { element: obra.element.toLowerCase() }) },
      ...(cold ? [
        { id: 'c1', flag: 'frio' as const, text: 'Preparar medios de protección térmica previstos en el plan de calidad', note: t('Mínima en la franja {min} °C; umbral de revisión {threshold} °C.', { min: Math.min(...w.map((r) => r.t)).toFixed(1), threshold: th.coldRev }) },
        { id: 'c2', flag: 'frio' as const, text: 'Verificar que agregados, agua y base no presenten hielo', note: t('Mínima nocturna prevista {min} °C.', { min: a.nightMin.toFixed(1) }) },
      ] : []),
      ...(evap ? [
        { id: 'e1', flag: 'evap' as const, text: 'Evaluar barreras cortaviento y humedecer la base antes de colocar', note: t('Evaporación máx. del día {evap} kg/m²/h; viento pico {wind} km/h.', { evap: Math.max(...a.rows.map((r) => r.e)).toFixed(2), wind: a.wMax }) },
        { id: 'e2', flag: 'evap' as const, text: 'Tener a disposición el método de curado inmediato (membrana, láminas o aspersión)' },
      ] : []),
    ] },
    { title: 'Durante el vaciado', items: [
      { id: 'd1', text: 'Registrar temperatura del aire y del concreto cada hora' },
      { id: 'd2', text: 'Observar viento en la superficie de la losa', note: 'El viento del modelo es a 10 m, no a nivel de la losa.' },
      { id: 'd3', text: 'Reevaluar con pronóstico actualizado al terminar la franja', note: b ? t('Sugerido a las {time}.', { time: pad(b.end + 1) }) : undefined },
    ] },
    { title: 'Después del vaciado', items: [
      { id: 'p1', text: 'Iniciar curado según el plan de calidad' },
      ...(a.nightMin < th.coldInt ? [{ id: 'p2', flag: 'frio' as const, text: 'Proteger el elemento durante la noche', note: t('Mínima nocturna prevista {min} °C.', { min: a.nightMin.toFixed(1) }) }] : []),
      { id: 'p3', text: 'Anotar condiciones en el cuaderno de obra', note: 'Use “Exportar resumen” para adjuntar fuente, hora de emisión y vigencia.' },
    ] },
  ]
  const all = phases.flatMap((p) => p.items)
  const n = all.filter((i) => done[i.id]).length

  return (
    <div className="space-y-4 md:space-y-6">
      <DemoNotice />
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">{t('Checklist de vaciado')}</h1>
          <p className="mt-1 text-sm text-muted">{obra.name} · {obra.element} · {dayLabel(date, dayIdx, locale)}. {t('Los ítems con etiqueta se agregan según las condiciones previstas.')}</p>
        </div>
        <DayTabs />
      </div>
      <div className="rounded-[8px] border border-line bg-white p-5">
        <div className="flex items-center justify-between text-sm"><span className="font-medium">{t('Avance')}</span><span className="tabular-nums text-muted">{n} / {all.length}</span></div>
        <div className="mt-2 h-2 overflow-hidden rounded-[4px] bg-[#e7e5de]" role="progressbar" aria-valuenow={n} aria-valuemax={all.length} aria-label={t('Avance del checklist')}>
          <div className="h-full bg-forest transition-all" style={{ width: `${(n / all.length) * 100}%` }} />
        </div>
      </div>
      <div className="grid gap-4 md:gap-6 lg:grid-cols-3">
        {phases.map((p) => (
          <section key={p.title} className="h-fit rounded-[8px] border border-line bg-white p-5">
            <h2 className="text-base font-bold">{t(p.title)}</h2>
            <ul className="mt-3 divide-y divide-line">
              {p.items.map((i) => (
                <li key={i.id}>
                  <label className="flex cursor-pointer gap-3 py-3">
                    <input type="checkbox" checked={!!done[i.id]} onChange={() => toggle(i.id)} className="peer sr-only" />
                    <span className="mt-0.5 flex size-5 shrink-0 items-center justify-center rounded-[4px] border border-[#8a8a82] bg-white text-white peer-checked:border-forest peer-checked:bg-forest peer-focus-visible:outline-2 peer-focus-visible:outline-offset-2 peer-focus-visible:outline-forest">
                      {done[i.id] && <Check size={14} strokeWidth={3} aria-hidden />}
                    </span>
                    <span className="min-w-0 flex-1">
                      <span className={`block text-sm ${done[i.id] ? 'text-muted line-through' : 'font-medium'}`}>{t(i.text)}</span>
                      {i.note && <span className="mt-0.5 block text-xs text-muted">{t(i.note)}</span>}
                      {i.flag && <span className={`mt-1.5 inline-block rounded-[4px] px-1.5 py-0.5 text-[10px] font-bold tracking-wide ${i.flag === 'frio' ? 'bg-[#E3ECF5] text-[#1B3A5C]' : 'bg-[#FBEBC8] text-[#5C3B00]'}`}>{t(i.flag === 'frio' ? 'POR RIESGO DE FRÍO' : 'POR EVAPORACIÓN')}</span>}
                    </span>
                  </label>
                </li>
              ))}
            </ul>
          </section>
        ))}
      </div>
      <p className="text-xs leading-relaxed text-muted">{t('Las medidas de protección las define el ingeniero responsable según las normas aplicables [verificar norma técnica peruana de concreto en clima frío y cálido]. Esta lista informa condiciones; no ordena acciones.')}</p>
    </div>
  )
}
