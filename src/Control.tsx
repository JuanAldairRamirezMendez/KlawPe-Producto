import { useMemo, useState } from 'react'
import { ArrowRight, ClipboardCheck, CloudSun, MapPin, Mountain } from 'lucide-react'
import { analyzeDay, bestAcross, fmtAlt, pad, verdict } from './lib/model'
import { dayLabel } from './lib/forecast'
import { useApp } from './lib/store'
import { useI18n } from './lib/i18n'
import { Button, MetricCard } from './ui'
import { DayTabs, DemoNotice, Freshness } from './parts'
import type { View } from './App'

const VERDICT = [
  { t: 'Condiciones favorables', d: 'Temperatura y evaporación dentro de los umbrales configurados.', c: 'border-sage bg-[#E4EFDD] text-[#1F3714]' },
  { t: 'Requiere medidas de protección', d: 'Al menos un indicador está en nivel intermedio.', c: 'border-amber bg-[#FBEBC8] text-[#5C3B00]' },
  { t: 'Conviene mover la fecha u hora', d: 'Al menos un indicador supera el umbral de revisión.', c: 'border-danger bg-[#F6D9D5] text-[#7A1F15]' },
]

export default function Control({ go, onExport, embed }: { go: (v: View) => void; onExport: () => void; embed?: boolean }) {
  const { obra, a, fc, dayIdx, th, nowHour } = useApp()
  const { locale, t } = useI18n()
  const [qDay, setQDay] = useState(1)
  const [qHour, setQHour] = useState(7)

  const qa = useMemo(
    () => (fc?.days[qDay] ? analyzeDay(fc.days[qDay], obra.mix, th) : null),
    [fc, qDay, obra.mix, th],
  )
  const alt = useMemo(() => (fc ? bestAcross(fc.days, obra.mix, th, nowHour) : null), [fc, obra.mix, th, nowHour])
  if (!a || !fc) return null

  const best = a.best
  const ok = a.state === 0
  const win = best ? `${pad(best.start)} — ${pad(best.end)}` : 'Sin franja'
  const title = !best
    ? 'No quedan franjas de trabajo para este día.'
    : a.state === 0 ? (best.start < 12 ? 'La mañana ofrece la mejor oportunidad.' : 'La tarde ofrece la mejor oportunidad.')
    : a.state === 1 ? 'Hay franjas utilizables con medidas de protección.' : 'Condiciones de riesgo detectadas.'

  const agenda = best ? [
    { t: pad(Math.max(th.workStart - 1, best.start - 2)), l: 'Preparación', d: 'Encofrado, acero, mezcla y cuadrilla' },
    { t: pad(best.start), l: ok ? 'Ventana favorable' : 'Mejor franja disponible', d: t('agenda.pourUntil', { hour: pad(best.end + 1) }), hl: true },
    { t: pad(Math.min(23, best.end + 1)), l: 'Reevaluar', d: 'Contrastar con pronóstico actualizado' },
    { t: pad(Math.max(15, best.end + 3)), l: 'Protección y curado', d: a.rows[15].w >= 15 ? t('agenda.wind', { speed: a.rows[15].w }) : 'Mantener curado húmedo' },
  ] : []

  const qv = qa ? verdict(qa.rows, qHour) : null
  const qLabel = `${dayLabel(fc.days[qDay].date, qDay, locale).toLowerCase()} a las ${pad(qHour)}`
  const reading = best
    ? t('control.reading', {
      mix: obra.mix, window: win, min: best.tMin.toFixed(0), evap: best.eAvg.toFixed(2),
      wind: Math.max(...a.rows.slice(best.start, best.end + 1).map((r) => r.w)),
      low: a.tMin.toFixed(0), high: a.tMax.toFixed(0), humidity: a.rhMin, peak: a.wMax, hour: pad(a.wMaxHour),
    })
    : t('control.noWindow')

  return (
    <div className="space-y-4 md:space-y-6">
      {!embed && (
        <div className="flex flex-wrap items-center justify-between gap-3">
          <DayTabs />
        </div>
      )}
      <DemoNotice />
      <section className="on-dark rounded-[8px] bg-forest p-6 text-white md:p-10">
        <div className="flex flex-col gap-8 lg:flex-row lg:items-end lg:justify-between">
          <div className="max-w-2xl">
              <p className="text-xs font-bold uppercase tracking-widest text-sage">{t('Lectura')} · {dayLabel(fc.days[dayIdx].date, dayIdx, locale)}</p>
              <h1 className="mt-3 text-3xl font-bold leading-tight tracking-tight md:text-5xl">{t(title)}</h1>
            <p className="mt-4 flex flex-wrap items-center gap-x-4 gap-y-1 text-sm text-white/90 md:text-base">
              <span>{obra.name}</span>
              <span className="inline-flex items-center gap-1.5"><MapPin size={15} aria-hidden /> {obra.location}</span>
              <span className="inline-flex items-center gap-1.5"><Mountain size={15} aria-hidden /> {fmtAlt(obra.alt)} m s.n.m.</span>
            </p>
          </div>
          <div className="shrink-0">
            <p className="text-xs font-medium text-white/85">{t(ok ? 'Ventana horaria recomendada' : 'Mejor franja disponible')}</p>
            <span className="mt-2 inline-block rounded-[4px] bg-sage px-3 py-1.5 text-xl font-bold tabular-nums text-ink">{win}</span>
            <div className="mt-5">
              <Button variant="light" onClick={() => go('checklist')} className="w-full lg:w-auto">
                <ClipboardCheck size={16} aria-hidden /> {t('Ver checklist completo')}
              </Button>
            </div>
          </div>
        </div>
      </section>

      <section className="grid grid-cols-2 gap-3 md:gap-4 lg:grid-cols-4">
        <MetricCard label={t('Ventana recomendada')} value={best ? `${String(best.start).padStart(2, '0')}–${String(best.end + 1).padStart(2, '0')}` : '—'} unit="h" note={t('Hora local, UTC−5')} />
        <MetricCard label={t('Temperatura')} value={`${a.tMin.toFixed(0)}–${a.tMax.toFixed(0)}`} unit="°C" note={`${t('Amplitud')} ${(a.tMax - a.tMin).toFixed(0)} °C`} trend="up" />
        <MetricCard label={t('Viento')} value={String(a.wMax)} unit="km/h" note={`${t('Pico')} ${pad(a.wMaxHour)} · ${t('ref. a 10 m')}`} trend="up" />
        <MetricCard label={t('Altitud')} value={fmtAlt(obra.alt)} unit="m s.n.m." note={t('Punto de obra')} trend="flat" />
      </section>

      <section className="grid gap-4 md:gap-6 lg:grid-cols-2">
        <div className="space-y-4 md:space-y-6">
          <div className="rounded-[8px] border border-line bg-white p-6">
            <h2 className="text-base font-bold">{t('Lectura del día')}</h2>
            <p className="mt-3 text-sm leading-relaxed">{reading}</p>
            <div className="mt-5 flex flex-wrap gap-3">
              <Button onClick={() => go('checklist')}><ClipboardCheck size={16} aria-hidden /> {t('Ver checklist')}</Button>
              <Button variant="secondary" onClick={() => go('planner')}><CloudSun size={16} aria-hidden /> {t('Revisar pronóstico')}</Button>
            </div>
          </div>

          <div className="rounded-[8px] border border-line bg-white p-6">
            <h2 className="text-base font-bold">{t('Consulta rápida')}</h2>
            <p className="mt-1 text-sm text-muted">{t('control.quickQuestion', { when: qLabel })}</p>
            <div className="mt-4 flex flex-wrap gap-3">
              <div>
                <label htmlFor="qd" className="mb-1 block text-xs font-medium">{t('Día')}</label>
                <select id="qd" value={qDay} onChange={(e) => setQDay(Number(e.target.value))} className="h-10 rounded-[8px] border border-[#8a8a82] bg-white px-3 text-sm">
                  {fc.days.map((d, i) => <option key={d.date} value={i}>{dayLabel(d.date, i, locale)}</option>)}
                </select>
              </div>
              <div>
                <label htmlFor="qh" className="mb-1 block text-xs font-medium">{t('Hora de inicio')}</label>
                <select id="qh" value={qHour} onChange={(e) => setQHour(Number(e.target.value))} className="h-10 rounded-[8px] border border-[#8a8a82] bg-white px-3 text-sm tabular-nums">
                  {Array.from({ length: 24 }, (_, h) => <option key={h} value={h}>{pad(h)}</option>)}
                </select>
              </div>
            </div>
            {qv && (
              <div className={`mt-4 rounded-[8px] border-l-4 p-4 ${VERDICT[qv.level].c}`} role="status">
                <p className="text-sm font-bold">{t(VERDICT[qv.level].t)}</p>
                <p className="mt-1 text-xs">{t(VERDICT[qv.level].d)} {t('quick.window', { min: qv.minT.toFixed(1), evap: qv.maxE.toFixed(2), wind: qv.maxW })}</p>
                {qv.level > 0 && alt && (
                  <button onClick={() => { go('planner') }} className="mt-2 inline-flex cursor-pointer items-center gap-1 text-xs font-bold underline underline-offset-2">
                    {t('Alternativa')}: {dayLabel(fc.days[alt.dayIdx].date, alt.dayIdx, locale).toLowerCase()} {pad(alt.win.start)} — {pad(alt.win.end)} <ArrowRight size={12} aria-hidden />
                  </button>
                )}
              </div>
            )}
          </div>
        </div>

        <div className="h-fit rounded-[8px] border border-line bg-white p-6">
          <h2 className="text-base font-bold">{t('Agenda del día')}</h2>
          {agenda.length ? (
            <ol className="mt-3 divide-y divide-line">
              {agenda.map((x) => (
                <li key={x.l} className="flex items-baseline gap-5 py-3">
                  <span className={`w-14 text-sm tabular-nums ${x.hl ? 'font-bold text-forest' : 'text-muted'}`}>{x.t}</span>
                  <span className="flex-1">
                    <span className={`block text-sm ${x.hl ? 'font-bold text-forest' : 'font-medium'}`}>{t(x.l)}</span>
                    <span className="block text-xs text-muted">{t(x.d)}</span>
                  </span>
                  {x.hl && <span className="size-2 rounded-full bg-forest" aria-hidden />}
                </li>
              ))}
            </ol>
          ) : <p className="mt-3 text-sm text-muted">{t('Sin agenda: no quedan franjas de trabajo hoy.')}</p>}
        </div>
      </section>

      {!embed && <Freshness onExport={onExport} />}
      <p className="pb-4 text-xs leading-relaxed text-muted">
        {t('Los valores meteorológicos son referenciales. La decisión final requiere pronóstico local actualizado, ficha técnica del concreto y supervisión profesional.')}
      </p>
    </div>
  )
}
