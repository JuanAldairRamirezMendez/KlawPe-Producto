import { useMemo, useState } from 'react'
import { Mountain, Plus } from 'lucide-react'
import { analyzeDay, fmtAlt, pad, type Obra } from './lib/model'
import { dayLabel, useForecast } from './lib/forecast'
import { useApp } from './lib/store'
import { useI18n } from './lib/i18n'
import { HourBand, StatusBadge, MetricCard } from './ui'
import { DayTabs } from './parts'

export default function Compare({ register }: { register: () => void }) {
  const { obras, obra, th, dayIdx, fc } = useApp()
  const { locale, t } = useI18n()
  const [bId, setBId] = useState(obras.find((o) => o.id !== obra.id)?.id ?? '')
  const other = obras.find((o) => o.id === bId)
  const A = useSiteData(obra)
  const B = useSiteData(other)

  function useSiteData(o?: Obra) {
    const { data, loading } = useForecast(o)
    const a = useMemo(() => (data && o ? analyzeDay(data.days[dayIdx], o.mix, th) : null), [data, o, dayIdx, th])
    return { o, a, loading, status: data?.status }
  }

  if (obras.length < 2) {
    return (
      <div className="rounded-[8px] border border-line bg-white p-8 text-center">
        <h1 className="text-xl font-bold">{t('Comparar el mismo proyecto en dos ubicaciones')}</h1>
        <p className="mx-auto mt-2 max-w-md text-sm text-muted">{t('Registre una segunda ubicación a distinta altitud para comparar frío, evaporación y mejor franja.')}</p>
        <button onClick={register} className="mt-4 inline-flex min-h-11 cursor-pointer items-center gap-2 rounded-[8px] bg-forest px-4 text-sm font-medium text-white"><Plus size={16} aria-hidden /> {t('Registrar obra')}</button>
      </div>
    )
  }

  const cols = [A, B]
  return (
    <div className="space-y-4 md:space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">{t('Comparar ubicaciones')}</h1>
          <p className="mt-1 text-sm text-muted">{fc ? dayLabel(fc.days[dayIdx].date, dayIdx, locale) : ''} · {t('mismos umbrales y misma temperatura de mezcla de cada obra.')}</p>
        </div>
        <DayTabs />
      </div>
      <div className="grid gap-4 md:gap-6 lg:grid-cols-2">
        <div className="rounded-[8px] border border-line bg-white p-5">
          <p className="text-xs font-bold uppercase tracking-wider text-muted">{t('Obra A · activa')}</p>
          <p className="mt-1 text-base font-bold">{obra.name}</p>
        </div>
        <div className="rounded-[8px] border border-line bg-white p-5">
          <label htmlFor="bsel" className="text-xs font-bold uppercase tracking-wider text-muted">{t('Obra B · comparar con')}</label>
          <select id="bsel" value={bId} onChange={(e) => setBId(e.target.value)} className="mt-1 h-10 w-full rounded-[8px] border border-[#8a8a82] bg-white px-3 text-sm font-medium">
            {obras.filter((o) => o.id !== obra.id).map((o) => <option key={o.id} value={o.id}>{o.name}</option>)}
          </select>
        </div>
        {cols.map((c, i) => (
          <section key={i} className="space-y-3">
            {!c.a || !c.o ? <div className="h-64 animate-pulse rounded-[8px] bg-[#e7e5de]" role="status" aria-label={t('Cargando')} /> : (
              <>
                <div className="rounded-[8px] border border-line bg-white p-5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="inline-flex items-center gap-1.5 text-sm font-medium"><Mountain size={15} aria-hidden /> {fmtAlt(c.o.alt)} m s.n.m. · {c.o.location}</span>
                    <StatusBadge state={c.a.state} />
                  </div>
                  <p className="mt-4 text-xs font-medium uppercase tracking-wider text-muted">{t('Mejor franja')}</p>
                  <p className="text-3xl font-bold tabular-nums tracking-tight">{c.a.best ? `${pad(c.a.best.start)} — ${pad(c.a.best.end)}` : t('Sin franja')}</p>
                  <div className="mt-4 overflow-x-auto">
                    <div className="grid min-w-[480px] grid-cols-[repeat(24,minmax(0,1fr))] gap-0.5">
                      {c.a.rows.map((r) => <HourBand key={r.h} level={r.level} className="h-6" />)}
                    </div>
                    <div className="mt-1 flex min-w-[480px] justify-between text-[10px] tabular-nums text-muted"><span>00</span><span>06</span><span>12</span><span>18</span><span>23</span></div>
                  </div>
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <MetricCard label={t('Temperatura')} value={`${c.a.tMin.toFixed(0)}–${c.a.tMax.toFixed(0)}`} unit="°C" />
                  <MetricCard label={t('Evap. máx.')} value={Math.max(...c.a.rows.map((r) => r.e)).toFixed(2)} unit="kg/m²/h" />
                  <MetricCard label={t('Horas favorables')} value={String(c.a.rows.filter((r) => r.h >= th.workStart && r.h <= th.workEnd && r.level === 0).length)} unit={t('h de jornada')} />
                  <MetricCard label={t('Viento pico')} value={String(c.a.wMax)} unit="km/h" />
                </div>
              </>
            )}
          </section>
        ))}
      </div>
      {A.a && B.a && A.o && B.o && (
        <div className="rounded-[8px] border border-line bg-white p-5 text-sm leading-relaxed">
          <h2 className="text-base font-bold">{t('Lectura comparada')}</h2>
          <p className="mt-2">
            {t('compare.summary', {
              name: B.o.name,
              altitude: Math.abs(Number(B.o.alt) - Number(A.o.alt)) > 0
                ? `${fmtAlt(Math.abs(Number(B.o.alt) - Number(A.o.alt)))} m ${t(Number(B.o.alt) > Number(A.o.alt) ? 'más arriba' : 'más abajo')}`
                : t('a la misma altitud'),
              tempDifference: (B.a.tMin - A.a.tMin).toFixed(1),
              favorableHours: B.a.rows.filter((r) => r.h >= th.workStart && r.h <= th.workEnd && r.level === 0).length - A.a.rows.filter((r) => r.h >= th.workStart && r.h <= th.workEnd && r.level === 0).length,
            })}
          </p>
        </div>
      )}
    </div>
  )
}
