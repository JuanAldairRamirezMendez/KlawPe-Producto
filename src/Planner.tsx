import { useEffect, useRef, useState } from 'react'
import { Droplets, MapPin, Pencil, Snowflake, Thermometer, Wind } from 'lucide-react'
import { ELEMENTS, fmtAlt, LEVEL_LABEL, pad, type Row, type Thresholds } from './lib/model'
import { dayLabel } from './lib/forecast'
import { useApp } from './lib/store'
import { useI18n } from './lib/i18n'
import { Button, HourBand, HourBandFull, InfoHint, StatusBadge, TempInput, fieldCls } from './ui'
import { DayTabs, DemoNotice, Freshness } from './parts'

const COL = 56
const LABEL = 132
const COLD = ['Bajo', 'Medio', 'Alto']
const RISK_BG = ['bg-[#E4EFDD] text-[#1F3714]', 'bg-[#FBEBC8] text-[#5C3B00]', 'bg-[#F6D9D5] text-[#7A1F15]']

function NumField({ id, label, value, step, onChange, unit }: { id: string; label: string; value: number; step: number; onChange: (v: number) => void; unit: string }) {
  const { t } = useI18n()
  return (
    <div>
      <label htmlFor={id} className="mb-1 block text-xs font-medium">{t(label)}</label>
      <div className="flex h-9 items-center rounded-[8px] border border-[#8a8a82] bg-white focus-within:outline-2 focus-within:outline-offset-1 focus-within:outline-forest">
        <input id={id} type="number" step={step} value={value} onChange={(e) => e.target.value !== '' && onChange(Number(e.target.value))} className="h-full min-w-0 flex-1 bg-transparent px-2.5 text-sm tabular-nums outline-none" />
        <span className="px-2.5 text-xs text-muted">{unit}</span>
      </div>
    </div>
  )
}

function TempChart({ rows, sel, onSel }: { rows: Row[]; sel: number; onSel: (h: number) => void }) {
  const { t } = useI18n()
  const all = rows.flatMap((r) => [r.t, r.gfsT])
  const lo = Math.floor(Math.min(...all) - 1), hi = Math.ceil(Math.max(...all) + 1)
  const X = (h: number) => 8 + (h / 23) * 284
  const Y = (v: number) => 8 + (1 - (v - lo) / (hi - lo)) * 84
  const line = (f: (r: Row) => number) => rows.map((r, i) => `${i ? 'L' : 'M'}${X(r.h).toFixed(1)} ${Y(f(r)).toFixed(1)}`).join(' ')
  return (
    <svg viewBox="0 0 300 120" className="mt-4 w-full" role="img" aria-label={t('Temperatura horaria: GFS frente a modelo local')}>
      {[lo, (lo + hi) / 2, hi].map((v) => (
        <g key={v}><line x1="8" x2="292" y1={Y(v)} y2={Y(v)} stroke="#dedcd4" /><text x="8" y={Y(v) - 2} fontSize="8" fill="#66665f">{v.toFixed(0)} °C</text></g>
      ))}
      <path d={line((r) => r.gfsT)} fill="none" stroke="#66665f" strokeWidth="1.5" strokeDasharray="4 3" />
      <path d={line((r) => r.t)} fill="none" stroke="#2D4A1E" strokeWidth="2" />
      <line x1={X(sel)} x2={X(sel)} y1="6" y2="94" stroke="#1A1A18" strokeWidth="1" />
      {rows.map((r) => <rect key={r.h} x={X(r.h) - 6} y="0" width="12" height="96" fill="transparent" className="cursor-pointer" onClick={() => onSel(r.h)} />)}
      {[0, 6, 12, 18, 23].map((h) => <text key={h} x={X(h)} y="110" fontSize="8" textAnchor="middle" fill="#66665f">{pad(h)}</text>)}
    </svg>
  )
}

export default function Planner({ edit, onExport }: { edit: () => void; onExport: () => void }) {
  const { obra, updateActive, a, fc, dayIdx, th, setTh, nowHour } = useApp()
  const { locale, t } = useI18n()
  const [sel, setSel] = useState<number | null>(null)
  const scroller = useRef<HTMLDivElement>(null)
  const startH = a?.best?.start ?? 8
  useEffect(() => { setSel(null); scroller.current?.scrollTo({ left: Math.max(0, startH * COL - 120) }) }, [dayIdx, startH])
  if (!a || !fc) return null
  const cur = a.rows[sel ?? startH]
  const best = a.best
  const setT = (p: Partial<Thresholds>) => setTh({ ...th, ...p })

  const lbl = (icon: React.ReactNode, text: string, unit?: string) => (
    <div className="sticky left-0 z-10 flex shrink-0 items-center gap-2 bg-white pr-2 text-xs font-medium" style={{ width: LABEL }}>
      {icon}<span>{t(text)}{unit && <span className="block text-[10px] font-normal text-muted">{t(unit)}</span>}</span>
    </div>
  )
  const isNow = (h: number) => dayIdx === 0 && h === nowHour

  return (
    <div className="space-y-4 md:space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3"><DayTabs /><StatusBadge state={a.state} /></div>
      <DemoNotice />
      <Freshness onExport={onExport} />
      <div className="grid gap-4 md:gap-6 lg:grid-cols-[272px_minmax(0,1fr)] xl:grid-cols-[272px_minmax(0,1fr)_300px]">
        <aside className="h-fit rounded-[8px] border border-line bg-white p-5">
          <div className="flex items-start justify-between gap-2">
            <h2 className="text-xs font-bold uppercase tracking-wider text-muted">{t('Obra activa')}</h2>
            <Button variant="ghost" className="-mr-2 -mt-2 h-10 px-2 text-xs" onClick={edit}><Pencil size={13} aria-hidden /> {t('Editar')}</Button>
          </div>
          <p className="mt-2 text-base font-bold leading-snug">{obra.name}</p>
          <p className="mt-1 flex items-center gap-1.5 text-sm text-muted"><MapPin size={14} aria-hidden /> {obra.location}</p>
          <dl className="mt-4 space-y-2.5 border-t border-line pt-4 text-sm">
            {[['Coordenadas', `${obra.lat}, ${obra.lng}`], ['Altitud', `${fmtAlt(obra.alt)} m s.n.m.`]].map(([k, v]) => (
              <div key={k} className="flex justify-between gap-2"><dt className="text-muted">{k}</dt><dd className="font-medium tabular-nums">{v}</dd></div>
            ))}
          </dl>
          <div className="mt-4 space-y-4 border-t border-line pt-4">
            <div>
              <label htmlFor="el" className="mb-1.5 block text-xs font-medium">{t('Tipo de elemento')}</label>
              <select id="el" className={fieldCls} value={obra.element} onChange={(e) => updateActive({ element: e.target.value })}>
                {ELEMENTS.map((x) => <option key={x}>{x}</option>)}
              </select>
            </div>
            <TempInput id="mix" label="Temperatura de mezcla" value={obra.mix} onChange={(v) => updateActive({ mix: v })} />
            <p className="text-xs leading-relaxed text-muted">{t('La ingresa el usuario; el modelo no la predice. Afecta solo la evaporación estimada.')}</p>
          </div>
          <details className="mt-4 border-t border-line pt-4">
            <summary className="cursor-pointer text-xs font-bold uppercase tracking-wider text-muted">{t('Umbrales configurables')}</summary>
            <div className="mt-3 grid grid-cols-2 gap-3">
              <NumField id="t1" label="Frío: revisar <" value={th.coldRev} step={0.5} unit="°C" onChange={(v) => setT({ coldRev: v })} />
              <NumField id="t2" label="Frío: interm. <" value={th.coldInt} step={0.5} unit="°C" onChange={(v) => setT({ coldInt: v })} />
              <NumField id="t3" label="Evap. interm. ≥" value={th.evapInt} step={0.1} unit="kg" onChange={(v) => setT({ evapInt: v })} />
              <NumField id="t4" label="Evap. revisar ≥" value={th.evapRev} step={0.1} unit="kg" onChange={(v) => setT({ evapRev: v })} />
              <NumField id="t5" label="Inicio jornada" value={th.workStart} step={1} unit="h" onChange={(v) => setT({ workStart: Math.min(20, Math.max(0, v)) })} />
              <NumField id="t6" label="Fin jornada" value={th.workEnd} step={1} unit="h" onChange={(v) => setT({ workEnd: Math.min(23, Math.max(2, v)) })} />
            </div>
            <p className="mt-2 text-xs text-muted">{t('Evaporación en kg/m²/h. Se guardan en este dispositivo.')}</p>
          </details>
        </aside>

        <div className="min-w-0 space-y-4 md:space-y-6">
          <section className="rounded-[8px] border border-line bg-white p-5">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              <div>
                <h1 className="flex items-center gap-2 text-base font-bold">{t('Línea de tiempo horaria')} <InfoHint source={fc.sourceLocal} time={new Date(fc.issuedAt).toLocaleString(locale === 'qu' ? 'qu-PE' : locale === 'ay' ? 'ay-PE' : 'es-PE', { timeZone: 'America/Lima' })} /></h1>
                <p className="text-xs text-muted">{dayLabel(fc.days[dayIdx].date, dayIdx, locale)} · 00:00 – 23:00 · UTC−5 · {t('viento referencial a 10 m')}</p>
              </div>
              <div className="flex flex-wrap gap-2">{([0, 1, 2] as const).map((l) => <HourBandFull key={l} level={l} />)}</div>
            </div>
            <div ref={scroller} className="overflow-x-auto pb-2">
              <div className="relative space-y-1.5 pt-7" style={{ width: LABEL + COL * 24 }}>
                {best && (
                  <div className="pointer-events-none absolute bottom-0 top-0 z-20 rounded-[8px] border-2 border-forest" style={{ left: LABEL + best.start * COL - 2, width: COL * 3 + 4 }}>
                    <span className="absolute left-1/2 top-0 -translate-x-1/2 whitespace-nowrap rounded-b-[4px] bg-forest px-2 py-0.5 text-[10px] font-bold tracking-wider text-white">{t('MEJOR FRANJA')}</span>
                  </div>
                )}
                <div className="flex items-center">
                  {lbl(null, 'Hora')}
                  {a.rows.map((r) => (
                    <button key={r.h} onClick={() => setSel(r.h)} aria-pressed={cur.h === r.h}
                      className={`cursor-pointer text-center text-xs tabular-nums ${cur.h === r.h ? 'font-bold text-forest underline underline-offset-4' : 'text-muted'}`} style={{ width: COL }}>
                      {pad(r.h)}{isNow(r.h) && <span className="block text-[9px] font-bold text-ink">{t('AHORA')}</span>}
                    </button>
                  ))}
                </div>
                <div className="flex items-center">
                  {lbl(null, 'Estado')}
                  {a.rows.map((r) => <div key={r.h} className={`px-0.5 ${dayIdx === 0 && r.h < nowHour ? 'opacity-40' : ''}`} style={{ width: COL }}><HourBand level={r.level} /></div>)}
                </div>
                {[
                  { i: <Thermometer size={14} aria-hidden />, n: 'Temperatura', u: '°C aire', f: (r: Row) => r.t.toFixed(0) },
                  { i: <Droplets size={14} aria-hidden />, n: 'Humedad rel.', u: '%', f: (r: Row) => r.rh },
                  { i: <Wind size={14} aria-hidden />, n: 'Viento', u: 'km/h · 10 m', f: (r: Row) => r.w },
                ].map((m) => (
                  <div key={m.n} className="flex items-center border-t border-line py-1.5">
                    {lbl(m.i, m.n, m.u)}
                    {a.rows.map((r) => <div key={r.h} className="text-center text-sm tabular-nums" style={{ width: COL }}>{m.f(r)}</div>)}
                  </div>
                ))}
                <div className="flex items-center border-t border-line pt-2">
                  {lbl(<Snowflake size={14} aria-hidden />, 'Riesgo de frío', `T < ${th.coldInt} °C`)}
                  {a.rows.map((r) => <div key={r.h} className="px-0.5" style={{ width: COL }}><div className={`flex h-8 items-center justify-center rounded-[4px] text-[11px] font-medium ${RISK_BG[r.cold]}`}>{t(COLD[r.cold])}</div></div>)}
                </div>
                <div className="flex items-center pb-1">
                  {lbl(<Droplets size={14} aria-hidden />, 'Evaporación est.', 'kg/m²/h')}
                  {a.rows.map((r) => <div key={r.h} className="px-0.5" style={{ width: COL }}><div className={`flex h-8 items-center justify-center rounded-[4px] text-[11px] font-medium tabular-nums ${RISK_BG[r.ev]}`}>{r.e.toFixed(2)}</div></div>)}
                </div>
              </div>
            </div>
            <p className="mt-3 text-xs leading-relaxed text-muted">
              {t('Evaporación con la ecuación de Uno [pendiente de verificación frente a norma técnica]. Lluvia, radiación solar y nubosidad no están incluidas. La mejor franja se busca dentro de la jornada.')} ({pad(th.workStart)} – {pad(th.workEnd)}).
            </p>
          </section>

          <section className="rounded-[8px] border border-line bg-white p-5">
            <h2 className="text-base font-bold">{t('Ranking de franjas de 3 horas')}</h2>
            {a.ranking.length ? (
              <ol className="mt-3 divide-y divide-line">
                {a.ranking.map((w, i) => (
                  <li key={w.start} className="flex flex-wrap items-center gap-x-4 gap-y-1 py-2.5 text-sm">
                    <span className="w-5 text-xs font-bold tabular-nums text-muted">{i + 1}</span>
                    <span className="w-28 font-bold tabular-nums">{pad(w.start)} — {pad(w.end)}</span>
                    <HourBandFull level={w.level} />
                    <span className="text-xs tabular-nums text-muted">mín. {w.tMin.toFixed(1)} °C · evap. {w.eAvg.toFixed(2)} kg/m²/h</span>
                  </li>
                ))}
              </ol>
            ) : <p className="mt-3 text-sm text-muted">{t('No hay franjas dentro de la jornada restante.')}</p>}
          </section>
        </div>

        <aside className="h-fit rounded-[8px] border border-line bg-white p-5 lg:col-span-2 xl:col-span-1">
          <h2 className="flex items-center gap-2 text-base font-bold">{t('GFS vs Downscaling 3 km')} <InfoHint source={`${fc.sourceGfs} | ${fc.sourceLocal}`} time={new Date(fc.issuedAt).toLocaleString(locale === 'qu' ? 'qu-PE' : locale === 'ay' ? 'ay-PE' : 'es-PE', { timeZone: 'America/Lima' })} /></h2>
          <p className="text-xs text-muted">{t('Hora')}: <span className="font-bold tabular-nums text-ink">{pad(cur.h)}</span> · {t(LEVEL_LABEL[cur.level])}</p>
          <div className="mt-4 grid grid-cols-2 gap-3">
            <div className="rounded-[8px] border border-line p-3">
              <p className="text-[10px] font-bold uppercase tracking-wider text-muted">GFS</p>
              <p className="mt-2 text-2xl font-bold tabular-nums">{cur.gfsT.toFixed(1)}<span className="text-sm font-medium text-muted"> °C</span></p>
              <p className="mt-1 text-sm tabular-nums">{cur.gfsW} <span className="text-xs text-muted">km/h</span></p>
            </div>
            <div className="rounded-[8px] border-2 border-forest bg-[#E4EFDD]/50 p-3">
              <p className="text-[10px] font-bold uppercase tracking-wider text-forest">Downscaling 3 km</p>
              <p className="mt-2 text-2xl font-bold tabular-nums">{cur.t.toFixed(1)}<span className="text-sm font-medium text-muted"> °C</span></p>
              <p className="mt-1 text-sm tabular-nums">{cur.w} <span className="text-xs text-muted">km/h</span></p>
            </div>
          </div>
          <p className="mt-3 flex items-center gap-1.5 text-xs font-medium text-forest"><MapPin size={13} aria-hidden /> {t('Downscaling localizado en su obra')}</p>
          <TempChart rows={a.rows} sel={cur.h} onSel={setSel} />
          <p className="mt-1 flex gap-4 text-[11px] text-muted"><span><span className="mr-1 inline-block h-0.5 w-4 bg-forest align-middle" />Local</span><span><span className="mr-1 inline-block w-4 border-t-2 border-dashed border-muted align-middle" />GFS</span></p>
          <p className="mt-3 border-t border-line pt-3 text-xs leading-relaxed text-muted">
            Diferencia de temperatura: <span className="font-medium tabular-nums text-ink">{(cur.gfsT - cur.t).toFixed(1)} °C</span>; de viento: <span className="font-medium tabular-nums text-ink">{cur.gfsW - cur.w} km/h</span>.
          </p>
        </aside>
      </div>
    </div>
  )
}
