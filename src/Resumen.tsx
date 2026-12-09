import { useEffect, useState } from 'react'
import { Check, Copy, Printer, X } from 'lucide-react'
import { fmtAlt, LEVEL_LABEL, pad, STATE_LABEL } from './lib/model'
import { downloadForecastPdf } from './lib/api-client'
import { dayLabel, fmtDateTime, validUntil } from './lib/forecast'
import { useApp } from './lib/store'
import { Button } from './ui'

export default function Resumen({ onClose }: { onClose: () => void }) {
  const { obra, a, fc, dayIdx, th } = useApp()
  const [copied, setCopied] = useState(false)
  const [exporting, setExporting] = useState(false)
  const [exportError, setExportError] = useState('')
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  }, [onClose])
  if (!a || !fc) return null
  const d = fc.days[dayIdx]
  const best = a.best
  const hrs = best ? a.rows.slice(best.start, best.end + 1) : []
  const src = fc.status === 'ml' ? 'Modelo AIRE en vivo' : fc.status === 'live' ? 'Servicio en vivo' : fc.status === 'cache' ? `Caché${fc.stale ? ' (desactualizada)' : ''}` : fc.status === 'fallback' ? 'Fuente de respaldo' : 'Datos de demostración'
  const text = [
    `VACIADO ANDINO — Resumen de condiciones previstas`,
    `Obra: ${obra.name} (${obra.location}) · ${fmtAlt(obra.alt)} m s.n.m. · ${obra.lat}, ${obra.lng}`,
    `Elemento: ${obra.element} · Temperatura de mezcla ingresada: ${obra.mix} °C`,
    `Fecha prevista: ${dayLabel(d.date, dayIdx)} ${d.date}`,
    `Mejor franja: ${best ? `${pad(best.start)} — ${pad(best.end)} (${LEVEL_LABEL[best.level]})` : 'sin franja disponible'} · Estado: ${STATE_LABEL[a.state]}`,
    `Fuente: ${fc.sourceLocal} · ${src} · Emitido ${fmtDateTime(fc.issuedAt)} · Vigente hasta ${fmtDateTime(validUntil(fc.issuedAt))} (UTC−5)`,
    `Apoyo a la planificación; no sustituye la decisión del ingeniero responsable.`,
  ].join('\n')
  const copy = async () => { try { await navigator.clipboard.writeText(text); setCopied(true); setTimeout(() => setCopied(false), 2000) } catch { /* noop */ } }
  const exportPdf = async () => {
    setExporting(true)
    setExportError('')
    try {
      await downloadForecastPdf({ lat: Number(obra.lat), lng: Number(obra.lng), alt: Number(obra.alt), mix: obra.mix }, obra.id)
    } catch {
      setExportError('No se pudo generar el PDF desde el backend. El resumen sigue disponible para imprimir desde el navegador.')
    } finally {
      setExporting(false)
    }
  }

  return (
    <div className="fixed inset-0 z-50 overflow-y-auto bg-ink/50 p-4 md:p-10 print:static print:bg-transparent print:p-0" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div role="dialog" aria-modal="true" aria-labelledby="rs" className="mx-auto w-full max-w-[800px] rounded-[8px] border border-line bg-white print:max-w-none print:border-0">
        <div className="flex items-center justify-between border-b border-line p-4 print:hidden">
          <h2 id="rs" className="text-base font-bold">Resumen para el cuaderno de obra</h2>
          <div className="flex gap-2">
            <Button variant="secondary" onClick={copy}>{copied ? <Check size={16} aria-hidden /> : <Copy size={16} aria-hidden />} {copied ? 'Copiado' : 'Copiar texto'}</Button>
            <Button onClick={exportPdf} disabled={exporting}><Printer size={16} aria-hidden /> {exporting ? 'Generando PDF…' : 'Descargar PDF'}</Button>
            <Button variant="ghost" className="size-10 px-0" onClick={onClose} aria-label="Cerrar"><X size={18} aria-hidden /></Button>
          </div>
        </div>
        {exportError && <p role="alert" className="mx-4 mt-4 rounded-[8px] border border-danger bg-[#F6D9D5] px-3 py-2 text-sm text-[#7A1F15] print:hidden">{exportError}</p>}
        <div id="print-area" className="space-y-5 p-6 md:p-8">
          <div className="flex items-start justify-between border-b-2 border-forest pb-4">
            <div><p className="text-sm font-bold tracking-[0.14em] text-forest">VACIADO ANDINO</p><h1 className="mt-1 text-xl font-bold">Condiciones previstas de vaciado</h1></div>
            <p className="text-right text-xs text-muted">{dayLabel(d.date, dayIdx)}<br /><span className="tabular-nums">{d.date}</span></p>
          </div>
          <dl className="grid gap-x-8 gap-y-2 text-sm md:grid-cols-2">
            {[['Obra', obra.name], ['Ubicación', `${obra.location} · ${obra.lat}, ${obra.lng}`], ['Altitud', `${fmtAlt(obra.alt)} m s.n.m.`], ['Elemento', obra.element], ['Temperatura de mezcla', `${obra.mix} °C (ingresada por el usuario)`], ['Estado', STATE_LABEL[a.state]]].map(([k, v]) => (
              <div key={k} className="flex justify-between gap-3 border-b border-line py-1.5"><dt className="text-muted">{k}</dt><dd className="text-right font-medium">{v}</dd></div>
            ))}
          </dl>
          <div className="rounded-[8px] border-2 border-forest p-4">
            <p className="text-xs font-bold uppercase tracking-wider text-forest">Mejor franja</p>
            <p className="mt-1 text-2xl font-bold tabular-nums">{best ? `${pad(best.start)} — ${pad(best.end)}` : 'Sin franja disponible'}</p>
          </div>
          {best && (
            <table className="w-full text-left text-sm">
              <thead><tr className="border-b border-line text-xs text-muted">{['Hora', 'T aire (°C)', 'HR (%)', 'Viento (km/h)', 'Evap. (kg/m²/h)', 'Estado'].map((h) => <th key={h} className="py-2 pr-2 font-medium">{h}</th>)}</tr></thead>
              <tbody className="tabular-nums">
                {hrs.map((r) => (
                  <tr key={r.h} className="border-b border-line"><td className="py-2 font-bold">{pad(r.h)}</td><td>{r.t.toFixed(1)}</td><td>{r.rh}</td><td>{r.w}</td><td>{r.e.toFixed(2)}</td><td className="font-medium">{LEVEL_LABEL[r.level]}</td></tr>
                ))}
              </tbody>
            </table>
          )}
          <dl className="space-y-1 text-xs text-muted">
            <div><dt className="inline font-bold text-ink">Fuente: </dt><dd className="inline">{fc.sourceLocal}. Estado de datos: {src}.</dd></div>
            <div><dt className="inline font-bold text-ink">Emitido: </dt><dd className="inline tabular-nums">{fmtDateTime(fc.issuedAt)} UTC−5</dd> · <dt className="inline font-bold text-ink">Vigente hasta: </dt><dd className="inline tabular-nums">{fmtDateTime(validUntil(fc.issuedAt))}</dd></div>
            <div><dt className="inline font-bold text-ink">Umbrales: </dt><dd className="inline">frío revisar &lt; {th.coldRev} °C, intermedio &lt; {th.coldInt} °C; evaporación intermedio ≥ {th.evapInt}, revisar ≥ {th.evapRev} kg/m²/h (ecuación de Uno, pendiente de verificación).</dd></div>
          </dl>
          <p className="border-t border-line pt-4 text-xs leading-relaxed text-muted">Este resumen es un apoyo a la planificación. Los valores son referenciales; el viento es a 10 m y no el de la superficie del elemento; no incluye lluvia, radiación ni nubosidad. La decisión final requiere pronóstico local actualizado, ficha técnica del concreto y supervisión profesional. No promete calidad del concreto ni ausencia de fisuras.</p>
        </div>
      </div>
    </div>
  )
}
