import { Database, FileText, RefreshCw, WifiOff } from 'lucide-react'
import { dayLabel, dayShort, fmtDateTime, validUntil, type Status } from './lib/forecast'
import { useI18n } from './lib/i18n'
import { useApp } from './lib/store'
import { Button } from './ui'

export function DayTabs() {
  const { fc, dayIdx, setDayIdx } = useApp()
  const { locale, t } = useI18n()
  return (
    <div role="tablist" aria-label={t('Día del pronóstico')} className="inline-flex rounded-[8px] border border-line bg-white p-1">
      {fc?.days.map((d, i) => (
        <button key={d.date} role="tab" aria-selected={dayIdx === i} onClick={() => setDayIdx(i)}
          className={`cursor-pointer rounded-[4px] px-3 py-1.5 text-sm ${dayIdx === i ? 'bg-forest font-bold text-white' : 'font-medium text-ink hover:bg-black/5'}`}>
          {dayLabel(d.date, i, locale)} <span className={`text-xs tabular-nums ${dayIdx === i ? 'text-white/80' : 'text-muted'}`}>{dayShort(d.date)}</span>
        </button>
      ))}
    </div>
  )
}

const ST: Record<Status, { t: string; c: string }> = {
  live: { t: 'EN VIVO', c: 'bg-[#E4EFDD] text-[#1F3714] border-[#8DB87A]' },
  ml: { t: 'MODELO AIRE', c: 'bg-[#DCEBF2] text-[#173B4A] border-[#78A8B8]' },
  cache: { t: 'CACHÉ', c: 'bg-[#FBEBC8] text-[#5C3B00] border-[#E8A020]' },
  fallback: { t: 'RESPALDO', c: 'bg-[#FBEBC8] text-[#5C3B00] border-[#E8A020]' },
  demo: { t: 'DEMOSTRACIÓN', c: 'bg-[#F6D9D5] text-[#7A1F15] border-[#C0392B]' },
}

export function Freshness({ onExport }: { onExport?: () => void }) {
  const { fc, loading, refresh } = useApp()
  const { locale, t } = useI18n()
  if (!fc) return null
  const statusKey = fc.status === 'ml' ? 'MODELO AIRE' : fc.status === 'live' ? 'EN VIVO' : fc.status === 'cache' ? 'CACHÉ' : fc.status === 'fallback' ? 'RESPALDO' : 'DEMOSTRACIÓN'
  const s = { ...ST[fc.status], t: t(statusKey) }
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-2 rounded-[8px] border border-line bg-white px-4 py-2.5 text-xs">
      <span className={`inline-flex items-center gap-1.5 rounded-[4px] border px-2 py-0.5 text-[11px] font-bold tracking-wide ${s.c}`}>
        {fc.status === 'demo' ? <WifiOff size={12} aria-hidden /> : <Database size={12} aria-hidden />} {s.t}{fc.stale ? ' · DESACTUALIZADO' : ''}
      </span>
      <span className="text-muted">{t('Fuente:')} <span className="font-medium text-ink">{fc.sourceLocal}</span></span>
      <span className="text-muted">{t('Emitido')} <span className="font-medium tabular-nums text-ink">{fmtDateTime(fc.issuedAt, locale)}</span> (UTC−5)</span>
      <span className="text-muted">{t('Vigente hasta')} <span className="font-medium tabular-nums text-ink">{fmtDateTime(validUntil(fc.issuedAt), locale)}</span></span>
      <span className="ml-auto flex gap-2">
        <Button variant="ghost" className="h-8 px-2 text-xs" onClick={refresh} disabled={loading}>
          <RefreshCw size={13} className={loading ? 'animate-spin' : ''} aria-hidden /> {loading ? t('Actualizando…') : t('Actualizar')}
        </Button>
        {onExport && <Button variant="secondary" className="h-8 px-3 text-xs" onClick={onExport}><FileText size={13} aria-hidden /> {t('Exportar resumen')}</Button>}
      </span>
    </div>
  )
}

export function Loading() {
  const { t } = useI18n()
  return (
    <div className="space-y-4" role="status" aria-live="polite">
      <div className="h-56 animate-pulse rounded-[8px] bg-forest/80" />
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">{[0, 1, 2, 3].map((i) => <div key={i} className="h-28 animate-pulse rounded-[8px] bg-[#e7e5de]" />)}</div>
      <p className="text-sm text-muted">{t('Consultando pronóstico para la ubicación de la obra…')}</p>
    </div>
  )
}

export function DemoNotice() {
  const { fc } = useApp()
  const { t } = useI18n()
  if (fc?.status !== 'demo') return null
  return (
    <div role="alert" className="flex items-start gap-2 rounded-[8px] border border-danger bg-[#F6D9D5] px-4 py-3 text-sm text-[#7A1F15]">
      <WifiOff size={16} className="mt-0.5 shrink-0" aria-hidden />
      <span>{t('Sin conexión con el servicio meteorológico. Se muestran valores de demostración que no corresponden a la obra. No los use para decidir un vaciado.')}</span>
    </div>
  )
}
