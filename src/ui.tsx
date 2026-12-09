import type { ButtonHTMLAttributes, ReactNode } from 'react'
import { AlertTriangle, ArrowDown, ArrowRight, ArrowUp, Check, CheckCircle2, Info, Minus, OctagonAlert, X } from 'lucide-react'
import { LEVEL_LABEL, STATE_LABEL, type Level } from './lib/model'
import { useI18n } from './lib/i18n'

/* ---------- Badge de estado ---------- */
const BADGE = [
  'bg-[#E4EFDD] text-[#1F3714] border-[#8DB87A]',
  'bg-[#FBEBC8] text-[#5C3B00] border-[#E8A020]',
  'bg-[#F6D9D5] text-[#7A1F15] border-[#C0392B]',
]
const BADGE_ICON = [CheckCircle2, AlertTriangle, OctagonAlert]

export function StatusBadge({ state, short }: { state: Level; short?: boolean }) {
  const { t } = useI18n()
  const Icon = BADGE_ICON[state]
  const label = t(short ? ['ESTABLE', 'ATENCIÓN', 'RIESGO'][state] : STATE_LABEL[state][0] + STATE_LABEL[state].slice(1).toLowerCase())
  return (
    <span className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-[4px] border px-2 py-0.5 text-[11px] font-bold tracking-wide ${BADGE[state]}`}>
      <Icon size={13} aria-hidden /> {label}
    </span>
  )
}

/* ---------- Botones ---------- */
type Variant = 'primary' | 'secondary' | 'ghost' | 'light'
const BTN: Record<Variant, string> = {
  primary: 'bg-forest text-white hover:bg-[#233a17] border-forest',
  secondary: 'bg-transparent text-forest border-forest hover:bg-forest/5',
  ghost: 'bg-transparent text-ink border-transparent hover:bg-black/5',
  light: 'bg-white text-forest border-white hover:bg-[#ecebe5]',
}
export function Button({ variant = 'primary', className = '', ...p }: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant }) {
  return (
    <button
      {...p}
      className={`inline-flex h-10 cursor-pointer items-center justify-center gap-2 rounded-[8px] border px-4 text-sm font-medium transition-colors disabled:opacity-50 ${BTN[variant]} ${className}`}
    />
  )
}

/* ---------- Tooltip técnico ---------- */
export function Tooltip({ source, time, children }: { source: string; time: string; children: ReactNode }) {
  const { t } = useI18n()
  return (
    <span className="group relative inline-flex">
      <span tabIndex={0} className="inline-flex cursor-help items-center rounded-[4px]">
        {children}
      </span>
      <span
        role="tooltip"
        className="pointer-events-none absolute bottom-full left-1/2 z-30 mb-2 hidden w-56 -translate-x-1/2 rounded-[8px] bg-ink p-3 text-left text-xs leading-relaxed text-white group-focus-within:block group-hover:block"
      >
        <span className="block text-[10px] font-bold tracking-wider text-sage">{t('FUENTE')}</span>
        <span className="block font-medium">{source}</span>
        <span className="mt-1.5 block text-[10px] font-bold tracking-wider text-sage">{t('Emitido')}</span>
        <span className="block">{time}</span>
      </span>
    </span>
  )
}

export const InfoHint = ({ source, time }: { source: string; time: string }) => {
  const { t } = useI18n()
  return (
    <Tooltip source={source} time={time}>
      <Info size={14} className="text-muted" aria-label={`${t('Fuente:')} ${source}. ${t('Emitido')} ${time}`} />
    </Tooltip>
  )
}

/* ---------- Tarjeta de métrica ---------- */
export function MetricCard({
  label, value, unit, note, trend,
}: { label: string; value: string; unit?: string; note?: string; trend?: 'up' | 'down' | 'flat' }) {
  const { t } = useI18n()
  const T = trend === 'up' ? ArrowUp : trend === 'down' ? ArrowDown : trend === 'flat' ? ArrowRight : null
  return (
    <div className="flex flex-col rounded-[8px] border border-line bg-white p-5">
      <div className="flex items-center justify-between">
        <span className="text-xs font-medium uppercase tracking-wider text-muted">{label}</span>
        {T && <T size={16} className="text-forest" aria-label={t(`Tendencia ${trend}`)} />}
      </div>
      <div className="mt-3 flex items-baseline gap-1.5">
        <span className="text-3xl font-bold tabular-nums tracking-tight">{value}</span>
        {unit && <span className="text-sm font-medium text-muted">{unit}</span>}
      </div>
      {note && <span className="mt-1 text-xs text-muted">{note}</span>}
    </div>
  )
}

/* ---------- Franja horaria (estado) ---------- */
const HOUR_STYLE = ['bg-sage text-ink', 'bg-amber text-ink', 'bg-danger text-white']
const HOUR_ICON = [Check, Minus, X]
export function HourBand({ level, className = '' }: { level: Level; className?: string }) {
  const { t } = useI18n()
  const I = HOUR_ICON[level]
  return (
    <div className={`flex h-9 items-center justify-center gap-1 rounded-[4px] text-[10px] font-bold ${HOUR_STYLE[level]} ${className}`} title={t(LEVEL_LABEL[level])}>
      <I size={14} strokeWidth={3} aria-label={t(LEVEL_LABEL[level])} />
    </div>
  )
}
export const HourBandFull = ({ level }: { level: Level }) => {
  const { t } = useI18n()
  const I = HOUR_ICON[level]
  return (
    <span className={`inline-flex h-8 items-center gap-1.5 rounded-[4px] px-3 text-[11px] font-bold tracking-wide ${HOUR_STYLE[level]}`}>
      <I size={13} strokeWidth={3} aria-hidden /> {t(LEVEL_LABEL[level])}
    </span>
  )
}

/* ---------- Input de temperatura con °C ---------- */
export function TempInput({ id, label, value, onChange }: { id: string; label: string; value: number; onChange: (v: number) => void }) {
  const { t } = useI18n()
  return (
    <div>
      <label htmlFor={id} className="mb-1.5 block text-xs font-medium text-ink">{t(label)}</label>
      <div className="flex h-10 items-center rounded-[8px] border border-[#8a8a82] bg-white focus-within:border-forest focus-within:outline-2 focus-within:outline-offset-1 focus-within:outline-forest">
        <input
          id={id} type="number" inputMode="decimal" step={0.5} value={Number.isNaN(value) ? '' : value}
          onChange={(e) => onChange(e.target.value === '' ? NaN : Number(e.target.value))}
          className="h-full min-w-0 flex-1 rounded-l-[8px] bg-transparent px-3 text-sm tabular-nums outline-none"
        />
        <span className="flex h-full items-center rounded-r-[8px] border-l border-line bg-sand px-3 text-sm font-medium text-muted">°C</span>
      </div>
    </div>
  )
}

export const fieldCls =
  'h-10 w-full rounded-[8px] border border-[#8a8a82] bg-white px-3 text-sm outline-none focus:border-forest focus:outline-2 focus:outline-offset-1 focus:outline-forest'
