import { useState } from 'react'
import { Plus } from 'lucide-react'
import { Button, HourBand, HourBandFull, InfoHint, MetricCard, StatusBadge, TempInput, Tooltip } from './ui'
import { useI18n } from './lib/i18n'

const sw = [['Fondo', '#F5F4F0'], ['Primario', '#2D4A1E'], ['Positivo', '#8DB87A'], ['Alerta', '#E8A020'], ['Error', '#C0392B'], ['Texto', '#1A1A18']]

const Block = ({ title, children }: { title: string; children: React.ReactNode }) => {
  const { t } = useI18n()
  return (
    <section className="rounded-[8px] border border-line bg-white p-6">
      <h2 className="mb-4 text-xs font-bold uppercase tracking-wider text-muted">{t(title)}</h2>
      {children}
    </section>
  )
}

export default function System() {
  const [t, setT] = useState(22)
  const { t: tr } = useI18n()
  return (
    <div className="space-y-4 md:space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">{tr('Sistema de diseño')}</h1>
        <p className="mt-1 text-sm text-muted">{tr('Inter 400 / 500 / 700 · radio 8 px en tarjetas, 4 px en badges · sin sombras ni gradientes.')}</p>
      </div>
      <Block title="Paleta">
        <div className="grid grid-cols-3 gap-3 md:grid-cols-6">
          {sw.map(([n, c]) => (
            <div key={c}><div className="h-14 rounded-[8px] border border-line" style={{ background: c }} /><p className="mt-1.5 text-xs font-medium">{tr(n)}</p><p className="text-xs tabular-nums text-muted">{c}</p></div>
          ))}
        </div>
      </Block>
      <div className="grid gap-4 md:gap-6 lg:grid-cols-2">
        <Block title="Badge de estado">
          <div className="flex flex-wrap gap-3">{([0, 1, 2] as const).map((s) => <StatusBadge key={s} state={s} short />)}</div>
        </Block>
        <Block title="Botones">
          <div className="flex flex-wrap gap-3">
            <Button><Plus size={16} aria-hidden /> {tr('Primario')}</Button>
            <Button variant="secondary">{tr('Secundario')}</Button>
            <Button variant="ghost">{tr('Ghost')}</Button>
          </div>
        </Block>
        <Block title="Franja horaria">
          <div className="flex flex-wrap items-center gap-4">
            {([0, 1, 2] as const).map((l) => (
              <div key={l} className="flex items-center gap-3"><div className="w-14"><HourBand level={l} /></div><HourBandFull level={l} /></div>
            ))}
          </div>
        </Block>
        <Block title="Input de temperatura">
          <div className="max-w-[240px]"><TempInput id="sys-t" label="Temperatura de mezcla" value={t} onChange={setT} /></div>
        </Block>
        <Block title="Tooltip técnico">
          <div className="flex items-center gap-2 pt-24 text-sm">
            {tr('Temperatura')} 12.0 °C
            <InfoHint source="Downscaling 3 km" time={`${tr('Hoy')} 05:00 UTC−5`} />
            <Tooltip source="GFS 0.25°" time={`${tr('Hoy')} 05:00 UTC−5`}><span className="rounded-[4px] border border-line px-2 py-0.5 text-xs">{tr('Pasar el cursor')}</span></Tooltip>
          </div>
        </Block>
        <Block title="Tarjeta de métrica">
          <div className="grid grid-cols-2 gap-3">
            <MetricCard label={tr('Temperatura')} value="1–17" unit="°C" note={tr('Rango del día')} trend="up" />
            <MetricCard label={tr('Humedad')} value="30" unit="%" note={tr('Mínima 15:00')} trend="down" />
          </div>
        </Block>
      </div>
      <Block title="Pantalla 01 · versión móvil 390 px">
        <div className="mx-auto h-[780px] w-[390px] max-w-full overflow-hidden rounded-[8px] border border-[#8a8a82]">
          <iframe title="Centro de control móvil" src="?embed=1" className="h-full w-full" />
        </div>
      </Block>
    </div>
  )
}
