import { useRef, useState } from 'react'
import { LocateFixed, Mountain, Trash2, X } from 'lucide-react'
import { ELEMENTS, num, validateObra, type Obra } from './lib/model'
import { useI18n } from './lib/i18n'
import { useDialogFocus } from './lib/use-dialog-focus'
import { Button, TempInput, fieldCls } from './ui'

export const blankObra = (): Obra => ({ id: `o${Date.now()}`, name: '', location: '', lat: '-9.5277', lng: '-77.5278', alt: '', element: 'Losa', mix: 20, notes: '' })

export default function Registro({ obra, isNew, canDelete, onSave, onDelete, onClose }: { obra: Obra; isNew?: boolean; canDelete?: boolean; onSave: (o: Obra) => void | Promise<void>; onDelete: () => void | Promise<void>; onClose: () => void }) {
  const { t } = useI18n()
  const dialogRef = useRef<HTMLFormElement>(null)
  const [f, setF] = useState(obra)
  const [msg, setMsg] = useState('')
  const [tried, setTried] = useState(false)
  const err = validateObra(f)
  useDialogFocus(dialogRef, onClose)
  const set = (k: keyof Obra, v: string | number) => setF((p) => ({ ...p, [k]: v }))
  const field = (id: keyof Obra, label: string, ph?: string) => (
    <div>
      <label htmlFor={id} className="mb-1.5 block text-xs font-medium">{t(label)}</label>
      <input id={id} className={`${fieldCls} ${tried && err[id] ? 'border-danger' : ''}`} placeholder={ph} value={String(f[id])} onChange={(e) => set(id, e.target.value)} aria-invalid={tried && !!err[id]} aria-describedby={err[id] ? `${id}-e` : undefined} />
      {tried && err[id] && <p id={`${id}-e`} className="mt-1 text-xs font-medium text-[#A12E22]">{t(err[id])}</p>}
    </div>
  )
  const lookupAlt = async (la = f.lat, lo = f.lng) => {
    setMsg(t('Consultando altitud del terreno…'))
    try {
      const r = await fetch(`https://api.open-meteo.com/v1/elevation?latitude=${la}&longitude=${lo}`)
      const j = await r.json()
      if (typeof j.elevation?.[0] !== 'number') throw new Error()
      setF((s) => ({ ...s, alt: String(Math.round(j.elevation[0])) }))
      setMsg(t('Altitud del terreno completada. Verifíquela con el plano de la obra.'))
    } catch { setMsg(t('No se pudo consultar la altitud. Ingrésela manualmente.')) }
  }
  const gps = () => {
    if (!navigator.geolocation) return setMsg(t('GPS no disponible en este dispositivo.'))
    setMsg(t('Buscando señal GPS…'))
    navigator.geolocation.getCurrentPosition(
      (p) => {
        const la = p.coords.latitude.toFixed(4), lo = p.coords.longitude.toFixed(4)
        setF((s) => ({ ...s, lat: la, lng: lo, alt: p.coords.altitude != null ? String(Math.round(p.coords.altitude)) : s.alt }))
        if (p.coords.altitude != null) setMsg(t('Coordenadas y altitud completadas por GPS.'))
        else lookupAlt(la, lo)
      },
      () => setMsg(t('No se pudo obtener la ubicación. Ingrese los datos manualmente.')),
    )
  }
  const la = num(f.lat), lo = num(f.lng)
  const mapOk = Number.isFinite(la) && Number.isFinite(lo)
  const bbox = mapOk ? `${lo - 0.012},${la - 0.008},${lo + 0.012},${la + 0.008}` : ''
  return (
    <div className="fixed inset-0 z-50 flex items-start justify-center overflow-y-auto bg-ink/50 p-4 md:p-10" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <form ref={dialogRef} tabIndex={-1} noValidate role="dialog" aria-modal="true" aria-labelledby="rt"
        onSubmit={async (e) => { e.preventDefault(); setTried(true); if (!Object.keys(err).length) await onSave({ ...f, name: f.name.trim() }) }}
        className="w-full max-w-[800px] rounded-[8px] border border-line bg-white">
        <div className="flex items-start justify-between border-b border-line p-6">
          <div>
            <h2 id="rt" className="text-xl font-bold">{t(isNew ? 'Registro de obra' : 'Editar obra')}</h2>
            <p className="mt-1 text-sm text-muted">{t('Los datos del sitio determinan el pronóstico localizado y el cálculo de riesgos.')}</p>
          </div>
          <Button type="button" variant="ghost" className="-mr-2 size-10 px-0" onClick={onClose} aria-label={t('Cerrar')}><X size={18} aria-hidden /></Button>
        </div>
        <div className="grid gap-5 p-6 md:grid-cols-2 md:gap-x-8">
          <div className="space-y-5">
            {field('name', 'Nombre de la obra', 'Ej. Edificio Los Pinos')}
            {field('location', 'Localidad', 'Distrito, provincia')}
            <div className="grid grid-cols-2 gap-3">{field('lat', 'Latitud')}{field('lng', 'Longitud')}</div>
            <div className="flex flex-wrap items-center gap-3">
              <Button type="button" variant="secondary" onClick={gps}><LocateFixed size={16} aria-hidden /> {t('Usar GPS')}</Button>
              <Button type="button" variant="ghost" onClick={() => lookupAlt()} disabled={!mapOk}><Mountain size={16} aria-hidden /> {t('Obtener altitud')}</Button>
            </div>
            <p className="min-h-4 text-xs text-muted" aria-live="polite">{msg}</p>
          </div>
          <div className="space-y-5">
            <div>
              <p className="mb-1.5 text-xs font-medium">{t('Ubicación en mapa')}</p>
              {mapOk ? (
                <iframe title="Mapa de la ubicación de la obra" loading="lazy" className="h-40 w-full rounded-[8px] border border-line"
                  src={`https://www.openstreetmap.org/export/embed.html?bbox=${bbox}&layer=mapnik&marker=${la},${lo}`} />
                ) : <div className="flex h-40 items-center justify-center rounded-[8px] border border-dashed border-[#8a8a82] text-xs text-muted">{t('Ingrese coordenadas válidas')}</div>}
            </div>
            <div className="grid grid-cols-2 gap-3">
              {field('alt', 'Altitud (m s.n.m.)')}
              <div>
                <label htmlFor="elm" className="mb-1.5 block text-xs font-medium">{t('Tipo de elemento')}</label>
                <select id="elm" className={fieldCls} value={f.element} onChange={(e) => set('element', e.target.value)}>{ELEMENTS.map((x) => <option key={x} value={x}>{t(x)}</option>)}</select>
              </div>
            </div>
            <div>
              <TempInput id="mixf" label="Temperatura estimada de mezcla" value={f.mix} onChange={(v) => set('mix', v)} />
              {tried && err.mix && <p className="mt-1 text-xs font-medium text-[#A12E22]">{err.mix}</p>}
            </div>
          </div>
          <div className="md:col-span-2">
            <label htmlFor="notes" className="mb-1.5 block text-xs font-medium">{t('Notas adicionales')}</label>
            <textarea id="notes" rows={3} className={`${fieldCls} h-auto py-2`} value={f.notes} onChange={(e) => set('notes', e.target.value)} />
          </div>
        </div>
        <div className="flex items-center justify-between gap-3 border-t border-line p-6">
          {canDelete && !isNew ? <Button type="button" variant="ghost" className="text-[#A12E22]" onClick={async () => { if (confirm(t('¿Eliminar esta obra?'))) await onDelete() }}><Trash2 size={16} aria-hidden /> {t('Eliminar')}</Button> : <span />}
          <div className="flex gap-3"><Button type="button" variant="ghost" onClick={onClose}>{t('Cancelar')}</Button><Button type="submit">{t('Guardar obra')}</Button></div>
        </div>
      </form>
    </div>
  )
}
