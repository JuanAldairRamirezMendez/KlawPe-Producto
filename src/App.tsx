import { useState } from 'react'
import { Activity, CalendarClock, ClipboardCheck, GitCompare, LayoutGrid, Plus } from 'lucide-react'
import Control from './Control'
import Planner from './Planner'
import Checklist from './Checklist'
import Compare from './Compare'
import Registro, { blankObra } from './Registro'
import Resumen from './Resumen'
import System from './System'
import { AppProvider, useApp } from './lib/store'
import { Loading } from './parts'
import { Button, StatusBadge } from './ui'

export type View = 'control' | 'planner' | 'checklist' | 'compare' | 'system'
const NAV = [
  { id: 'control', label: 'Centro de control', icon: LayoutGrid },
  { id: 'planner', label: 'Planificador', icon: CalendarClock },
  { id: 'checklist', label: 'Checklist', icon: ClipboardCheck },
  { id: 'compare', label: 'Comparar obras', icon: GitCompare },
] as const

function Shell() {
  const embed = new URLSearchParams(location.search).has('embed')
  const { obras, obra, setActive, saveObra, removeObra, obraSyncError, a, fc, loading } = useApp()
  const [view, setView] = useState<View>('control')
  const [modal, setModal] = useState<'edit' | 'new' | 'export' | null>(null)
  const date = new Date().toLocaleDateString('es-PE', { weekday: 'long', day: 'numeric', month: 'long', year: 'numeric', timeZone: 'America/Lima' })

  return (
    <div className="min-h-screen">
      <header className="border-b border-line bg-white">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-x-6 gap-y-2 px-4 py-3 md:px-8">
          <div className="flex items-center gap-2.5">
            <span className="flex size-8 items-center justify-center rounded-[8px] bg-forest text-white"><Activity size={18} aria-hidden /></span>
            <span className="text-sm font-bold tracking-[0.14em]">VACIADO ANDINO</span>
          </div>
          <div className="order-3 flex w-full flex-wrap items-center gap-x-3 gap-y-1 md:order-none md:w-auto">
            <label className="sr-only" htmlFor="obra-sel">Obra activa</label>
            <select id="obra-sel" value={obra.id} onChange={(e) => setActive(e.target.value)} className="h-9 max-w-[260px] cursor-pointer truncate rounded-[8px] border border-transparent bg-transparent px-2 text-sm font-medium hover:border-line">
              {obras.map((o) => <option key={o.id} value={o.id}>{o.name}</option>)}
            </select>
            {a && <StatusBadge state={a.state} />}
          </div>
          <time className="text-sm capitalize text-muted">{date}</time>
        </div>
        {!embed && (
          <nav className="mx-auto flex max-w-[1440px] items-center gap-1 overflow-x-auto px-4 md:px-8" aria-label="Pantallas">
            {NAV.map((n) => (
              <button key={n.id} onClick={() => setView(n.id)} aria-current={view === n.id ? 'page' : undefined}
                className={`-mb-px flex cursor-pointer items-center gap-2 whitespace-nowrap border-b-2 px-3 py-2.5 text-sm ${view === n.id ? 'border-forest font-bold text-forest' : 'border-transparent font-medium text-muted hover:text-ink'}`}>
                <n.icon size={15} aria-hidden /> {n.label}
              </button>
            ))}
            <Button variant="secondary" className="my-1.5 ml-auto h-8 shrink-0 px-3 text-xs" onClick={() => setModal('new')}><Plus size={14} aria-hidden /> Registrar obra</Button>
          </nav>
        )}
      </header>
      <main className="mx-auto max-w-[1440px] px-4 py-4 md:px-8 md:py-6">
        {obraSyncError && <p role="alert" className="mb-4 rounded-[8px] border border-[#E8A020] bg-[#FBEBC8] px-4 py-3 text-sm text-[#5C3B00]">{obraSyncError}</p>}
        {view === 'system' && !embed ? <System /> : view === 'compare' && !embed ? <Compare register={() => setModal('new')} /> : !fc || !a || (loading && !a) ? <Loading /> : (
          <>
            {(view === 'control' || embed) && <Control embed={embed} go={setView} onExport={() => setModal('export')} />}
            {view === 'planner' && !embed && <Planner edit={() => setModal('edit')} onExport={() => setModal('export')} />}
            {view === 'checklist' && !embed && <Checklist />}
          </>
        )}
      </main>
      {!embed && (
        <footer className="mx-auto max-w-[1440px] px-4 pb-8 text-xs text-muted md:px-8">
          <button onClick={() => setView('system')} className="cursor-pointer underline underline-offset-2">Sistema de diseño</button>
        </footer>
      )}
      {modal === 'edit' && <Registro obra={obra} canDelete={obras.length > 1} onSave={async (o) => { await saveObra(o); setModal(null) }} onDelete={async () => { await removeObra(obra.id); setModal(null) }} onClose={() => setModal(null)} />}
      {modal === 'new' && <Registro isNew obra={blankObra()} onSave={async (o) => { await saveObra(o); setModal(null) }} onDelete={() => {}} onClose={() => setModal(null)} />}
      {modal === 'export' && <Resumen onClose={() => setModal(null)} />}
    </div>
  )
}

export default function App() {
  return <AppProvider><Shell /></AppProvider>
}
