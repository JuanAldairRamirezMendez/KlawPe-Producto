import { useState } from 'react'
import { Activity, CalendarClock, ClipboardCheck, GitCompare, Languages, LayoutGrid, Moon, Plus, Sun, SunMoon } from 'lucide-react'
import Control from './Control'
import Planner from './Planner'
import Checklist from './Checklist'
import Compare from './Compare'
import Registro, { blankObra } from './Registro'
import Resumen from './Resumen'
import System from './System'
import { AppProvider, useApp } from './lib/store'
import { I18nProvider, useI18n, type Locale, type ThemePreference } from './lib/i18n'
import { Loading } from './parts'
import { Button, StatusBadge } from './ui'
import WelcomePanel from './WelcomePanel'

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
  const { locale, setLocale, theme, setTheme, t } = useI18n()
  const [view, setView] = useState<View>('control')
  const [modal, setModal] = useState<'edit' | 'new' | 'export' | null>(null)
  const dateLocale = locale === 'qu' ? 'qu-PE' : locale === 'ay' ? 'ay-PE' : 'es-PE'
  const date = new Date().toLocaleDateString(locale === 'es' ? dateLocale : 'es-PE', locale === 'es'
    ? { weekday: 'long', day: 'numeric', month: 'long', year: 'numeric', timeZone: 'America/Lima' }
    : { day: '2-digit', month: '2-digit', year: 'numeric', timeZone: 'America/Lima' })
  const navigate = (next: View) => {
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    const documentWithTransition = document as Document & { startViewTransition?: (callback: () => void) => unknown }
    if (!reducedMotion && documentWithTransition.startViewTransition) {
      documentWithTransition.startViewTransition(() => setView(next))
    } else {
      setView(next)
    }
  }

  return (
    <div className="min-h-screen">
      <a href="#main-content" className="skip-link">{t('Saltar al contenido')}</a>
      <header className="border-b border-line bg-white">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-x-6 gap-y-2 px-4 py-3 md:px-8">
          <div className="flex items-center gap-2.5">
            <span className="flex size-8 items-center justify-center rounded-[8px] bg-forest text-white"><Activity size={18} aria-hidden /></span>
            <span className="text-sm font-bold tracking-[0.14em]">VACIADO ANDINO</span>
          </div>
          <div className="order-3 flex w-full flex-wrap items-center gap-2 md:order-none md:w-auto">
            <label className="sr-only" htmlFor="obra-sel">{t('Obra activa')}</label>
            <select id="obra-sel" value={obra.id} onChange={(e) => setActive(e.target.value)} className="h-10 min-w-0 max-w-[260px] flex-1 cursor-pointer truncate rounded-[8px] border border-transparent bg-transparent px-2 text-sm font-medium hover:border-line md:flex-none">
              {obras.map((o) => <option key={o.id} value={o.id}>{o.name}</option>)}
            </select>
            {a && <StatusBadge state={a.state} />}
          </div>
          <div className="order-4 flex w-full items-center gap-2 md:order-none md:w-auto">
            <label className="sr-only" htmlFor="locale-select">{t('Cambiar idioma')}</label>
            <span className="flex size-10 items-center justify-center rounded-[8px] border border-line bg-white" aria-hidden="true"><Languages size={17} /></span>
            <select id="locale-select" value={locale} onChange={(e) => setLocale(e.target.value as Locale)} className="h-10 min-w-0 flex-1 rounded-[8px] border border-line bg-white px-2 text-sm md:w-[190px] md:flex-none">
              <option value="es">Español</option>
              <option value="qu">Runasimi</option>
              <option value="ay">Aymar aru</option>
            </select>
            <label className="sr-only" htmlFor="theme-select">{t('Apariencia')}</label>
            <span className="flex size-10 shrink-0 items-center justify-center rounded-[8px] border border-line bg-white" aria-hidden="true">{theme === 'system' ? <SunMoon size={17} /> : theme === 'dark' ? <Moon size={17} /> : <Sun size={17} />}</span>
            <select id="theme-select" value={theme} onChange={(e) => setTheme(e.target.value as ThemePreference)} className="h-10 min-w-0 flex-1 rounded-[8px] border border-line bg-white px-2 text-sm md:w-[135px] md:flex-none">
              <option value="system">{t('Automático')}</option>
              <option value="light">{t('Tema claro')}</option>
              <option value="dark">{t('Tema oscuro')}</option>
            </select>
          </div>
          <time className="order-2 ml-auto text-xs capitalize text-muted md:order-none md:text-sm">{date}</time>
        </div>
        {!embed && (
          <nav className="mx-auto hidden max-w-[1440px] items-center gap-1 overflow-x-auto px-4 md:flex md:px-8" aria-label={t('Pantallas')}>
            {NAV.map((n) => (
              <button key={n.id} onClick={() => navigate(n.id)} aria-current={view === n.id ? 'page' : undefined}
                className={`-mb-px flex cursor-pointer items-center gap-2 whitespace-nowrap border-b-2 px-3 py-2.5 text-sm ${view === n.id ? 'border-forest font-bold text-forest' : 'border-transparent font-medium text-muted hover:text-ink'}`}>
                <n.icon size={15} aria-hidden /> {t(n.label)}
              </button>
            ))}
            <Button variant="secondary" className="my-1.5 ml-auto h-10 shrink-0 px-3 text-xs md:h-8" onClick={() => setModal('new')}><Plus size={14} aria-hidden /> {t('Registrar obra')}</Button>
          </nav>
        )}
      </header>
      {!embed && <WelcomePanel />}
      <main id="main-content" className="mx-auto max-w-[1440px] px-4 pt-4 pb-28 md:px-8 md:py-6">
        {obraSyncError && <p role="alert" className="mb-4 rounded-[8px] border border-[#E8A020] bg-[#FBEBC8] px-4 py-3 text-sm text-[#5C3B00]">{t(obraSyncError)}</p>}
        {view === 'system' && !embed ? <System /> : view === 'compare' && !embed ? <Compare register={() => setModal('new')} /> : !fc || !a || (loading && !a) ? <Loading /> : (
          <>
            {(view === 'control' || embed) && <Control embed={embed} go={navigate} onExport={() => setModal('export')} />}
            {view === 'planner' && !embed && <Planner edit={() => setModal('edit')} onExport={() => setModal('export')} />}
            {view === 'checklist' && !embed && <Checklist />}
          </>
        )}
      </main>
      {!embed && (
        <nav className="mobile-nav fixed inset-x-0 bottom-0 z-40 grid grid-cols-5 border-t border-line bg-white px-1 pt-1 md:hidden" aria-label={t('Navegación principal')}>
          {NAV.map((item) => (
            <button key={item.id} type="button" onClick={() => navigate(item.id)} aria-label={t(item.label)} title={t(item.label)} aria-current={view === item.id ? 'page' : undefined}
              className={`flex min-h-14 flex-col items-center justify-center gap-0.5 rounded-[6px] px-1 text-[10px] font-medium ${view === item.id ? 'text-forest' : 'text-muted'}`}>
              <item.icon size={19} aria-hidden="true" />
              <span className="sr-only">{t(item.label)}</span>
            </button>
          ))}
          <button type="button" onClick={() => setModal('new')} aria-label={t('Registrar obra')} title={t('Registrar obra')} className="flex min-h-14 flex-col items-center justify-center gap-0.5 rounded-[6px] px-1 text-[10px] font-medium text-forest">
            <Plus size={19} aria-hidden="true" /><span className="sr-only">{t('Registrar obra')}</span>
          </button>
        </nav>
      )}
      {!embed && (
        <footer className="mx-auto max-w-[1440px] px-4 pb-8 text-xs text-muted md:px-8">
          <button onClick={() => navigate('system')} className="cursor-pointer underline underline-offset-2">{t('Sistema de diseño')}</button>
        </footer>
      )}
      {modal === 'edit' && <Registro obra={obra} canDelete={obras.length > 1} onSave={async (o) => { await saveObra(o); setModal(null) }} onDelete={async () => { await removeObra(obra.id); setModal(null) }} onClose={() => setModal(null)} />}
      {modal === 'new' && <Registro isNew obra={blankObra()} onSave={async (o) => { await saveObra(o); setModal(null) }} onDelete={() => {}} onClose={() => setModal(null)} />}
      {modal === 'export' && <Resumen onClose={() => setModal(null)} />}
    </div>
  )
}

export default function App() {
  return <I18nProvider><AppProvider><Shell /></AppProvider></I18nProvider>
}
