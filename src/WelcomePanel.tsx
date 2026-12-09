import { Compass, Languages } from 'lucide-react'
import { useI18n, type Locale } from './lib/i18n'

const localeNames: Record<Locale, string> = {
  es: 'Español',
  qu: 'Quechua sureño · Runasimi',
  ay: 'Aymara · Aymar aru',
}

export default function WelcomePanel() {
  const { locale, setLocale, t } = useI18n()

  return (
    <section aria-labelledby="welcome-title" className="welcome-panel mx-auto mt-4 grid max-w-[1440px] gap-5 px-4 md:mt-6 md:grid-cols-[minmax(0,1fr)_auto] md:items-center md:px-8">
      <div className="welcome-copy flex items-start gap-3 md:gap-4">
        <span className="welcome-mark mt-1 flex size-10 shrink-0 items-center justify-center rounded-full" aria-hidden="true">
          <Compass size={20} strokeWidth={1.8} />
        </span>
        <div>
          <p id="welcome-title" className="text-xl font-semibold leading-tight md:text-2xl">{t('Bienvenido a Vaciado Andino')}</p>
          <p className="mt-1 max-w-2xl text-sm leading-relaxed text-muted md:text-base">{t('Pronóstico local para planificar el vaciado con información de tu zona.')}</p>
          <p className="mt-2 text-xs font-medium text-forest">{t('Desde la costa hasta los Andes y la Amazonía')}</p>
        </div>
      </div>
      <div className="welcome-language min-w-0 md:w-[320px]">
        <label htmlFor="welcome-locale" className="mb-1.5 flex items-center gap-2 text-xs font-semibold">
          <Languages size={15} aria-hidden="true" />
          {t('Idioma de lectura')}
        </label>
        <select
          id="welcome-locale"
          value={locale}
          onChange={(event) => setLocale(event.target.value as Locale)}
          className="h-11 w-full rounded-[8px] border border-line bg-white px-3 text-sm font-medium text-ink shadow-none focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-forest"
        >
          {(Object.keys(localeNames) as Locale[]).map((code) => (
            <option key={code} value={code}>{localeNames[code]}</option>
          ))}
        </select>
        <p className="mt-1.5 text-xs text-muted" aria-live="polite">{t('Puedes cambiarlo cuando quieras.')}</p>
      </div>
    </section>
  )
}
