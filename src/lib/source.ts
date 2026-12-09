import type { ForecastStatus } from './api-client'

/** Etiquetas del semáforo de origen de datos (campo `status` del contrato). */
export const SOURCE_META: Record<ForecastStatus, { short: string; long: string; bars: number }> = {
  ml: { short: 'AIRE', long: 'Downscaling AIRE activo', bars: 5 },
  live: { short: 'EN VIVO', long: 'Servicio en vivo, sin downscaling ML', bars: 4 },
  cache: { short: 'CACHÉ', long: 'Respuesta en caché (menos de 30 min)', bars: 3 },
  fallback: { short: 'RESPALDO', long: 'Corrección por gradiente térmico, sin modelo ML', bars: 2 },
  demo: { short: 'DEMO', long: 'Datos de demostración, sin backend', bars: 1 },
}
