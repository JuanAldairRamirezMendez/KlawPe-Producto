# PLAN.md — Vaciado Andino
> Hackathon IA PUCP 2026 · Planificador meteorológico para vaciados de concreto en altura

> **Estado de implementación (2026-12-09):** el flujo local Frontend → API → AIRE funciona con PyTorch CPU. ONNX, lectura operativa de tiles SRTM y validación del pronóstico contra estaciones/observaciones independientes siguen pendientes; no se debe presentar la precisión del modelo como validada para decisiones de obra.

---

## 1. Visión del producto

**Vaciado Andino** ayuda a ingenieros residentes de obras en el Callejón de Huaylas a elegir el mejor horario para vaciar concreto según condiciones meteorológicas locales.

**Job To Be Done:** "¿Vacío esta losa mañana a las 7 a.m. o la muevo a otra franja?"

**Decisión que facilita:** elegir día y hora de vaciado, y decidir si activar medidas de protección. La herramienta informa condiciones — no reemplaza la responsabilidad del ingeniero.

---

## 2. Stack tecnológico

### Frontend
| Tecnología | Versión | Rol |
|---|---|---|
| React | 19 | UI |
| TypeScript | 5.7 | Tipado |
| Vite | 8 | Build + dev server |
| Tailwind CSS | v4 | Estilos |
| lucide-react | — | Iconografía |

### Backend
| Tecnología | Versión | Rol |
|---|---|---|
| Python | 3.11+ | Runtime |
| FastAPI | — | API REST |
| Uvicorn | — | Servidor ASGI |
| Pydantic | v2 | Validación y schemas |
| Redis | 7 | Caché TTL 30 min |
| SQLite / PG | — | Persistencia de obras |

### ML
| Tecnología | Rol |
|---|---|
| PyTorch CPU | Runtime actual del ensamble AIRE; entrenamiento offline |
| ONNX Runtime | Objetivo de producción, pendiente de paridad numérica integral del ensamble |
| NumPy / h5py | Procesamiento de grids y DEM |
| rasterio | Lectura de tiles SRTM |

### Infraestructura
| Componente | Rol |
|---|---|
| Docker + docker-compose | Backend + Redis en un comando |
| Open-Meteo API | Fuente GFS y ERA5 (gratis, sin API key) |
| SRTM 30m (NASA EarthData) | Objetivo de terreno; no conectado al camino activo AIRE |
| AIRE ensemble | Downscaling activo con checkpoint y estáticos embebidos |

---

## 3. Arquitectura

```
┌─────────────────────────────────────────────────────────┐
│  FRONTEND  React 19 + TypeScript + Tailwind             │
│                                                         │
│  Control  Planner  Checklist  Compare  Registro         │
│      └──────────────┬──────────────────────┘            │
│               lib/api-client.ts                         │
│               POST /api/forecast                        │
└─────────────────────┬───────────────────────────────────┘
                      │ HTTP (Vite proxy en dev)
┌─────────────────────▼───────────────────────────────────┐
│  API GATEWAY  FastAPI + Pydantic v2                     │
│                                                         │
│  POST /api/forecast                                     │
│  GET  /api/obras · POST /api/obras                      │
│  GET  /api/forecast/export  (PDF)                       │
└──────┬──────────────┬────────────────────────┬──────────┘
       │              │                        │
┌──────▼──────┐ ┌─────▼──────────┐  ┌─────────▼─────────┐
│ Forecast    │ │ Analysis       │  │ ObraRepository    │
│ Service     │ │ Service        │  │                   │
│             │ │ port de        │  │ SQLite/PG         │
│ Open-Meteo  │ │ lib/model.ts   │  │ CRUD obras        │
│ GFS 17×13   │ │ evap_rate()    │  │                   │
│ Redis cache │ │ rank_windows() │  └───────────────────┘
└──────┬──────┘ └────────────────┘
       │
┌──────▼────────────────────────────────────────────────┐
│  ML · ConvLSTMInferenceService (fachada)               │
│                                                       │
│  model.predict(gfs_grid, terrain_patch, lat, lng)     │
│  → [{h, t, rh, w}] × 24 horas                        │
│                                                       │
│  AIRE ensemble · PyTorch CPU activo                    │
│  ONNX pendiente · Open-Meteo fuera de cobertura         │
└──────┬────────────────────────────────────────────────┘
       │
┌──────▼─────────────────────────────────────────────────┐
│  DATOS                                                  │
│  Open-Meteo API · Redis TTL 30min · SRTM 30m HDF5      │
└─────────────────────────────────────────────────────────┘
```

---

## 4. Contrato de API (inmutable desde el Día 0)

```python
# api/schemas.py — Pydantic

class ForecastRequest(BaseModel):
    lat: float = Field(..., ge=-90, le=90)
    lng: float = Field(..., ge=-180, le=180)
    alt: float = Field(..., ge=0, le=6800)
    mix: float = Field(20.0, ge=-5, le=45)  # temp mezcla °C

class HourPoint(BaseModel):
    h:  int    # 0–23 hora local Lima
    t:  float  # temperatura °C
    rh: float  # humedad relativa %
    w:  float  # viento km/h

class ForecastDay(BaseModel):
    date:  str
    local: list[HourPoint]  # 24 h — ConvLSTM o fallback
    gfs:   list[HourPoint]  # 24 h — GFS crudo

class ForecastResponse(BaseModel):
    days:         list[ForecastDay]  # siempre 3 días
    issued_at:    str
    status:       str  # 'live'|'cache'|'ml'|'fallback'|'demo'
    source_local: str
    source_gfs:   str
```

```typescript
// lib/api-client.ts — TypeScript mirror

export interface ForecastRequest {
  lat: number; lng: number; alt: number; mix: number
}
export interface HourPoint { h: number; t: number; rh: number; w: number }
export interface ForecastDay {
  date: string; local: HourPoint[]; gfs: HourPoint[]
}
export interface ForecastResponse {
  days: ForecastDay[]; issued_at: string
  status: 'live' | 'cache' | 'ml' | 'fallback' | 'demo'
  source_local: string; source_gfs: string
}
```

**Regla:** este schema no cambia sin acuerdo de P1 y P2 simultáneamente.

---

## 5. Contrato ML (P3 → P2)

```python
# ml/inference/service.py

class ConvLSTMInferenceService:
    available: bool  # False si no hay pesos → P2 usa fallback

    def predict(
        self,
        gfs_grid: dict,       # output de OpenMeteoClient.get_grid()
        terrain_patch: dict,  # output de SRTMReader — puede ser None
        obra_lat: float,
        obra_lng: float,
    ) -> list[dict]:           # [{h, t, rh, w}] × 24 horas
        ...
```

**Shape de `gfs_grid`:**
```python
{
    "lat": [...],   "lng": [...],
    "t":   [...],   # (24, H, W) temperatura °C
    "rh":  [...],   # (24, H, W) humedad relativa %
    "u":   [...],   # (24, H, W) viento zonal m/s
    "v":   [...],   # (24, H, W) viento meridional m/s
    "bounds": {"lat_min": ..., "lat_max": ..., "lng_min": ..., "lng_max": ...}
}
```

---

## 6. Estructura de archivos completa

```
vaciado-andino/
│
├── frontend/                        # Proyecto Figma Make existente
│   ├── src/
│   │   ├── App.tsx                  # Routing principal — NO tocar estructura
│   │   ├── Control.tsx              # Centro de control
│   │   ├── Planner.tsx              # Planificador horario
│   │   ├── Checklist.tsx            # Checklist pre-vaciado
│   │   ├── Compare.tsx              # Comparador GFS vs Downscaled
│   │   ├── Registro.tsx             # Formulario de obra
│   │   ├── Resumen.tsx              # Export PDF modal
│   │   ├── System.tsx               # Design system
│   │   ├── parts.tsx                # Componentes auxiliares
│   │   ├── ui.tsx                   # StatusBadge, Button, etc.
│   │   ├── index.css                # Tokens de diseño Tailwind v4
│   │   └── lib/
│   │       ├── model.ts             # Lógica de análisis (NO TOCAR)
│   │       ├── store.tsx            # Estado global AppProvider
│   │       ├── forecast.ts          # Refactorizar: delegar a api-client
│   │       └── api-client.ts        # NUEVO — contrato con el backend
│   ├── vite.config.ts               # Agregar proxy /api → :8000
│   └── package.json
│
├── backend/
│   ├── api/
│   │   ├── main.py                  # FastAPI app, CORS, lifespan
│   │   ├── schemas.py               # Pydantic models — el contrato
│   │   └── routers/
│   │       ├── forecast.py          # POST /api/forecast
│   │       ├── obras.py             # GET/POST/DELETE /api/obras
│   │       └── export.py            # GET /api/forecast/export (PDF)
│   ├── domain/
│   │   ├── forecast_service.py      # Orquesta Open-Meteo + ML + caché
│   │   ├── analysis_service.py      # Port de lib/model.ts a Python
│   │   └── obra_repository.py       # CRUD obras SQLite
│   ├── infrastructure/
│   │   ├── open_meteo.py            # Cliente HTTP aislado
│   │   ├── redis_cache.py           # TTL 30 min, key lat·lng·alt·día
│   │   └── srtm_reader.py           # Tiles SRTM HDF5 Áncash
│   ├── ml/
│   │   ├── architecture/
│   │   │   ├── convlstm_cell.py     # ConvLSTMCell — paper PUCP
│   │   │   ├── convlstm_model.py    # Encoder-Decoder
│   │   │   └── terrain_encoder.py   # Rama DEM + slope + aspect
│   │   ├── inference/
│   │   │   ├── service.py           # ConvLSTMInferenceService
│   │   │   ├── grid_builder.py      # dict → tensor (B,T,C,H,W)
│   │   │   └── point_extractor.py   # bilinear interp grid → punto
│   │   ├── model/
│   │   │   ├── convlstm_andes_v1.pt    # Pesos Kaggle
│   │   │   ├── convlstm_andes_v1.onnx  # Export para prod
│   │   │   └── config.yaml
│   │   ├── training/
│   │   │   ├── train.py
│   │   │   ├── dataset.py
│   │   │   └── evaluate.py
│   │   └── data/
│   │       └── srtm_ancash.h5       # DEM 30m Callejón de Huaylas
│   ├── docker-compose.yml
│   └── requirements.txt
│
└── PLAN.md                          # Este archivo
```

---

## 7. Lógica de análisis (compartida frontend/backend)

La misma lógica corre en TypeScript (frontend, para interactividad inmediata) y en Python (backend, para análisis autoritativo).

### Ecuación de evaporación (Uno / ACI 305)
```
E = 5 × (Tmezcla + 18)^2.5 − (RH/100) × (Taire + 18)^2.5) × (Viento + 4) × 10⁻⁶
```
- **E:** kg/m²/h
- **Tmezcla:** temperatura de mezcla ingresada por el usuario (°C)
- **RH:** humedad relativa (%)
- **Viento:** velocidad a 10 m (km/h)
- **[VERIFICAR contra fuente técnica ACI 305 antes de producción]**

### Umbrales por defecto
| Variable | FAVORABLE | INTERMEDIO | REVISAR |
|---|---|---|---|
| Temperatura aire | ≥ 8°C | 5–8°C | < 5°C |
| Evaporación | < 0.5 kg/m²/h | 0.5–1.0 | > 1.0 |
| Viento referencial | — | — | — |

### Lógica de ranking de franjas
1. Para cada hora `h` entre `workStart` (default 06:00) y `workEnd` (18:00), calcular ventana de 3 horas (inicio y dos horas siguientes).
2. `score = sum(level) × 100 + sum(evap)` — menor es mejor.
3. Ordenar ventanas por score, retener las 5 mejores con separación mínima de 3 horas.
4. La primera es la `bestWindow`.

---

## 8. Modelo ML — AIRE activo y ConvLSTM objetivo

### Referencia
Carhuancho, C., Villanueva, E., et al. (2026). *Generating high-resolution climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model.* PUCP.

### Implementación activa
- Arquitectura: ensamble AIRE de 12 redes U-Net (`UNetDS`), cargado desde `backend/ml/model/modelo_aire.pt`.
- Runtime: PyTorch CPU; ONNX sigue pendiente de equivalencia numérica para todo el ensamble y su preprocesamiento.
- Entrada: grilla GFS de Open-Meteo de 17×13, con cinco horas de contexto y canales RH, T, U y V.
- Salida: grilla de 70×35, interpolada al punto de obra; los estáticos del modelo están embebidos en el checkpoint.
- El camino activo no lee tiles SRTM externos. `terrain_patch=None` es válido para el adaptador AIRE.

### Objetivo original
La arquitectura ConvLSTM PUCP y la rama topográfica SRTM de este plan son objetivos distintos del modelo AIRE que hoy está conectado. No atribuir al AIRE los resultados o la arquitectura del paper ConvLSTM.

### Pipeline de inferencia activo
```
GFS grid (17×13)       Estáticos AIRE embebidos
     │                      │
     ▼                      ▼
grid_builder.py      checkpoint AIRE
     │                      │
     └──────────┬───────────┘
                ▼
         tensor (1, 5, 4, 17, 13)
                ▼
    AIRE ensemble (PyTorch CPU)
                ▼
         output (72, 4, 70, 35)
                ▼
      point_extractor.py
      bilinear_interpolate(obra.lat, obra.lng)
                ▼
         [{h, t, rh, w}] × 24
```

### Degradación actual
Fuera de cobertura o si falla la inferencia AIRE, el servicio usa el pronóstico puntual de Open-Meteo y devuelve `status='live'`. Si Open-Meteo falla sin caché completa, devuelve datos de demostración con `status='demo'`. El estado `fallback` está reservado en el contrato, pero no se emite actualmente.

---

## 9. Semáforo de estados

El campo `status` en `ForecastResponse` es el canal de comunicación entre las tres capas:

| status | Significado | Quién lo produce |
|---|---|---|
| `'ml'` | AIRE produjo las 72 horas con el checkpoint configurado | P3 → P2 |
| `'live'` | Open-Meteo directo, sin downscaling ML | P2 |
| `'cache'` | Respuesta desde Redis (< 30 min) | P2 |
| `'fallback'` | Reservado; no lo emite el servicio actual | P2 |
| `'demo'` | Datos hardcodeados (sin backend) | P1 |

---

## 10. Roles y distribución de trabajo

### Persona 1 — Frontend + Integración
**Stack:** TypeScript · React · Vite

**Posee:** `src/lib/api-client.ts`, `src/lib/forecast.ts`, `vite.config.ts`, `src/ui.tsx`
**Entrega crítica Día 1:** `api-client.ts` con mock que retorna el contrato acordado

### Persona 2 — Backend + API + Infra
**Stack:** Python · FastAPI · Redis · Docker

**Posee:** `backend/api/`, `backend/domain/`, `backend/infrastructure/`, `docker-compose.yml`
**Entrega crítica Día 1:** `POST /api/forecast` retornando datos de Open-Meteo

### Persona 3 — ML + PyTorch + Datos
**Stack:** PyTorch · ONNX · NumPy · rasterio

**Posee:** `backend/ml/`
**Entrega crítica Día 1:** `ConvLSTMInferenceService` con `available = False` (desbloquea P2)

---

## 11. Línea de tiempo — 6 días

```
         DÍA 0      DÍA 1       DÍA 2       DÍA 3       DÍA 4       DÍA 5-6
         ──────────────────────────────────────────────────────────────────────
TODOS    Contrato                                                    Demo integrada
         API (30m)

P1       Mock        Vite proxy   Badge       Swap mock   Export     QA + fix UI
         api-client  + badge      status      → real      PDF
                                              (cuando P2
                                              avise)

P2       FastAPI     /api/        Port        Integrar    CRUD       QA endpoints
         skeleton    forecast     model.ts    P3 service  obras
                     + Redis      → Python    + Docker

P3       ConvLSTM    Service      grid_       Cargar      ONNX       Validar vs
         arch        available    builder     pesos .pt   export     datos reales
                     = False      .py         Kaggle      + SRTM
```

**Señales de desbloqueo entre personas:**
- **P3 → P2 (Día 1):** `ConvLSTMInferenceService().available == False` disponible para importar
- **P2 → P1 (Día 2–3):** `POST /api/forecast` retorna 200 con shape correcto
- **P3 → P2 (Día 3–4):** `available == True`, pesos cargados, ONNX validado

---

## 12. Configuración de desarrollo

### Frontend (desde la raíz del repo)
```bash
pnpm install
pnpm dev -- --host 0.0.0.0 --port 8443  # proxy /api → :8000
```

### Backend
```bash
docker-compose up           # FastAPI en :8000 + Redis en :6379
# o sin Docker:
pip install -r requirements.txt
uvicorn api.main:app --reload --port 8000
```

### Verificar integración P2 → P1
```bash
curl -X POST http://localhost:8000/api/forecast \
  -H 'Content-Type: application/json' \
  -d '{"lat":-9.5338,"lng":-77.5231,"alt":3120,"mix":20}'
# Esperar: status "ml" en cobertura AIRE; "live" fuera de cobertura.
```

### Verificar integración P3 → P2
```python
from ml.inference.service import ConvLSTMInferenceService
s = ConvLSTMInferenceService()
print(s.available)  # True cuando los pesos están cargados
```

### Validar ONNX == PyTorch
```python
import numpy as np, onnxruntime as ort, torch
dummy = torch.randn(1, 24, 4, 3, 3)
session = ort.InferenceSession("ml/model/convlstm_andes_v1.onnx")
onnx_out  = session.run(None, {"input": dummy.numpy()})[0]
torch_out = model(dummy).detach().numpy()
np.testing.assert_allclose(onnx_out, torch_out, atol=0.01)
print("ONNX validado")
```

---

## 13. Riesgos y mitigaciones

| Riesgo | Probabilidad | Mitigación |
|---|---|---|
| Checkpoint Kaggle incompatible con arquitectura local | Alta | Cargar con `strict=False`, verificar keys, ajustar nombres en el código (nunca en el checkpoint) |
| Open-Meteo con rate limiting en demo | Media | Redis cache TTL 30 min reduce llamadas; datos demo hardcodeados como último fallback |
| `gfs_grid` shape cambia entre P2 y P3 | Baja | Acordado el Día 0, documentado aquí; cualquier cambio requiere actualizar ambos lados |
| Backend no listo para el swap del frontend | Media | Mock en `api-client.ts` permite a P1 avanzar sin bloqueo durante 2–3 días |
| SRTM no disponible a tiempo | Media | `terrain_patch = None` es válido; el modelo corre sin rama de terreno con degradación conocida |

---

## 14. Nota de responsabilidad

> Los valores meteorológicos son referenciales para apoyo a la planificación. La decisión final requiere pronóstico local actualizado, ficha técnica del concreto y supervisión del profesional responsable. La herramienta informa condiciones — no las ordena.

Esta nota aparece en todas las pantallas de la app y en el PDF exportado.

---

## 15. Reglas del equipo

1. **El contrato de Día 0 es inmutable.** `ForecastRequest` / `ForecastResponse` no cambia sin acuerdo simultáneo de P1 y P2.
2. **`lib/model.ts` no se toca.** Es la fuente de verdad de la lógica de análisis. P2 la porta a Python fielmente.
3. **`status` es el semáforo compartido.** `'ml'` solo si AIRE produjo las 72 horas, `'live'` para Open-Meteo directo, `'cache'` para caché y `'demo'` para datos sintéticos sin servicio.
4. **Mock primero, real después.** El mock de P1 y el `available=False` de P3 permiten avanzar sin bloqueos desde el Día 1.
5. **El checkpoint Kaggle no se modifica.** Si la arquitectura no coincide, ajusta el código.
6. **`terrain_patch = None` es producción válida.** Degradación conocida, no un error.
7. **Cada persona avisa cuando su entregable crítico está listo** (ver señales de desbloqueo arriba).
