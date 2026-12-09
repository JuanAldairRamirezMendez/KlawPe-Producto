# Guía de integración ML para P2 (Backend FastAPI)

Documento de entrega **P3 → P2**. P3 es propietario de `backend/ml/`; P2 consume únicamente la fachada pública del servicio desde `backend/` sin modificar archivos internos de `backend/ml/`.

## 1. Ruta exacta de importación

Ejecutando desde `backend/` (o con `backend/` en `PYTHONPATH`):

```python
from ml.inference.service import ConvLSTMInferenceService
```

Instanciar **una sola vez por proceso** (p. ej. como singleton de módulo o en el `lifespan` de FastAPI) para reutilizar la carga del modelo y la caché regional multi-obra:

```python
ml_service = ConvLSTMInferenceService()  # lee ml/model/config.yaml y variables KLAWPE_*
```

## 2. Firma acordada (`PLAN.md` §5)

```python
hourly: list[dict] = ml_service.predict(
    gfs_grid: dict,
    terrain_patch: dict | None,
    obra_lat: float,
    obra_lng: float,
)
```

Helper extendido para obtener agrupación por días locales Lima, conteo de horas transcurridas vs futuras y huella del checkpoint:

```python
result: dict = ml_service.predict_days(
    gfs_grid,
    terrain_patch,
    obra_lat,
    obra_lng,
    expected_days=3,
)
```

## 3. Formato de entrada (`gfs_grid` y `terrain_patch`)

- `gfs_grid` (`dict`):
  - `"lat"`: lista 1D de latitudes de la grilla GFS (`17`, `-7.25 .. -11.25`).
  - `"lng"`: lista 1D de longitudes de la grilla GFS (`13`, `-79.0 .. -76.0`).
  - `"t"`: arreglo `(H, 17, 13)` temperatura del aire en **°C** (o **K** si `"t_unit": "K"`).
  - `"rh"`: arreglo `(H, 17, 13)` humedad relativa en **%**.
  - `"u"`: arreglo `(H, 17, 13)` viento zonal en **m/s**.
  - `"v"`: arreglo `(H, 17, 13)` viento meridional en **m/s**.
  - `"times"` *(requerido)*: `H` timestamps UTC estrictamente crecientes (`"YYYYMMDDHH"` o ISO-8601 con offset explícito, p. ej. `f"{ts}Z"` al recibir Open-Meteo `timezone=GMT`, o pasar `"timezone": "UTC"`).
  - `"forecast_start"` + `"forecast_hours"` *(recomendado)*: inicio objetivo `00:00` Lima (`05:00` UTC) de hoy y horizonte `72`. P2 debe pedir a Open-Meteo `models="gfs_global"`, `wind_speed_unit="ms"`, `timezone="GMT"`, `past_hours` suficiente para cubrir `(now_utc - today_lima_00_utc) + (ml_service.past_hours or 2)` y `forecast_hours` hasta cubrir las 72 h, **sin** `elevation="nan"`, **sin** `elevation={alt}` de una obra y **sin** `cell_selection="nearest"`.
  - `"bounds"` *(opcional)*: `{"lat_min", "lat_max", "lng_min", "lng_max"}`.
- `terrain_patch` (`dict | None`):
  - Puede ser `None` si `static.npz` está configurado en `backend/ml/model/config.yaml` o `KLAWPE_STATIC_PATH`.
  - Si se pasa explícitamente: `"dem"` `(70, 35)` y opcionalmente `"wrf_lats"`, `"wrf_lons"`, `"slope"`, `"aspect"`.
- `obra_lat`, `obra_lng`: coordenadas dentro de la cobertura WRF 3 km (`[-10.2642, -8.4031] × [-78.0330, -77.1036]`).

> **Nota de contrato vs `PLAN.md`:** `PLAN.md` §5 y §8 ejemplifican un parche `3×3 × 24 h`, mientras el dataset y modelos reales del proyecto operan sobre la grilla sinóptica completa **`(H, 17, 13)`** con contexto temporal `past_hours` y timestamps UTC. La interfaz pública `ConvLSTMInferenceService.predict(gfs_grid, terrain_patch, obra_lat, obra_lng)` se conserva exactamente igual.

## 4. Formato de salida

`predict()` devuelve `list[dict]` ordenada cronológicamente en hora local **Lima (`UTC-5`)** con las 4 claves esperadas por `HourPoint`:

```python
[{"h": 0, "t": 11.2, "rh": 65.0, "w": 6.1}, ...]
```

- `h`: `int` (`0..23`)
- `t`: `float` (**°C**)
- `rh`: `float` (**%**, acotada a `[0, 100]`)
- `w`: `float` (**km/h**, `>= 0`)

## 5. Estado `available` y semántica de `status`

| `status` en `ForecastResponse` | Condición |
|---|---|
| `'ml'` | **Únicamente** cuando `ml_service.available is True` y `ml_service.predict(...)` responde con 72 h válidas dentro de Cordillera Blanca. |
| `'fallback'` | Cuando `ml_service.available is False`, el punto está fuera de Cordillera Blanca, o `predict()` falla: usar Open-Meteo puntual con `elevation={alt}`. |
| `'cache'` | Respuesta servida desde Redis / `InMemoryCache` sin recomputar (conservando `source_local` / `source_gfs` de origen). |
| `'live'` | Open-Meteo directo sin modelo ML ni etiqueta explícita de fallback. |
| `'demo'` | Contingencia offline cuando Open-Meteo falla y no hay caché completa. |

## 6. Auditoría contra `origin/feature/contract-schemas` (`45ca324`) y guía de cambios para P2

Durante la verificación en `worktree` temporal contra `backend/` (`45ca324`), se ejecutaron los **14 tests de P2 + 26 tests de ML (`40 passed`)** y se validó el flujo completo `POST /api/forecast` + `analyze_day` + `GET /api/forecast/export` (PDF) bajo `status` `'ml'`, `'fallback'`, `'cache'` y `'demo'`. Para completar la conexión en la rama de P2 quedan estos ajustes puntuales en archivos propiedad de P2:

1. **Grilla Open-Meteo (`backend/domain/forecast_service.py`):** reemplazar el grid `_fetch_grid` `3×3` con `&elevation={alt}` por consulta en chunks (`<=50` pts) de la grilla `17×13` (`ml_service.static["gfs_lats"]`, `gfs_lons`) con `models=gfs_global&wind_speed_unit=ms&timezone=GMT`, calculando `u = -ws*sin(rad(wd))`, `v = -ws*cos(rad(wd))`, añadiendo `"Z"` a `"times"` y omitiendo `elevation` y `cell_selection`.
2. **Prechequeo de dominio antes de descargar la grilla:** si `(req.lat, req.lng)` está fuera de `[wrf_lats.min(), wrf_lats.max()] × [wrf_lons.min(), wrf_lons.max()]` (ej. obras de prueba en Lima), ir directo a fallback barométrico (`status="fallback"`) sin descargar los 221 puntos de la grilla.
3. **Diferenciación `local` vs `gfs` y `status`:** mantener `gfs` desde Open-Meteo base (sin `elevation={alt}` del sitio o desde celda GFS sin downscaling) y asignar `local` desde `ml_service.predict(...)` con `status="ml"`; cuando `ml_service.available is False`, emitir `status="fallback"`.
4. **Resolución de importación desde raíz vs `backend/`:** en `backend/Dockerfile` y `backend/docker-compose.yml`:
   - `backend/Dockerfile` (`context: ..`, `WORKDIR /app`): usar `python:3.11-slim` (o compatible con wheels CPU de PyTorch), copiar e instalar `backend/ml/requirements-cpu.txt` antes de `COPY backend/ ./backend/`, y definir `ENV PYTHONPATH=/app:/app/backend` + `KLAWPE_ML_DEVICE=cpu` para que `from backend.api...` y `from ml.inference.service import ConvLSTMInferenceService` funcionen juntos al lanzar `uvicorn backend.api.main:app`.
   - `backend/docker-compose.yml`: `./:/app/backend` ya monta `backend/ml/` en `/app/backend/ml/`; actualizar el montaje de artefactos de `./ml/model:/app/ml/model` a `./ml/model:/app/backend/ml/model:ro` y montar `static.npz` con `KLAWPE_STATIC_PATH=/app/data/static.npz`.
5. **`backend/pytest.ini`:** actualmente tiene `testpaths = tests`. Añadir `testpaths = tests ml/tests` y `pythonpath = . ..` (o ejecutar `pytest tests ml/tests` con `PYTHONPATH=.:..` desde `backend/`) para correr ambos módulos en un solo comando.
6. **Dependencias P3:** PyTorch CPU (`backend/ml/requirements-cpu.txt`) es el runtime soportado por defecto (`runtime="pytorch"`). `onnxruntime` queda opcional tras validación con el checkpoint final de Christian.
