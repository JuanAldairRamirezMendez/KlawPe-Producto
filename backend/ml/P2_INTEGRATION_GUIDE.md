# Guía de integración ML para P2 (Backend FastAPI — Modelo AIRE activo)

Documento de entrega **P3 → P2** actualizado para el modelo definitivo **AIRE (`modelo_aire.pt`)**. P3 es propietario de `backend/ml/`; P2 consume la fachada pública sin alterar la lógica interna de `backend/ml/`.

## 1. Ruta de importación e instancia única

Ejecutando desde `backend/` (o con `PYTHONPATH=/app:/app/backend` en Docker):

```python
from ml.inference.service import ConvLSTMInferenceService

ml_service = ConvLSTMInferenceService()  # Singleton por proceso: carga modelo_aire.pt y caché regional
```

Cuando `backend/ml/model/modelo_aire.pt` está presente, **`ml_service.available` es `True`** (`model_version="aire-ensemble-v1"`, `adapter="aire"`, `past_hours=5`, `leaderboard_referencia=0.4967`, `n_modelos=12`, estáticos y normalización embebidos). Si falta el checkpoint, queda con `available=False`.

## 2. Firma acordada (`PLAN.md` §5 — sin cambios)

```python
hourly: list[dict] = ml_service.predict(
    gfs_grid: dict,
    terrain_patch: dict | None,
    obra_lat: float,
    obra_lng: float,
)
```

- `terrain_patch` puede enviarse siempre como `None`: `modelo_aire.pt` ya embebe `W`, `terr`, `grid`, `zona`, `dzdx_s8`, `dzdy_s8`, `gfs_lats`, `gfs_lons`, `wrf_lats`, `wrf_lons` y `dem` (disponibles vía `ml_service.static`).
- Devuelve `72` diccionarios ordenados en hora local **Lima (`UTC-5`)**: `{"h": int, "t": float, "rh": float, "w": float}` (°C, %, km/h).

## 3. Requisitos estrictos de `gfs_grid` y contexto temporal para AIRE

AIRE calcula diferencias desde las **00:00 UTC del día (`idx_00`)**, **media acumulada diaria UTC (`cummean_dia`)** y rezagos horarios (`t-1`, `t-2` y hasta **`t-5` si `need_seq=True`**). Por contrato estricto **no se inventa ni recorta contexto**:

- **Grilla espacial:** `lat` (17 puntos, `-7.25 .. -11.25`), `lng` (13 puntos, `-79.0 .. -76.0`).
- **Variables:** `"t"` `(H, 17, 13)` en **°C** (o **K** con `"t_unit": "K"`), `"rh"` en **%**, `"u"` y `"v"` en **m/s** (`-ws*sin(wd)`, `-ws*cos(wd)`).
- **Fuente Open-Meteo:** consultar los 221 puntos en chunks (`<=50` pts) con:
  - `models=gfs_global`
  - `wind_speed_unit=ms`
  - `timezone=GMT` (añadir `"Z"` a `"times"` o convertir a `"YYYYMMDDHH"` UTC, porque Open-Meteo `timezone=GMT` omite `"Z"`)
  - **Sin** `elevation={alt}` de la obra y **sin** `cell_selection=nearest`.
- **Ventana temporal obligatoria para cubrir los 3 días Lima (`72 h`):**
  - El inicio objetivo del Día 0 en Lima (`00:00 UTC-5`) corresponde a las **`05:00 UTC`**.
  - La historia continua solicitada a Open-Meteo debe comenzar **como mínimo a las `00:00 UTC` del día UTC al que pertenece `today_lima_00_utc`** (es decir `00:00 UTC`, equivalente a las `19:00` Lima del día anterior, **`5 h` antes de `00:00 Lima`**).
  - Así quedan cubiertas simultáneamente: (1) la historia diaria completa desde las **00:00 UTC** para `idx_00` y `cummean_dia`, (2) al menos `ml_service.past_hours` (`5 h`, cubriendo incluso futuros checkpoints con `need_seq=True`), y (3) todas las horas continuas sin huecos hasta completar las `72 h` (`today+2 23:00 Lima` = `today+3 04:00 UTC`).
  - Fórmula recomendada desde `now_utc` redondeado a hora cerrada:
    ```python
    today_lima_00_utc = datetime.now(LIMA_TZ).replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc)
    first_utc_day_00 = today_lima_00_utc.replace(hour=0, minute=0, second=0, microsecond=0)
    past_needed = max(int(ml_service.past_hours or 5), int((now_utc - first_utc_day_00).total_seconds() // 3600))
    target_end_utc = today_lima_00_utc + timedelta(hours=71)
    forecast_needed = max(1, int((target_end_utc - now_utc).total_seconds() // 3600) + 1)
    ```
  - Enviar `"forecast_start": today_lima_00_utc.isoformat()` y `"forecast_hours": 72`. Si falta algún paso horario o las `00:00 UTC` iniciales, `predict()` lanzará `ValueError` para que P2 active el fallback controlado.

## 4. Cambios pendientes del lado de P2 (`backend/`)

1. **`backend/domain/forecast_service.py`:**
   - Preverificar si `(req.lat, req.lng)` está dentro de `[wrf_lats.min(), wrf_lats.max()] × [wrf_lons.min(), wrf_lons.max()]` usando `ml_service.static`; si está fuera (p. ej. Lima), saltar el fetch `17×13` e ir directo al fallback barométrico (`status="fallback"`).
   - Descargar los 221 puntos en chunks (`50` pts/request) con `past_needed`/`forecast_needed` desde las `00:00 UTC`, convertir a `(H, 17, 13)`, llamar a `ml_service.predict(gfs_grid, None, req.lat, req.lng)` y agrupar en 3 `ForecastDay` con `status="ml"`.
   - Mantener `gfs` independiente de `local` (Open-Meteo sin `elevation={alt}` de obra).
2. **`backend/Dockerfile` (`context: ..`, `WORKDIR /app`):**
   - Instalar `pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r backend/ml/requirements-cpu.txt` (incluye `torch`, `numpy`, `pandas>=2.0`, `PyYAML`).
   - Configurar `ENV PYTHONPATH=/app:/app/backend KLAWPE_ML_DEVICE=cpu`.
   - Utilizar `python:3.11-slim` (o imagen compatible con los wheels CPU).
3. **`backend/docker-compose.yml`:**
   - Ajustar el montaje del modelo a `./ml/model:/app/backend/ml/model:ro` (o confiar en el `COPY` si `modelo_aire.pt` está en el repo) sin sobrescribir la ruta con `/app/ml/model`.
4. **`backend/pytest.ini`:**
   - Ampliar `testpaths = tests ml/tests` para ejecutar ambas suites juntas.

## 5. Desviación documentada respecto a `PLAN.md`: PyTorch CPU vs ONNX

- `PLAN.md` (§2, §12) contemplaba `onnxruntime` (sin `torch`) en producción. Para la entrega actual se mantiene **PyTorch CPU operativo (`runtime="pytorch"`, `backend/ml/requirements-cpu.txt` incluyendo `pandas>=2.0`)**, porque el modelo definitivo **AIRE** es un ensamble de **12 redes `UNetDS`** con lógica diaria UTC (`cummean_dia`, regla `00 UTC`) cuya exportación y paridad numérica ONNX **aún está pendiente** de validar para los 12 miembros.
- **Impacto en P2:** instalar `backend/ml/requirements-cpu.txt` (con wheel PyTorch CPU) en `backend/Dockerfile` en lugar de `onnxruntime`; la firma `ConvLSTMInferenceService.predict()` y el esquema JSON de P2 no cambian.

## 6. Distribución reproducible del checkpoint definitivo (`modelo_aire.pt`)

- **Archivo:** `backend/ml/model/modelo_aire.pt` (`43.89 MB` < límite de `50 MB` de GitHub; **SHA-256:** `845dd5c6a78cf3b41494926b59f659c2d6978ac4023e9c8aa38a05b21c4e38cb`, submission `0.49665`).
- **Exclusión Git controlada:** `backend/ml/.gitignore` incluye explícitamente **`!model/modelo_aire.pt`** para que los patrones globales (`model/*.pt` / `ml/model/*`) **no** bloqueen la entrega reproducible de este binario definitivo, manteniendo bloqueados otros `.pt`, `.pth`, `.onnx` y `.npz`. *(Nota para P2: cuando se revise `backend/.gitignore`, mantener coherente que `ml/model/*` no oculte nuevos archivos de configuración ni `modelo_aire.pt`.)*
- **Despliegue alternativo sin binario en Git:** también soporta montaje Docker en `/app/backend/ml/model/modelo_aire.pt` o ruta externa con `KLAWPE_WEIGHTS_PATH`.
- **Latencia y memoria medida (72 h, ensamble 12 modelos PyTorch):**
  - CPU: carga ~`3.4 s`, primera corrida 72 h ~`7.8–9.1 s` (`0.0 ms` en caché regional para obras cercanas), ~`102 MB` pico Python.
  - GPU CUDA: carga ~`1.2 s`, inferencia 72 h ~`2.0 s`, `542 MB` VRAM.
