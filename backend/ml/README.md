# Módulo ML (`backend/ml/`) — Vaciado Andino (P3)

Implementación, integración y validación del modelo definitivo **AIRE** (`modelo_aire.pt`) para **Vaciado Andino** (Hackathon IA PUCP 2026), bajo **`backend/ml/`** según `PLAN.md` (§§6 y 10).

> **Estado actual:** Modelo definitivo **AIRE activo (`available=True`)** con `modelo_aire.pt` (`43.89 MB`, submission confirmada **`0.49665`**, metadata `0.4967`, ensamble de **12 U-Net** con **`8,893,808`** parámetros y estáticos/normalización embebidos). Ejecutando **PyTorch CPU** como runtime operativo (ONNX Runtime queda pendiente/diferido respecto a `PLAN.md`).

Para el contrato detallado P2↔P3 y los cambios requeridos en `backend/`, ver [`P2_INTEGRATION_GUIDE.md`](P2_INTEGRATION_GUIDE.md).

---

## Estructura del módulo

```text
backend/ml/
├── __init__.py
├── .gitignore                        # Excluye binarios/npz/reportes; permite !model/modelo_aire.pt
├── README.md
├── P2_INTEGRATION_GUIDE.md           # Contrato P2 <-> P3, historia 00 UTC, desviación ONNX y Docker
├── requirements-cpu.txt              # torch>=2.1, numpy>=1.24, pandas>=2.0, PyYAML>=6.0
├── requirements-dev.txt              # Extras para tests y validación (pytest, requests, matplotlib)
├── architecture/
│   ├── aire_downscaler.py            # UNetDS + Downscaler (aire_infer.py) + pickle audit/safe_globals
│   ├── convlstm_cell.py / _model.py  # Arquitectura ConvLSTM separada
│   ├── terrain_encoder.py            # Features topográficas + TerrainEncoder
│   └── starter_net.py                # Net(w=64) del starter oficial (referencia separada)
├── inference/
│   ├── aire_adapter.py               # AirePredictor + validación continua desde 00 UTC / need_seq=5h
│   ├── contracts.py                  # WeatherPredictor, parseo UTC/Lima, load_static()
│   ├── grid_builder.py               # Validación física, orientación N→S/W→E, unidades, ventanas strict=True
│   ├── point_extractor.py            # Extracción nearest/bilinear 70x35, {h, t, rh, w} y elapsed/forecast
│   ├── convlstm_adapter.py / starter_adapter.py
│   └── service.py                    # ConvLSTMInferenceService (fachada P2 + caché regional)
├── model/
│   ├── .gitkeep
│   ├── modelo_aire.pt                # Checkpoint definitivo AIRE (43.89 MB, SHA-256 verificada)
│   ├── config.yaml                   # adapter="aire", past_hours=5, runtime="pytorch"
│   ├── export_onnx.py                # Herramienta opcional ONNX (diferida para ensamble AIRE)
│   └── registry.py                   # ModelRegistry: strict=True, safe_globals y provenance
├── tools/
│   ├── inspect_checkpoint.py / audit_notebook.py / export_handoff.py
├── validation/
│   ├── evidence/                     # Gráficas seleccionadas del modelo AIRE sobre test oficial
│   ├── reports/.gitkeep              # Salidas locales de scientific_eval.py (ignoradas en Git)
│   ├── validate_gfs_live.py
│   └── scientific_eval.py
├── examples/
│   └── p2_integration_example.py
└── tests/                            # 29 pruebas unitarias, contrato P2 y adaptador AIRE
```

---

## Instalación reproducible y ejecución en CPU (sin rutas personales)

```bash
pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r backend/ml/requirements-cpu.txt
```

Desde `backend/` (o desde cualquier copia limpia del repositorio con `backend/` en `PYTHONPATH`):

```bash
cd backend
python -c "from ml.inference.service import ConvLSTMInferenceService; s = ConvLSTMInferenceService(); print(s.available, s.health())"
python -m pytest -v ml/tests
python -m ml.examples.p2_integration_example
```

---

## Seguridad, checkpoint definitivo y conclusiones de auditoría

- **Procedencia y carga segura (`modelo_aire.pt`):**
  - Tamaño: `43,888,087` bytes (`43.89 MB`, compatible con el límite de `50 MB` de GitHub).
  - **SHA-256:** `845dd5c6a78cf3b41494926b59f659c2d6978ac4023e9c8aa38a05b21c4e38cb`.
  - `aire_downscaler.py` ejecuta primero `audit_aire_checkpoint_pickle()` (`pickletools`) contra una lista blanca de opcodes (`torch`, `numpy`, `OrderedDict`, `_codecs.encode`) y deserializa mediante `torch.serialization.safe_globals` + `weights_only=True` y `strict=True` por miembro (evitando `weights_only=False` indiscriminado).
  - `backend/ml/.gitignore` declara `!model/modelo_aire.pt` para permitir la entrega reproducible del checkpoint sin exponer pesos provisionales ni archivos `.npz`. También soporta montaje Docker en `/app/backend/ml/model:ro` o `KLAWPE_WEIGHTS_PATH`.
- **Auditoría de la tabla `bias` (`24 × 70 × 35 × 4`):**
  - La tabla `bias` almacenada dentro de `modelo_aire.pt` (metadata `sesgo_hasta='2024-07-02'`, `ventana_sesgo=30`) se reprodujo **exclusivamente** a partir del `train.npz` oficial (`Y_train − GFS_train interpolado`) usando el **2 de julio de 2024 como límite superior exclusivo** (`2024-06-02 00 UTC` ≤ *t* < `2024-07-02`, último registro observado `2024-06-30 23 UTC`, `672 h` / `28` días observados al faltar 22 jun y 1 jul).
  - Todas las celdas, horas y canales (`2450 × 24 × 4`) coinciden con diferencia absoluta máxima **`0.000119`** (`6.98e-6` media por redondeo `float32`).
  - **Alcance estricto:** esta verificación aplica únicamente a `bias`; no audita ni demuestra el origen de `hourly`, del resto de la normalización ni de los pesos entrenados (que requieren el código fuente completo de entrenamiento).
- **Desempeño medido (72 h objetivo sobre `data/test.npz` y paridad):**
  - Paridad exacta vs `aire_infer.py` (`72 h`, `2024070205..2024070504`): **`max_diff = 0.0`**.
  - **CPU:** carga `3.41 s`, primera corrida 72 h (incluyendo `build_inputs` y extracción) `7.76–9.09 s`, acierto de caché regional `0.0 ms`, pico de memoria Python `101.54 MB`.
  - **GPU CUDA (RTX 2050):** carga `1.18–1.30 s`, inferencia `72 h` `2.00 s` (`24 h` `1.79 s`), pico VRAM `542.28 MB`.
  - **ONNX Runtime (`PLAN.md`):** queda documentado como **pendiente / desviación frente a `PLAN.md`**. Producción opera con **PyTorch CPU** (`runtime="pytorch"`) hasta validar equivalencia numérica integral del ensamble completo de 12 modelos y su preprocesamiento diario en ONNX.

---

## Evidencias visuales seleccionadas (para producto y pitch)

Ubicadas en [`backend/ml/validation/evidence/`](validation/evidence/):

| Archivo | Fecha simulada | Fuente de datos | Qué muestra |
|---|---|---|---|
| [`gfs_vs_aire_2024071012.png`](validation/evidence/gfs_vs_aire_2024071012.png) | `2024-07-10 12:00 UTC` | `data/test.npz` oficial + `modelo_aire.pt` | Comparación espacial GFS 27 km vs AIRE 3 km con idéntica región y escala compartida por variable (`RH %`, `T K`, `U m/s`, `V m/s`). |
| [`serie_huaraz_20240710.png`](validation/evidence/serie_huaraz_20240710.png) | `2024-07-10 00..23 UTC` | `data/test.npz` oficial + `modelo_aire.pt` | Series horarias interpoladas en Huaraz (`-9.5338, -77.5231`); `T` en `°C` solo para lectura. |
| [`serie_willcahuain_20240710.png`](validation/evidence/serie_willcahuain_20240710.png) | `2024-07-10 00..23 UTC` | `data/test.npz` oficial + `modelo_aire.pt` | Series horarias interpoladas en Willcahuain (`-9.4905, -77.5075`); `T` en `°C` solo para lectura. |

### Limitaciones científicas obligatorias (no omitir en pitch ni reportes)

- **`data/test.npz` solo contiene GFS, no WRF observado ni estaciones:** las gráficas comparan dos salidas modeladas (GFS 27 km vs AIRE 3 km). **No** demuestran mayor exactitud frente a WRF independiente (métrica no medida porque no existen etiquetas WRF en el período test).
- **Score `0.49665` / `0.4967`:** corresponde a la submission confirmada por Christian (`0.4967` en metadata); no fue recalculado localmente contra etiquetas privadas de Kaggle.
- **Dispersión entre los 12 modelos:** en `2024-07-10` la desviación promedio entre miembros fue RH `2.27 pp`, T `0.228 K`, U `0.388 m/s`, V `0.377 m/s`; representa **desacuerdo entre miembros**, **no** incertidumbre probabilística calibrada.
- **Regla de las `00:00 UTC`:** por diseño de `aire_infer.py`, a las `00 UTC` el modelo devuelve `GFS interpolado + bias` sin corrección neuronal, por lo que las series horarias pueden presentar un salto a medianoche UTC.
