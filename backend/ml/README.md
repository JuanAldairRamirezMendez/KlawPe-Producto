# Módulo ML (`backend/ml/`) — Vaciado Andino (P3)

Implementación de la capa ML, preprocesamiento físico/geográfico, registro de modelos y herramientas de recepción/validación para **Vaciado Andino** (Hackathon IA PUCP 2026), ubicada en **`backend/ml/`** según `PLAN.md` (§6 y §10) para integrarse limpiamente con el backend FastAPI de **P2** sin alterar archivos de **P1** o **P2**.

> **Estado actual:** Estructura alineada a `backend/ml/`, contratos e integración P2 verificados en `worktree` contra `origin/feature/contract-schemas` (`45ca324`), exportación ONNX verificada de forma aislada únicamente sobre fixtures sintéticos (`opset=17`), dependencias CPU portables y herramientas de auditoría/inspección listas. **`ConvLSTMInferenceService().available` permanece en `False`** por defecto hasta recibir el checkpoint definitivo de Kaggle de Christian junto con `normalization.npz` y `static.npz`. Nunca genera predicciones falsas ni usa `strict=False`.

Para el contrato detallado P2↔P3, auditoría contra `backend/domain/forecast_service.py` y ejemplo verificado de integración, ver [`P2_INTEGRATION_GUIDE.md`](P2_INTEGRATION_GUIDE.md).

---

## Estructura del módulo

```text
backend/ml/
├── __init__.py
├── .gitignore                    # Excluye pesos binarios (*.pt, *.onnx, *.npz) y reportes generados
├── README.md
├── P2_INTEGRATION_GUIDE.md       # Contrato P2 <-> P3, discrepancias, Dockerfile y hook verificado
├── requirements-cpu.txt          # Dependencias mínimas de runtime CPU (torch, numpy, PyYAML)
├── requirements-dev.txt          # Extras para tests y scripts de validación/evidencia
├── architecture/
│   ├── convlstm_cell.py          # ConvLSTMCell / ConvLSTMStack parametrizables
│   ├── terrain_encoder.py        # Features topográficas (DEM, pendiente, sin/cos aspecto) + TerrainEncoder
│   ├── convlstm_model.py         # DownscalingConvLSTMModel (GFS 17x13 -> WRF 70x35)
│   └── starter_net.py            # Net(w=64) oficial del starter (referencia provisional separada)
├── inference/
│   ├── contracts.py              # Protocolo WeatherPredictor, parseo UTC/Lima, load_static()
│   ├── grid_builder.py           # Validación física, reorientación, unidades, normalización, ventanas strict=True
│   ├── point_extractor.py        # Extracción nearest/bilinear 70x35, {h, t, rh, w} y elapsed/forecast
│   ├── starter_adapter.py        # Adaptador StarterPredictor (referencia provisional)
│   ├── convlstm_adapter.py       # ConvLSTMPredictor + OnnxWeatherPredictor opcional
│   └── service.py                # ConvLSTMInferenceService (fachada pública + caché regional)
├── model/
│   ├── .gitkeep
│   ├── config.yaml               # Configuración declarativa de artefactos y arquitectura
│   ├── export_onnx.py            # Script opcional PyTorch -> ONNX con validación de paridad
│   └── registry.py               # ModelRegistry: carga strict=True, provenance, CPU/GPU
├── tools/
│   ├── inspect_checkpoint.py     # Inspección segura (weights_only=True), parámetros, SHA-256, compatibilidad
│   ├── audit_notebook.py         # Auditoría estática AST/JSON de notebooks (sin ejecutar celdas)
│   └── export_handoff.py         # Empaquetado validado de weights + normalization.npz + reference_predictions.npz
├── validation/
│   ├── validate_gfs_live.py      # Auditoría Open-Meteo real, 3 días Lima (elapsed vs forecast) y caché 2 obras
│   ├── scientific_eval.py        # Comparación GFS 27 km vs KlawPe 3 km vs WRF 3 km + datos P1/P2
│   └── reports/.gitkeep
├── examples/
│   └── p2_integration_example.py
└── tests/                        # Pruebas unitarias y de integración (fixtures sintéticos etiquetados)
```

---

## Instalación portable y ejecución en CPU (sin rutas absolutas)

### Runtime mínimo para P2 / Docker (CPU)

Desde la raíz del repo:

```bash
pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r backend/ml/requirements-cpu.txt
```

### Verificación de importación oficial para P2 (ejecutando desde `backend/`)

```bash
cd backend
python -c "from ml.inference.service import ConvLSTMInferenceService; s = ConvLSTMInferenceService(); print(s.available, s.health())"
```

### Pruebas y scripts reproducibles (desde `backend/`)

```bash
cd backend
python -m pytest -v ml/tests
python -m ml.examples.p2_integration_example
python -m ml.model.export_onnx --check-only
python -m ml.validation.validate_gfs_live
python -m ml.validation.scientific_eval
```

Si ejecutas `uvicorn backend.api.main:app` o `pytest` desde la **raíz del repositorio**, configura `PYTHONPATH` incluyendo tanto la raíz como `backend/` (por ejemplo `PYTHONPATH=.:backend` en Linux/macOS o `.;backend` en Windows) para que coexistan `backend.*` y `ml.*`.

Variables de entorno opcionales para ejecutar desde cualquier directorio o contenedor:
- `KLAWPE_ML_CONFIG`, `KLAWPE_WEIGHTS_PATH`, `KLAWPE_NORM_PATH`, `KLAWPE_STATIC_PATH`, `KLAWPE_ML_DEVICE`
- `KLAWPE_DATA_DIR`, `KLAWPE_TRAIN_PATH`, `KLAWPE_TRAINING_REPO` (para scripts de validación científica/GFS)

---

## Estado de capacidad ONNX (opcional)

- El entorno base de producción/desarrollo usa PyTorch (`backend/ml/requirements-cpu.txt`) y no requiere `onnx`/`onnxruntime` instalados para funcionar.
- La exportación con `ml.model.export_onnx` (`opset=17`) y ejecución con `OnnxWeatherPredictor` (`onnxruntime` `CPUExecutionProvider`) se verificó de forma aislada sobre **fixtures sintéticos** tanto de `DownscalingConvLSTMModel` como de `StarterNet` (`F.grid_sample`), logrando paridad numérica en inferencia de 72 horas (`max_diff < 1e-6`).
- **Pendiente obligatorio:** La exportación ONNX **no debe considerarse validada para producción** hasta exportar y comprobar paridad numérica (`pytorch_ref` + `onnx_pytorch`) con el checkpoint real y `reference_predictions.npz` de Christian.

---

## Flujo rápido al recibir el checkpoint y notebook de Christian

1. **Auditar el notebook estáticamente (sin ejecutar ni reentrenar):**
   ```bash
   cd backend
   python -m ml.tools.audit_notebook <ruta_notebook.ipynb> --out-md ml/validation/reports/notebook_audit.md
   ```
2. **Inspeccionar el checkpoint `.pt`:**
   ```bash
   cd backend
   python -m ml.tools.inspect_checkpoint <ruta_checkpoint.pt> --static <ruta_static.npz>
   ```
3. **Exportar artefactos exactos de normalización y referencia** usando `ml.tools.export_handoff` dentro del entorno de entrenamiento oficial.
4. **Actualizar `backend/ml/model/config.yaml`** (o añadir adaptador en `backend/ml/architecture/` + `backend/ml/inference/` si cambia la topología) y verificar `ConvLSTMInferenceService().available == True`.
5. **Validar paridad y generar evidencia científica final (misma escala/región/instante):**
   ```bash
   cd backend
   python -m ml.validation.scientific_eval --weights <checkpoint.pt> --norm <normalization.npz> --static <static.npz> --train-npz <train.npz>
   python -m ml.model.export_onnx --weights <checkpoint.pt> --norm <normalization.npz> --static <static.npz> --data <test.npz> --ref <reference_predictions.npz>
   ```
