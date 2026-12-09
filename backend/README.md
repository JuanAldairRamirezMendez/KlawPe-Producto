# Vaciado Andino — Backend

API FastAPI para decidir el mejor horario de vaciado de concreto en altura.
Combina pronóstico de **Open-Meteo** (GFS/NOAA), caché (Redis/InMemory), un
motor de análisis portado de `src/lib/model.ts` y exportación de reportes PDF.

## Requisitos

- Python 3.11+
- (Opcional) Docker + Docker Compose
- (Opcional) Redis 7

## Instalación local

```bash
cd <raíz-del-repo>
python -m venv .venv
source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu \
  -r backend/requirements.txt -r backend/ml/requirements-cpu.txt

# desarrollo / tests
pip install -r backend/requirements-dev.txt
```

## Ejecutar la API

Desde la **raíz del repo** (para que el paquete `backend` sea importable):

```bash
uvicorn backend.api.main:app --reload --port 8000
```

- Docs interactivas: http://localhost:8000/docs
- Healthcheck: http://localhost:8000/health

## Docker Compose

```bash
cd backend
docker compose up --build
```

Levanta:

| Servicio | Puerto | Descripción |
|---|---|---|
| `api` | 8000 | FastAPI + uvicorn |
| `redis` | 6381 | Caché de pronósticos (TTL 30 min) |

> El contexto de build es la raíz del repo (`context: ..`), porque el paquete
> Python se llama `backend`. Los pesos de P3 se montan desde `backend/ml/model`
> en `/app/ml/model`.
> Los pesos AIRE se montan en `/app/backend/ml/model` y el contenedor expone
> ambas raíces de importación (`backend.*` y `ml.*`).
>
> El puerto de host de Redis es **6381** por defecto (6379/6380 suelen estar
> ocupados por otros proyectos). Si también choca, usa `REDIS_HOST_PORT=<puerto>`.

## Variables de entorno

| Variable | Default | Descripción |
|---|---|---|
| `REDIS_URL` | *(vacío)* | Si se define, usa Redis; si no, `InMemoryCache`. |
| `OBRAS_DB_PATH` | `<repo>/data/obras.db` | Ruta SQLite para las obras. |
| `ENABLE_ML_GRID` | `0` | `1` para activar AIRE dentro de su cobertura; Compose lo habilita. |
| `CORS_ORIGINS` | `http://localhost:5173,...` | Orígenes permitidos (coma-separados). |
| `LOG_LEVEL` | `INFO` | Nivel de logging. |

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/health` | Healthcheck. |
| `POST` | `/api/forecast` | Pronóstico de 3 días (24 h/día). |
| `GET` | `/api/forecast/export` | PDF del reporte (query: `lat,lng,alt,mix,obra_id`). |
| `GET` | `/api/obras` | Lista obras. |
| `GET` | `/api/obras/{id}` | Obtiene una obra. |
| `POST` | `/api/obras` | Crea obra (validación Pydantic + dominio). |
| `PUT` | `/api/obras/{id}` | Actualiza obra (parcial). |
| `DELETE` | `/api/obras/{id}` | Elimina obra. |

### Ejemplo

```bash
curl -X POST http://localhost:8000/api/forecast \
  -H "Content-Type: application/json" \
  -d '{"lat": -9.5338, "lng": -77.5231, "alt": 3120, "mix": 20}'

curl -o reporte.pdf \
  "http://localhost:8000/api/forecast/export?lat=-9.5338&lng=-77.5231&alt=3120&mix=20"
```

`status` del pronóstico: `live` | `cache` | `ml` | `fallback` | `demo`.

## Contrato con el frontend

El contrato Pydantic vive en `backend/api/schemas.py` y su espejo TypeScript en
`src/lib/api-client.ts`. **Cualquier cambio requiere acuerdo P1↔P2.**

## Verificar caché (hits/misses)

Los logs indican `cache HIT` / `cache MISS`:

```bash
# Primera llamada → MISS + live; segunda (<30 min) → HIT + cache
curl -s -X POST localhost:8000/api/forecast -H 'Content-Type: application/json' \
  -d '{"lat":-9.5338,"lng":-77.5231,"alt":3120,"mix":20}' > /dev/null
curl -s -X POST localhost:8000/api/forecast -H 'Content-Type: application/json' \
  -d '{"lat":-9.5338,"lng":-77.5231,"alt":3120,"mix":20}' | python -c "import sys,json;print(json.load(sys.stdin)['status'])"
```

## Tests

```bash
python -m pytest backend -q
```

Cubren: motor de análisis, indexado de días, caché, validación 422, CRUD de
obras y generación de PDF (sin red).

## Integración ML (P3)

 El camino operativo usa el ensamble AIRE con PyTorch CPU:

- Con `ENABLE_ML_GRID=1` y coordenadas dentro de cobertura se descarga GFS
  17×13, se corre `ConvLSTMInferenceService.predict()` y se responde
  `status: "ml"` si se obtienen las 72 horas completas.
- La serie GFS del contrato se obtiene por separado de la serie local.
- Fuera de cobertura o ante error de inferencia se usa Open-Meteo puntual y
  `status: "live"`; si tampoco hay servicio ni caché completa, se muestran
  datos demo (`status: "demo"`).
- El runtime actual es PyTorch CPU; ONNX sigue pendiente de validar para el
  ensamble completo. La ecuación de evaporación y la precisión frente a
  observaciones independientes siguen siendo criterios de validación antes
  de producción.
