import os
import sys
import tempfile
from pathlib import Path

# Permite `import backend.*` al ejecutar pytest desde la raíz del repo.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# Configuración aislada ANTES de importar la app/repositorio.
os.environ.pop("REDIS_URL", None)  # forzar InMemoryCache en tests
os.environ["ENABLE_ML_GRID"] = "0"
os.environ["OBRAS_DB_PATH"] = str(Path(tempfile.mkdtemp(prefix="va-test-")) / "obras.db")
