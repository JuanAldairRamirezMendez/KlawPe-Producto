"""Ejemplo funcional de consumo del servicio ML para P2 (datos sintéticos etiquetados).

Demuestra:
1) Inicialización segura sin pesos definitivos (available=False -> P2 usa fallback barométrico).
2) Construcción del diccionario gfs_grid con timestamps explícitos y contexto previo (past_hours)
   para obtener exactamente 3 días completos (72 h) en hora local de Lima (UTC-5).
3) Flujo completo con checkpoint sintético temporal (sin modificar ml/model/).
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile

import numpy as np
import torch

from ml.architecture.convlstm_model import DownscalingConvLSTMModel
from ml.inference.service import ConvLSTMInferenceService
from ml.model.registry import ModelConfig


def _build_synthetic_static() -> dict[str, np.ndarray]:
    """Grillas sintéticas con las mismas formas y orientaciones que static.npz oficial."""
    return {
        "gfs_lats": np.linspace(-7.25, -11.25, 17, dtype=np.float32),
        "gfs_lons": np.linspace(-79.0, -76.0, 13, dtype=np.float32),
        "wrf_lats": np.linspace(-10.2642, -8.4031, 70, dtype=np.float32),
        "wrf_lons": np.linspace(-78.0330, -77.1036, 35, dtype=np.float32),
        "dem": np.linspace(200.0, 5200.0, 70 * 35, dtype=np.float32).reshape(70, 35),
    }


def _build_synthetic_gfs_grid_for_3_days(
    static: dict[str, np.ndarray],
    *,
    past_hours: int = 2,
) -> dict:
    """Construye gfs_grid sintético con past_hours de contexto + 72 h (3 días Lima completos)."""
    # Día 0 00:00 en Lima (UTC-5) equivale a 05:00 UTC.
    forecast_start_utc = datetime(2026, 12, 7, 5, 0, tzinfo=timezone.utc)
    context_start_utc = forecast_start_utc - timedelta(hours=past_hours)
    total_hours = past_hours + 72
    times = [(context_start_utc + timedelta(hours=i)).strftime("%Y%m%d%H") for i in range(total_hours)]

    base_shape = (total_hours, 17, 13)
    return {
        "lat": static["gfs_lats"].tolist(),
        "lng": static["gfs_lons"].tolist(),
        "times": times,
        "forecast_start": forecast_start_utc.isoformat(),
        "forecast_hours": 72,
        "t": np.full(base_shape, 12.0, dtype=np.float32),   # °C
        "rh": np.full(base_shape, 68.0, dtype=np.float32),  # %
        "u": np.full(base_shape, 2.5, dtype=np.float32),    # m/s
        "v": np.full(base_shape, -1.5, dtype=np.float32),   # m/s
        "bounds": {
            "lat_min": float(static["gfs_lats"].min()),
            "lat_max": float(static["gfs_lats"].max()),
            "lng_min": float(static["gfs_lons"].min()),
            "lng_max": float(static["gfs_lons"].max()),
        },
    }


def main() -> None:
    print("1) Inicialización por defecto (activa AIRE si modelo_aire.pt está presente):")
    default_service = ConvLSTMInferenceService()
    print("   health:", default_service.health())
    expected_avail = (Path(__file__).resolve().parents[1] / "model" / "modelo_aire.pt").is_file()
    assert default_service.available is expected_avail
    missing_service = ConvLSTMInferenceService(weights_path="nonexistent_checkpoint.pt")
    assert missing_service.available is False

    print("\n2) Simulación de consumo P2 con checkpoint sintético temporal (NO datos reales):")
    static = _build_synthetic_static()
    gfs_grid = _build_synthetic_gfs_grid_for_3_days(static, past_hours=2)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        model = DownscalingConvLSTMModel(
            hidden_channels=8,
            num_layers=1,
            use_time_features=True,
            use_terrain=True,
            terrain_out_channels=4,
            gfs_lats=static["gfs_lats"],
            gfs_lons=static["gfs_lons"],
            wrf_lats=static["wrf_lats"],
            wrf_lons=static["wrf_lons"],
        ).eval()

        weights_path = tmp_dir / "synthetic_convlstm.pt"
        torch.save(model.state_dict(), weights_path)

        norm_path = tmp_dir / "synthetic_norm.npz"
        np.savez(
            norm_path,
            mu_x=np.array([70.0, 285.0, 0.0, 0.0], dtype=np.float32),
            sd_x=np.array([15.0, 8.0, 3.0, 3.0], dtype=np.float32),
            mu_y=np.array([68.0, 285.0, 1.0, -1.0], dtype=np.float32),
            sd_y=np.array([10.0, 5.0, 2.0, 2.0], dtype=np.float32),
        )

        cfg = ModelConfig(
            model_version="synthetic-demo-only",
            adapter="convlstm",
            weights_path=weights_path,
            normalization_path=norm_path,
            past_hours=2,
            model_params={
                "hidden_channels": 8,
                "num_layers": 1,
                "use_time_features": True,
                "use_terrain": True,
                "terrain_out_channels": 4,
                "prediction_mode": "direct",
            },
        )
        svc = ConvLSTMInferenceService(config=cfg, static=static, raise_on_error=True)
        assert svc.available is True

        # Contrato público acordado con P2:
        hourly_points = svc.predict(
            gfs_grid=gfs_grid,
            terrain_patch=None,  # Usa DEM de static cuando terrain_patch es None
            obra_lat=-9.5338,
            obra_lng=-77.5231,
        )
        print(f"   predict() -> {len(hourly_points)} horas; primera hora: {hourly_points[0]}")

        grouped = svc.predict_days(
            gfs_grid=gfs_grid,
            terrain_patch=None,
            obra_lat=-9.5338,
            obra_lng=-77.5231,
            expected_days=3,
        )
        print(
            "   predict_days() ->",
            [(d["date"], len(d["local"])) for d in grouped["days"]],
            "| celda:",
            grouped["cell"],
        )


if __name__ == "__main__":
    main()
