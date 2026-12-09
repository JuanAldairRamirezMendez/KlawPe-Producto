"""Pruebas de integración de contrato P2 <-> P3 (3 días, terreno opcional y ejemplo ejecutable)."""
from __future__ import annotations

import numpy as np
import torch

from ml.architecture import DownscalingConvLSTMModel
from ml.examples import p2_integration_example
from ml.inference import ConvLSTMInferenceService
from ml.model import ModelConfig
from ml.tests.conftest import make_synthetic_gfs_grid


def test_p2_three_day_contract_with_explicit_terrain_patch_and_zero_context_loss(synthetic_static, tmp_path):
    torch.manual_seed(17)
    model = DownscalingConvLSTMModel(
        hidden_channels=8,
        num_layers=1,
        use_time_features=True,
        use_terrain=True,
        terrain_out_channels=4,
        gfs_lats=synthetic_static["gfs_lats"],
        gfs_lons=synthetic_static["gfs_lons"],
        wrf_lats=synthetic_static["wrf_lats"],
        wrf_lons=synthetic_static["wrf_lons"],
    ).eval()
    weights = tmp_path / "p2_contract.pt"
    torch.save(model.state_dict(), weights)

    norm = tmp_path / "p2_norm.npz"
    np.savez(
        norm,
        mu_x=np.array([70.0, 285.0, 0.0, 0.0], dtype=np.float32),
        sd_x=np.array([15.0, 8.0, 3.0, 3.0], dtype=np.float32),
        mu_y=np.array([68.0, 285.0, 1.0, -1.0], dtype=np.float32),
        sd_y=np.array([5.0, 2.0, 1.0, 1.0], dtype=np.float32),
    )

    cfg = ModelConfig(
        model_version="p2-contract-synth",
        adapter="convlstm",
        weights_path=weights,
        normalization_path=norm,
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
    service = ConvLSTMInferenceService(config=cfg, static=synthetic_static, raise_on_error=True)

    # 2h de contexto previo + 72h de pronóstico => exactamente 72 horas (3 días Lima 0..23)
    grid = make_synthetic_gfs_grid(synthetic_static, n_hours=74, flip_lat=True)
    terrain_patch = {
        "dem": synthetic_static["dem"],
        "slope": np.zeros((70, 35), dtype=np.float32),
        "aspect": np.zeros((70, 35), dtype=np.float32),
        "wrf_lats": synthetic_static["wrf_lats"],
        "wrf_lons": synthetic_static["wrf_lons"],
    }

    flat_points = service.predict(grid, terrain_patch, -9.5338, -77.5231)
    assert len(flat_points) == 72
    assert [p["h"] for p in flat_points] == list(range(24)) * 3
    for pt in flat_points:
        assert set(pt.keys()) == {"h", "t", "rh", "w"}
        assert isinstance(pt["h"], int)
        assert isinstance(pt["t"], float)
        assert isinstance(pt["rh"], float)
        assert isinstance(pt["w"], float)

    grouped = service.predict_days(grid, terrain_patch, -9.5338, -77.5231, expected_days=3)
    assert len(grouped["days"]) == 3
    assert [len(day["local"]) for day in grouped["days"]] == [24, 24, 24]
    assert grouped["cell"]["grid_elevation_m"] is not None


def test_p2_integration_example_runs_cleanly():
    p2_integration_example.main()
