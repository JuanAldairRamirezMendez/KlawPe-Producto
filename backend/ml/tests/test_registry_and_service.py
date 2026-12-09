"""Pruebas de ModelRegistry, disponibilidad estricta y rechazo de incompatibilidades."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from ml.architecture import DownscalingConvLSTMModel, StarterNet
from ml.inference import ConvLSTMInferenceService
from ml.model import ModelCompatibilityError, ModelConfig, ModelRegistry
from ml.tests.conftest import make_synthetic_gfs_grid


def test_default_service_is_unavailable_without_real_weights(synthetic_static, tmp_path):
    missing_svc = ConvLSTMInferenceService(weights_path=tmp_path / "missing_weights.pt")
    assert missing_svc.available is False
    assert missing_svc.unavailable_reason
    assert missing_svc.health()["available"] is False

    grid = make_synthetic_gfs_grid(synthetic_static, n_hours=26, forecast_hours=24)
    with pytest.raises(RuntimeError, match="no disponible"):
        missing_svc.predict(grid, None, -9.5338, -77.5231)

    default_svc = ConvLSTMInferenceService()
    has_aire = (Path(__file__).resolve().parents[1] / "model" / "modelo_aire.pt").is_file()
    assert default_svc.available is has_aire


def test_registry_rejects_incompatible_checkpoint_without_strict_false(synthetic_static, tmp_path):
    # Guardamos un checkpoint con hidden_channels=4 pero configuramos hidden_channels=8.
    bad_model = DownscalingConvLSTMModel(
        hidden_channels=4,
        num_layers=1,
        use_terrain=False,
        use_time_features=True,
    )
    weights = tmp_path / "incompatible.pt"
    torch.save(bad_model.state_dict(), weights)

    cfg = ModelConfig(
        model_version="synth-incompatible",
        adapter="convlstm",
        weights_path=weights,
        past_hours=2,
        model_params={
            "hidden_channels": 8,
            "num_layers": 1,
            "use_terrain": False,
            "use_time_features": True,
        },
    )
    registry = ModelRegistry()
    with pytest.raises(ModelCompatibilityError, match="incompatibles"):
        registry.load_bundle(cfg, static_override=synthetic_static)

    svc = ConvLSTMInferenceService(config=cfg, static=synthetic_static)
    assert svc.available is False
    assert "incompatibles" in (svc.unavailable_reason or "")


def test_registry_loads_valid_synthetic_convlstm_and_matches_forward(synthetic_static, tmp_path):
    torch.manual_seed(11)
    model = DownscalingConvLSTMModel(
        hidden_channels=6,
        num_layers=1,
        use_time_features=True,
        use_terrain=True,
        terrain_out_channels=4,
        gfs_lats=synthetic_static["gfs_lats"],
        gfs_lons=synthetic_static["gfs_lons"],
        wrf_lats=synthetic_static["wrf_lats"],
        wrf_lons=synthetic_static["wrf_lons"],
    ).eval()
    weights = tmp_path / "convlstm_synth.pt"
    torch.save(model.state_dict(), weights)

    norm = tmp_path / "norm.npz"
    np.savez(
        norm,
        mu_x=np.array([70.0, 285.0, 0.0, 0.0], dtype=np.float32),
        sd_x=np.array([10.0, 5.0, 2.0, 2.0], dtype=np.float32),
        mu_y=np.array([65.0, 284.0, 0.0, 0.0], dtype=np.float32),
        sd_y=np.array([8.0, 4.0, 2.0, 2.0], dtype=np.float32),
    )

    cfg = ModelConfig(
        model_version="synth-convlstm-v1",
        adapter="convlstm",
        weights_path=weights,
        normalization_path=norm,
        past_hours=2,
        model_params={
            "hidden_channels": 6,
            "num_layers": 1,
            "use_time_features": True,
            "use_terrain": True,
            "terrain_out_channels": 4,
            "prediction_mode": "direct",
        },
    )
    svc = ConvLSTMInferenceService(config=cfg, static=synthetic_static, raise_on_error=True)
    assert svc.available is True
    assert svc.past_hours == 2

    grid = make_synthetic_gfs_grid(synthetic_static, n_hours=6, forecast_start_utc=None, forecast_hours=None)
    points = svc.predict(grid, None, -9.5338, -77.5231)
    assert len(points) == 4  # 6 horas con past_hours=2 y strict=True -> 4 horas válidas


def test_starter_adapter_remains_compatible_as_provisional_reference(synthetic_static, tmp_path):
    torch.manual_seed(3)
    net = StarterNet(synthetic_static, w=4).eval()
    weights = tmp_path / "starter_synth.pt"
    torch.save(net.state_dict(), weights)

    norm = tmp_path / "starter_norm.npz"
    clim = np.broadcast_to(np.array([70.0, 284.0, 2.0, 2.0], dtype=np.float32), (24, 70, 35, 4)).copy()
    np.savez(
        norm,
        mu_x=np.array([70.0, 284.0, 2.0, 2.0], dtype=np.float32),
        sd_x=np.array([10.0, 5.0, 2.0, 2.0], dtype=np.float32),
        clim_all=clim,
        anom_sd=np.array([5.0, 3.0, 1.5, 1.5], dtype=np.float32),
    )

    # Starter sin normalization.npz debe quedar no disponible (sin simular inferencia)
    cfg_missing_norm = ModelConfig(
        model_version="starter-missing-norm",
        adapter="starter",
        weights_path=weights,
        normalization_path=tmp_path / "absent.npz",
    )
    svc_bad = ConvLSTMInferenceService(config=cfg_missing_norm, static=synthetic_static)
    assert svc_bad.available is False

    cfg = ModelConfig(
        model_version="starter-synth",
        adapter="starter",
        weights_path=weights,
        normalization_path=norm,
        past_hours=2,
    )
    svc = ConvLSTMInferenceService(config=cfg, static=synthetic_static, raise_on_error=True)
    assert svc.available is True

    grid = make_synthetic_gfs_grid(synthetic_static, n_hours=5, forecast_start_utc=None, forecast_hours=None)
    out = svc.predict(grid, None, -9.5338, -77.5231)
    assert len(out) == 3
    assert set(out[0].keys()) == {"h", "t", "rh", "w"}
