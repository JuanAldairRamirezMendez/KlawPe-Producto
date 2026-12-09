"""Pruebas de caché regional multi-obra, dispositivos CPU/GPU, exportación ONNX y métricas científicas."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
import torch

from ml.architecture import DownscalingConvLSTMModel
from ml.inference import ConvLSTMInferenceService
from ml.model import ModelConfig
from ml.model.export_onnx import check_onnx_environment, export_model_to_onnx
from ml.tests.conftest import make_synthetic_gfs_grid
from ml.validation.scientific_eval import (
    bilinear_gfs_to_wrf,
    compute_cold_detection_metrics,
    compute_error_metrics,
    run_scientific_evaluation,
)


def test_regional_cache_reuses_inference_across_two_obras(synthetic_static, tmp_path):
    torch.manual_seed(21)
    model = DownscalingConvLSTMModel(
        hidden_channels=4,
        num_layers=1,
        use_time_features=True,
        use_terrain=True,
        terrain_out_channels=4,
        gfs_lats=synthetic_static["gfs_lats"],
        gfs_lons=synthetic_static["gfs_lons"],
        wrf_lats=synthetic_static["wrf_lats"],
        wrf_lons=synthetic_static["wrf_lons"],
    ).eval()
    weights = tmp_path / "cached_convlstm.pt"
    torch.save(model.state_dict(), weights)
    norm = tmp_path / "cached_norm.npz"
    np.savez(
        norm,
        mu_x=np.array([70.0, 285.0, 0.0, 0.0], dtype=np.float32),
        sd_x=np.array([15.0, 8.0, 3.0, 3.0], dtype=np.float32),
        mu_y=np.array([68.0, 285.0, 0.0, 0.0], dtype=np.float32),
        sd_y=np.array([5.0, 2.0, 1.0, 1.0], dtype=np.float32),
    )

    cfg = ModelConfig(
        model_version="cache-test-v1",
        adapter="convlstm",
        weights_path=weights,
        normalization_path=norm,
        past_hours=2,
        model_params={
            "hidden_channels": 4,
            "num_layers": 1,
            "use_time_features": True,
            "use_terrain": True,
            "terrain_out_channels": 4,
            "prediction_mode": "direct",
        },
    )
    svc = ConvLSTMInferenceService(config=cfg, static=synthetic_static, device="auto", raise_on_error=True)
    assert svc.available is True
    assert svc.provenance.get("weights_sha256")

    grid = make_synthetic_gfs_grid(synthetic_static, n_hours=74)
    res_huaraz = svc.predict_days(grid, None, -9.5338, -77.5231, expected_days=3)
    res_willcahuain = svc.predict_days(grid, None, -9.4905, -77.5075, expected_days=3)

    assert res_huaraz["cache_hit"] is False
    assert res_willcahuain["cache_hit"] is True
    assert res_willcahuain["inference_ms"] == 0.0
    assert res_huaraz["cell"]["row"] != res_willcahuain["cell"]["row"]
    assert svc.health()["cache"]["hits"] == 1
    assert svc.health()["cache"]["misses"] == 1

    # Cambio en gfs_grid debe invalidar la clave de caché regional
    grid_changed = make_synthetic_gfs_grid(synthetic_static, n_hours=74)
    grid_changed["t"] = grid_changed["t"] + 1.0
    res_changed = svc.predict_days(grid_changed, None, -9.4905, -77.5075, expected_days=3)
    assert res_changed["cache_hit"] is False


def test_onnx_preflight_and_blocked_without_artifacts(tmp_path):
    cap = check_onnx_environment()
    assert isinstance(cap.recommendation, str) and cap.recommendation
    res = export_model_to_onnx(weights_path=tmp_path / "missing_weights.pt")
    assert res["status"] == "blocked_missing_artifacts"
    assert res["available"] is False


def test_scientific_evaluation_metrics_and_synthetic_pipeline(synthetic_static, tmp_path):
    # Datos sintéticos en disco temporal para verificar todo el script científico sin tocar train.npz real.
    start = datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc)
    n_total = 48
    times = np.array([(start + timedelta(hours=i)).strftime("%Y%m%d%H") for i in range(n_total)])
    x = np.zeros((n_total, 17, 13, 4), dtype=np.float32)
    x[..., 0] = 70.0
    x[..., 1] = 277.0  # ~3.85 C
    x[..., 2] = 2.0
    x[..., 3] = 1.0

    y = np.zeros((n_total, 70, 35, 4), dtype=np.float32)
    y[..., 0] = 72.0
    y[..., 1] = 276.5  # ~3.35 C (< 5 C)
    y[..., 2] = 2.5
    y[..., 3] = 1.5

    train_npz = tmp_path / "synth_train.npz"
    static_npz = tmp_path / "synth_static.npz"
    np.savez(train_npz, X=x, Y=y, times=times)
    np.savez(static_npz, **synthetic_static)

    gfs_interp = bilinear_gfs_to_wrf(x[:4], synthetic_static)
    assert gfs_interp.shape == (4, 70, 35, 4)

    err = compute_error_metrics(gfs_interp, y[:4])
    assert err["rmse_by_var"]["T"] == pytest.approx(0.5, abs=1e-4)
    cold = compute_cold_detection_metrics(gfs_interp[..., 1], y[:4, ..., 1])
    thr_5 = [c for c in cold if c["threshold_c"] == 5.0][0]
    assert thr_5["f1"] == 1.0

    out_dir = tmp_path / "reports"
    report = run_scientific_evaluation(
        train_npz=train_npz,
        static_npz=static_npz,
        out_dir=out_dir,
        val_start="2024060212",
        embargo_hours=6,
        weights_path=tmp_path / "missing_weights.pt",
    )
    assert report["klawpe_status"]["available"] is False
    assert len(report["figures"]) == 4
    assert (out_dir / "scientific_validation_report.json").is_file()
    assert (out_dir / "comparacion_espacial_snapshot.json").is_file()
