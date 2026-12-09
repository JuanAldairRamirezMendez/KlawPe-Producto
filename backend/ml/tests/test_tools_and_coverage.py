"""Pruebas de herramientas de recepción, auditoría, cobertura 3 días, portabilidad y estados P2."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from ml.architecture import DownscalingConvLSTMModel, StarterNet
from ml.inference import ConvLSTMInferenceService, extract_point_series
from ml.model import ModelConfig
from ml.tests.conftest import make_synthetic_gfs_grid
from ml.tools.audit_notebook import audit_notebook, format_notebook_audit
from ml.tools.export_handoff import export_handoff_bundle, generate_notebook_export_snippet
from ml.tools.inspect_checkpoint import format_inspection_report, inspect_checkpoint
from ml.validation.scientific_eval import run_scientific_evaluation


def test_import_from_backend_root_matches_plan_contract(tmp_path):
    """Verifica el import oficial exigido a P2 ejecutando directamente desde backend/."""
    backend_root = Path(__file__).resolve().parents[2]
    assert backend_root.name == "backend"
    has_aire = (backend_root / "ml" / "model" / "modelo_aire.pt").is_file()
    missing_pt = tmp_path / "missing.pt"
    code = (
        "from ml.inference.service import ConvLSTMInferenceService; "
        f"s = ConvLSTMInferenceService(); assert s.available is {has_aire!r}; "
        f"m = ConvLSTMInferenceService(weights_path={str(missing_pt)!r}); "
        "assert m.available is False; assert isinstance(m.health()['unavailable_reason'], str); "
        "print('BACKEND_IMPORT_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(backend_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "BACKEND_IMPORT_OK" in proc.stdout


def test_import_and_default_init_from_arbitrary_cwd_without_personal_paths(tmp_path):
    """Verifica portabilidad desde otro directorio de trabajo sin rutas absolutas personales."""
    backend_root = Path(__file__).resolve().parents[2]
    has_aire = (backend_root / "ml" / "model" / "modelo_aire.pt").is_file()
    missing_pt = tmp_path / "missing.pt"
    code = (
        f"import sys; sys.path.insert(0, {str(backend_root)!r}); "
        "from ml.inference.service import ConvLSTMInferenceService; "
        f"s = ConvLSTMInferenceService(); assert s.available is {has_aire!r}; "
        f"m = ConvLSTMInferenceService(weights_path={str(missing_pt)!r}); "
        "assert m.available is False; assert isinstance(m.health()['unavailable_reason'], str); "
        "print('PORTABLE_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "PORTABLE_OK" in proc.stdout


def test_inspect_checkpoint_direct_structured_and_mismatch(synthetic_static, tmp_path):
    # 1) Direct state_dict compatible con StarterNet
    starter = StarterNet(synthetic_static, w=4).eval()
    starter_pt = tmp_path / "starter_direct.pt"
    torch.save(starter.state_dict(), starter_pt)

    rep_starter = inspect_checkpoint(starter_pt)
    assert rep_starter["safe_weights_only"] is True
    assert rep_starter["format"] == "direct_state_dict"
    assert len(rep_starter["sha256"]) == 64
    assert rep_starter["total_params"] == sum(p.numel() for p in starter.state_dict().values())
    assert rep_starter["compatibility"]["starter_net"]["compatible_strict"] is True
    assert rep_starter["compatibility"]["convlstm_from_config"]["compatible_strict"] is False
    assert "StarterNet" not in format_inspection_report(rep_starter) or "starter_net: compatible=True" in format_inspection_report(rep_starter)

    # 2) Structured checkpoint compatible con DownscalingConvLSTMModel
    conv = DownscalingConvLSTMModel(
        hidden_channels=6,
        num_layers=1,
        use_time_features=True,
        use_terrain=True,
        terrain_out_channels=4,
    ).eval()
    struct_pt = tmp_path / "convlstm_structured.pt"
    torch.save({"epoch": 12, "best_score": 0.51, "state_dict": conv.state_dict()}, struct_pt)

    rep_conv = inspect_checkpoint(struct_pt)
    assert rep_conv["safe_weights_only"] is True
    assert rep_conv["format"] == "structured_checkpoint"
    assert rep_conv["metadata"]["epoch"] == 12
    assert rep_conv["compatibility"]["convlstm_inferred"]["compatible_strict"] is True
    assert rep_conv["compatibility"]["convlstm_inferred"]["inferred_params"]["hidden_channels"] == 6


def test_audit_notebook_static_without_executing_cells(tmp_path):
    nb_path = tmp_path / "sample_train.ipynb"
    nb = {
        "cells": [
            {"cell_type": "markdown", "source": ["# Modelo de prueba\n"]},
            {
                "cell_type": "code",
                "source": [
                    "import torch, torch.nn as nn\n",
                    "raise RuntimeError('SI SE EJECUTA FALLA')\n",
                    "VARS = ['RH', 'T', 'U', 'V']\n",
                    "val = ttr >= '2024061600'\n",
                    "def climatology(Y, t):\n",
                    "    return np.stack([Y[h == k].mean(0) for k in range(24)])\n",
                    "mu_x = Xtr.mean((0, 1, 2)); sd_x = Xtr.std((0, 1, 2))\n",
                    "clim_all = climatology(Ytr, ttr); anom_sd = (Ytr - clim_all).std((0, 1, 2))\n",
                    "class CustomUNet(nn.Module):\n",
                    "    def __init__(self):\n",
                    "        super().__init__()\n",
                    "        self.conv = nn.Conv2d(14, 32, 3, padding=1)\n",
                    "    def forward(self, x):\n",
                    "        return self.conv(x)\n",
                    "def predict(model, W, t):\n",
                    "    model.eval()\n",
                    "    with torch.no_grad():\n",
                    "        return torch.zeros((len(W), 70, 35, 4))\n",
                    "seeds = [0, 1, 2]\n",
                ],
            },
        ],
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    nb_path.write_text(json.dumps(nb), encoding="utf-8")

    audit = audit_notebook(nb_path)
    assert audit["executed_during_audit"] is False
    assert audit["input_variables_detected"] == ["RH", "T", "U", "V"]
    assert audit["temporal_cutoffs_detected"] == ["2024061600"]
    assert audit["architectures"][0]["class_name"] == "CustomUNet"
    assert "nn.Conv2d" in audit["architectures"][0]["layer_primitives"]
    assert isinstance(audit["climatology"], list) and audit["climatology"]
    assert isinstance(audit["normalization_and_denormalization"], list) and audit["normalization_and_denormalization"]
    assert isinstance(audit["seeds_and_ensemble_signals"], list) and audit["seeds_and_ensemble_signals"]
    assert "CustomUNet" in format_notebook_audit(audit)


def test_export_handoff_bundle_and_rejects_missing_stats(synthetic_static, tmp_path):
    net = StarterNet(synthetic_static, w=4).eval()
    with pytest.raises(ValueError, match="normalization"):
        export_handoff_bundle(tmp_path / "bad", model=net, normalization=None)

    clim = np.broadcast_to(np.array([70.0, 285.0, 0.0, 0.0], np.float32), (24, 70, 35, 4)).copy()
    ref_y = np.zeros((2, 70, 35, 4), dtype=np.float32)
    ref_t = np.array(["2024070200", "2024070201"])
    manifest = export_handoff_bundle(
        tmp_path / "export",
        model=net,
        normalization={
            "mu_x": np.array([70.0, 285.0, 0.0, 0.0], np.float32),
            "sd_x": np.array([10.0, 5.0, 2.0, 2.0], np.float32),
            "clim_all": clim,
            "anom_sd": np.array([5.0, 3.0, 1.5, 1.5], np.float32),
        },
        ref_predictions=ref_y,
        ref_times=ref_t,
    )
    assert (tmp_path / "export" / "modelo.pt").is_file()
    assert (tmp_path / "export" / "normalization.npz").is_file()
    assert (tmp_path / "export" / "reference_predictions.npz").is_file()
    assert len(manifest["weights"]["sha256"]) == 64
    assert "export_handoff_bundle" in generate_notebook_export_snippet("anomaly")


def test_three_day_elapsed_vs_forecast_classification(synthetic_static):
    start_utc = datetime(2026, 12, 8, 5, 0, tzinfo=timezone.utc)  # 00:00 Lima del 2026-12-08
    times = [(start_utc + timedelta(hours=i)).strftime("%Y%m%d%H") for i in range(72)]
    y = np.full((72, 70, 35, 4), 285.0, dtype=np.float32)
    y[..., 0] = 70.0
    y[..., 2] = 2.0
    y[..., 3] = 1.0

    # Simulamos reloj actual a las 03:00 Lima (08:00 UTC): las primeras 3 horas ya transcurrieron.
    ref_utc = datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc)
    _, rows = extract_point_series(
        y,
        times,
        synthetic_static["wrf_lats"],
        synthetic_static["wrf_lons"],
        -9.5338,
        -77.5231,
        dem=synthetic_static["dem"],
        reference_utc=ref_utc,
    )
    assert sum(1 for r in rows if r["horizon_kind"] == "elapsed") == 3
    assert sum(1 for r in rows if r["horizon_kind"] == "forecast") == 69


def test_p2_status_distinction_ml_fallback_cache_demo(synthetic_static, tmp_path):
    """Verifica distinción explícita entre estados 'ml', 'fallback', 'cache' y 'demo' (datos sintéticos)."""
    def resolve_p2_status(*, cache_hit: bool, svc: ConvLSTMInferenceService, gfs_grid: dict | None) -> str:
        if cache_hit:
            return "cache"
        if gfs_grid is None:
            return "demo"
        if svc.available:
            try:
                svc.predict(gfs_grid, None, -9.5338, -77.5231)
                return "ml"
            except Exception:
                return "fallback"
        return "fallback"

    grid = make_synthetic_gfs_grid(synthetic_static, n_hours=74)

    svc_unavail = ConvLSTMInferenceService()
    assert resolve_p2_status(cache_hit=False, svc=svc_unavail, gfs_grid=grid) == "fallback"
    assert resolve_p2_status(cache_hit=True, svc=svc_unavail, gfs_grid=grid) == "cache"
    assert resolve_p2_status(cache_hit=False, svc=svc_unavail, gfs_grid=None) == "demo"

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
    w = tmp_path / "m.pt"
    torch.save(model.state_dict(), w)
    n = tmp_path / "n.npz"
    np.savez(
        n,
        mu_x=np.array([70.0, 285.0, 0.0, 0.0], np.float32),
        sd_x=np.array([15.0, 8.0, 3.0, 3.0], np.float32),
        mu_y=np.array([70.0, 285.0, 0.0, 0.0], np.float32),
        sd_y=np.array([10.0, 5.0, 2.0, 2.0], np.float32),
    )
    cfg = ModelConfig(
        model_version="status-test",
        adapter="convlstm",
        weights_path=w,
        normalization_path=n,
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
    svc_ok = ConvLSTMInferenceService(config=cfg, static=synthetic_static, raise_on_error=True)
    assert resolve_p2_status(cache_hit=False, svc=svc_ok, gfs_grid=grid) == "ml"

    # Coordenada fuera de dominio debe lanzar ValueError explícito (HTTP 422 en P2)
    with pytest.raises(ValueError, match="fuera de la cobertura"):
        svc_ok.predict(grid, None, -15.0, -77.5)


def test_scientific_eval_generates_jury_figures_and_reusable_json_csv(synthetic_static, tmp_path):
    """Verifica generación completa con checkpoint sintético etiquetado (solo test de pipeline)."""
    start = datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc)
    n_total = 48
    times = np.array([(start + timedelta(hours=i)).strftime("%Y%m%d%H") for i in range(n_total)])
    x = np.full((n_total, 17, 13, 4), 70.0, dtype=np.float32)
    x[..., 1] = 278.0
    x[..., 2] = 2.0
    x[..., 3] = 1.0
    y = np.full((n_total, 70, 35, 4), 72.0, dtype=np.float32)
    y[..., 1] = 277.0
    y[..., 2] = 2.5
    y[..., 3] = 1.5

    train_npz = tmp_path / "train_synth.npz"
    static_npz = tmp_path / "static_synth.npz"
    np.savez(train_npz, X=x, Y=y, times=times)
    np.savez(static_npz, **synthetic_static)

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
    w = tmp_path / "jury_synth.pt"
    torch.save(model.state_dict(), w)
    n = tmp_path / "jury_norm.npz"
    np.savez(
        n,
        mu_x=np.array([70.0, 280.0, 0.0, 0.0], np.float32),
        sd_x=np.array([15.0, 8.0, 3.0, 3.0], np.float32),
        mu_y=np.array([72.0, 277.0, 2.5, 1.5], np.float32),
        sd_y=np.array([5.0, 2.0, 1.0, 1.0], np.float32),
    )

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                'model_version: "synth-jury-pipeline"',
                'adapter: "convlstm"',
                f'weights_path: "{w.name}"',
                "artifacts:",
                f'  weights_path: "{w.name}"',
                f'  normalization_path: "{n.name}"',
                "grid:",
                "  past_hours: 2",
                "model_params:",
                "  hidden_channels: 4",
                "  num_layers: 1",
                "  use_time_features: true",
                "  use_terrain: true",
                "  terrain_out_channels: 4",
                '  prediction_mode: "direct"',
            ]
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "jury_reports"
    report = run_scientific_evaluation(
        train_npz=train_npz,
        static_npz=static_npz,
        out_dir=out_dir,
        val_start="2024060212",
        embargo_hours=6,
        config_path=cfg_path,
        weights_path=w,
        norm_path=n,
    )
    assert report["klawpe_status"]["available"] is True
    assert "klawpe" in report["metrics"]
    assert len(report["figures"]) == 4
    assert (out_dir / "diferencia_temperatura_3km.png").is_file()
    assert (out_dir / "comparacion_series_dos_obras.png").is_file()
    assert (out_dir / "comparacion_dos_obras.json").is_file()
    assert (out_dir / "comparacion_dos_obras.csv").is_file()
    assert (out_dir / "comparacion_espacial_snapshot.json").is_file()
