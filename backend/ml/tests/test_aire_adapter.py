"""Pruebas indispensables de seguridad, contexto temporal y contrato del adaptador AIRE."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import pickle
import zipfile

import numpy as np
import pytest

from ml.architecture.aire_downscaler import audit_aire_checkpoint_pickle
from ml.inference import ConvLSTMInferenceService
from ml.inference.aire_adapter import validate_aire_temporal_context
from ml.tests.conftest import make_synthetic_gfs_grid


def _evil_pickle_payload() -> bytes:
    class _Probe:
        def __reduce__(self):
            return (os.system, ("echo blocked",))

    return pickle.dumps(_Probe())


def test_aire_pickle_audit_rejects_untrusted_globals(tmp_path):
    fake_pt = tmp_path / "unsafe.pt"
    with zipfile.ZipFile(fake_pt, "w") as zf:
        zf.writestr("archive/data.pkl", _evil_pickle_payload())

    with pytest.raises(ValueError, match="no permitidos"):
        audit_aire_checkpoint_pickle(fake_pt)


def test_aire_temporal_context_enforces_00_utc_continuity_and_5h_need_seq():
    start = datetime(2026, 12, 9, 0, 0, tzinfo=timezone.utc)
    times_ok = [(start + timedelta(hours=i)).strftime("%Y%m%d%H") for i in range(77)]

    # 72h Lima (desde 05:00 UTC) con inicio a las 00:00 UTC: válido para need_seq=False y need_seq=True.
    stamps, sel = validate_aire_temporal_context(
        times_ok,
        past_hours=5,
        need_seq=True,
        target_indices=list(range(5, 77)),
    )
    assert len(stamps) == 77
    assert len(sel) == 72

    # Si falta 00:00 UTC del primer día (inicia 02:00 UTC), debe rechazarse aunque cubra >=2h previas.
    with pytest.raises(ValueError, match="00:00 UTC"):
        validate_aire_temporal_context(
            times_ok[2:],
            past_hours=2,
            need_seq=False,
            target_indices=list(range(3, len(times_ok[2:]))),
        )

    # Si need_seq=True y target es 03:00 UTC (solo 3h previas aunque exista 00:00 UTC), exige 5h.
    with pytest.raises(ValueError, match="5 h"):
        validate_aire_temporal_context(
            times_ok,
            past_hours=5,
            need_seq=True,
            target_indices=[3, 4, 5],
        )

    # Cualquier hueco horario intermedio se rechaza.
    times_gap = times_ok[:10] + times_ok[11:]
    with pytest.raises(ValueError, match="continua"):
        validate_aire_temporal_context(
            times_gap,
            past_hours=5,
            need_seq=False,
        )


def test_aire_real_checkpoint_service_contract_and_regional_cache():
    ckpt = Path(__file__).resolve().parents[1] / "model" / "modelo_aire.pt"
    if not ckpt.is_file():
        pytest.skip("modelo_aire.pt no presente en el entorno de pruebas")

    svc = ConvLSTMInferenceService(raise_on_error=True)
    assert svc.available is True
    assert svc.adapter_name == "aire"
    assert svc.past_hours == 5
    assert svc.provenance["weights_sha256"] == "845dd5c6a78cf3b41494926b59f659c2d6978ac4023e9c8aa38a05b21c4e38cb"
    assert svc.provenance["n_modelos"] == 12
    assert svc.provenance["leaderboard_referencia"] == pytest.approx(0.4967)
    assert svc.static is not None

    # 00:00 UTC hasta 04:00 UTC del día +3 = 77 h -> 72 h Lima (05:00 UTC .. +71 h).
    grid = make_synthetic_gfs_grid(
        svc.static,
        n_hours=77,
        start_utc=datetime(2026, 12, 9, 0, 0, tzinfo=timezone.utc),
        forecast_start_utc=datetime(2026, 12, 9, 5, 0, tzinfo=timezone.utc),
        forecast_hours=72,
    )

    huaraz = svc.predict_days(grid, None, -9.5338, -77.5231, expected_days=3)
    willca = svc.predict_days(grid, None, -9.4905, -77.5075, expected_days=3)

    assert [len(d["local"]) for d in huaraz["days"]] == [24, 24, 24]
    assert huaraz["cache_hit"] is False
    assert willca["cache_hit"] is True
    assert willca["inference_ms"] == 0.0
    for day in huaraz["days"]:
        for pt in day["local"]:
            assert set(pt.keys()) == {"h", "t", "rh", "w"}
            assert np.isfinite(pt["t"]) and 0.0 <= pt["rh"] <= 100.0 and pt["w"] >= 0.0

    # Sin las 00:00 UTC del día inicial debe fallar explícitamente sin inventar media diaria.
    grid_missing_00 = dict(grid)
    grid_missing_00["times"] = grid["times"][1:]
    grid_missing_00["t"] = grid["t"][1:]
    grid_missing_00["rh"] = grid["rh"][1:]
    grid_missing_00["u"] = grid["u"][1:]
    grid_missing_00["v"] = grid["v"][1:]
    with pytest.raises(ValueError, match="past_hours|00:00 UTC|faltan"):
        svc.predict(grid_missing_00, None, -9.5338, -77.5231)
