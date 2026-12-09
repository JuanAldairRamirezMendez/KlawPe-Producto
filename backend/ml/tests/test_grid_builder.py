"""Pruebas unitarias de grid_builder, validación temporal, orientaciones, unidades y point_extractor."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from ml.inference import (
    build_physical_gfs_tensor,
    build_temporal_windows,
    build_terrain_tensor,
    extract_point_series,
    group_rows_by_lima_day,
    load_static,
    to_p2_hour_points,
)
from ml.tests.conftest import make_synthetic_gfs_grid


def test_gfs_grid_canonicalizes_reversed_axes_and_converts_celsius_to_kelvin(synthetic_static):
    grid_canon = make_synthetic_gfs_grid(synthetic_static, n_hours=6, forecast_start_utc=None, forecast_hours=None)
    grid_flipped = make_synthetic_gfs_grid(
        synthetic_static,
        n_hours=6,
        forecast_start_utc=None,
        forecast_hours=None,
        flip_lat=True,
        flip_lng=True,
    )

    built_canon = build_physical_gfs_tensor(grid_canon, static=synthetic_static)
    built_flipped = build_physical_gfs_tensor(grid_flipped, static=synthetic_static)

    np.testing.assert_allclose(built_flipped.lat, built_canon.lat)
    np.testing.assert_allclose(built_flipped.lng, built_canon.lng)
    np.testing.assert_allclose(built_flipped.x, built_canon.x, atol=1e-5)
    # Fila 0 = Norte (lat -7.25) -> t_base=10 C => 283.15 K en esquina [0, 0]
    assert built_canon.x[0, 0, 0, 0] == pytest.approx(72.0)
    assert built_canon.x[0, 0, 0, 1] == pytest.approx(283.15, abs=1e-4)
    assert built_canon.x[0, 0, 0, 2] == pytest.approx(3.0)
    assert built_canon.x[0, 0, 0, 3] == pytest.approx(4.0)


def test_gfs_grid_rejects_missing_timestamps_naive_iso_bad_units_and_bounds(synthetic_static):
    grid = make_synthetic_gfs_grid(synthetic_static, n_hours=4, forecast_start_utc=None, forecast_hours=None)
    del grid["times"]
    with pytest.raises(ValueError, match="timestamps explícitos"):
        build_physical_gfs_tensor(grid)

    naive_grid = make_synthetic_gfs_grid(synthetic_static, n_hours=2, forecast_start_utc=None, forecast_hours=None)
    naive_grid["times"] = ["2026-12-07T00:00", "2026-12-07T01:00"]
    with pytest.raises(ValueError, match="Zona horaria explícita"):
        build_physical_gfs_tensor(naive_grid)

    kelvin_without_flag = make_synthetic_gfs_grid(synthetic_static, n_hours=2, forecast_start_utc=None, forecast_hours=None)
    kelvin_without_flag["t"] = np.full((2, 17, 13), 285.0, dtype=np.float32)
    with pytest.raises(ValueError, match="Temperatura fuera de rango"):
        build_physical_gfs_tensor(kelvin_without_flag)

    bad_bounds = make_synthetic_gfs_grid(synthetic_static, n_hours=2, forecast_start_utc=None, forecast_hours=None)
    bad_bounds["bounds"]["lat_max"] = -1.0
    with pytest.raises(ValueError, match="Inconsistencia en bounds"):
        build_physical_gfs_tensor(bad_bounds)


def test_temporal_windows_strict_handles_gaps_and_three_day_context(synthetic_static):
    # Hueco entre 01 y 03: con past_hours=2 solo 05 tiene [03, 04, 05] continuo.
    x = np.zeros((5, 17, 13, 4), dtype=np.float32)
    x[..., 0] = 75.0
    x[..., 1] = 280.0 + np.arange(5, dtype=np.float32)[:, None, None]
    times = ["2026120600", "2026120601", "2026120603", "2026120604", "2026120605"]

    w, ts = build_temporal_windows(x, times, past_hours=2, strict=True)
    assert ts.tolist() == ["2026120605"]
    assert w[0, :, 0, 0, 1].tolist() == [282.0, 283.0, 284.0]

    with pytest.raises(ValueError, match="strict=False está deshabilitado"):
        build_temporal_windows(x, times, past_hours=2, strict=False)

    # 3 días completos (72 h) requieren 2 h previas de contexto si past_hours=2.
    grid_74 = make_synthetic_gfs_grid(synthetic_static, n_hours=74)
    built_74 = build_physical_gfs_tensor(grid_74, static=synthetic_static)
    w_72, ts_72 = build_temporal_windows(
        built_74.x,
        built_74.times,
        past_hours=2,
        target_start_utc=built_74.target_start_utc,
        target_hours=built_74.target_hours,
    )
    assert w_72.shape == (72, 3, 17, 13, 4)
    assert ts_72[0] == "2026120705"  # 00:00 Lima del día 0

    # Si hay un hueco justo antes de target_start_utc, NO debe desplazar las 72h hacia adelante silenciosamente.
    grid_76 = make_synthetic_gfs_grid(synthetic_static, n_hours=76)
    built_76 = build_physical_gfs_tensor(grid_76, static=synthetic_static)
    idx_gap_pre = [i for i in range(len(built_76.times)) if i != 0]
    with pytest.raises(ValueError, match="Horizonte objetivo incompleto"):
        build_temporal_windows(
            built_76.x[idx_gap_pre],
            built_76.times[idx_gap_pre],
            past_hours=2,
            target_start_utc=built_76.target_start_utc,
            target_hours=built_76.target_hours,
        )


def test_terrain_tensor_reorients_descending_wrf_lats(synthetic_static):
    dem = synthetic_static["dem"]
    t_normal = build_terrain_tensor(
        {
            "dem": dem,
            "wrf_lats": synthetic_static["wrf_lats"],
            "wrf_lons": synthetic_static["wrf_lons"],
        }
    )
    t_flipped = build_terrain_tensor(
        {
            "dem": dem[::-1, :].copy(),
            "wrf_lats": synthetic_static["wrf_lats"][::-1].copy(),
            "wrf_lons": synthetic_static["wrf_lons"],
        }
    )
    np.testing.assert_allclose(t_flipped, t_normal, atol=1e-5)
    assert build_terrain_tensor(None, static=None) is None


def test_point_extractor_units_lima_hours_modes_and_static_validation(synthetic_static, tmp_path):
    static_path = tmp_path / "static_synth.npz"
    np.savez(static_path, **synthetic_static)
    loaded = load_static(static_path)
    assert loaded["dem"].shape == (70, 35)

    # 3 días completos desde 2026-12-07 05:00 UTC (= 2026-12-07 00:00-05:00 Lima).
    start = datetime(2026, 12, 7, 5, 0, tzinfo=timezone.utc)
    from datetime import timedelta

    times = [(start + timedelta(hours=i)).strftime("%Y%m%d%H") for i in range(72)]
    y = np.zeros((72, 70, 35, 4), dtype=np.float32)
    y[..., 0] = 65.0     # RH %
    y[..., 1] = 284.35   # 11.2 °C
    y[..., 2] = 3.0      # U m/s
    y[..., 3] = 4.0      # V m/s -> |V|=5 m/s -> 18.0 km/h

    cell_near, rows_near = extract_point_series(
        y,
        times,
        synthetic_static["wrf_lats"],
        synthetic_static["wrf_lons"],
        -9.5338,
        -77.5231,
        dem=synthetic_static["dem"],
        mode="nearest",
    )
    assert cell_near["mode"] == "nearest"
    assert len(rows_near) == 72
    assert rows_near[0]["h"] == 0
    assert rows_near[0]["t"] == pytest.approx(11.2, abs=1e-4)
    assert rows_near[0]["rh"] == pytest.approx(65.0)
    assert rows_near[0]["w"] == pytest.approx(18.0, abs=1e-4)

    days = group_rows_by_lima_day(rows_near, expected_days=3)
    assert [len(d["local"]) for d in days] == [24, 24, 24]
    assert days[0]["date"] == "2026-12-07"
    assert days[2]["date"] == "2026-12-09"

    p2_flat = to_p2_hour_points(rows_near)
    assert set(p2_flat[0].keys()) == {"h", "t", "rh", "w"}

    # Modo bilinear entre celdas adyacentes
    y_grad = y.copy()
    y_grad[:, :, :, 1] = 280.0 + np.arange(70, dtype=np.float32)[None, :, None]
    mid_lat = float((synthetic_static["wrf_lats"][10] + synthetic_static["wrf_lats"][11]) / 2.0)
    mid_lon = float((synthetic_static["wrf_lons"][5] + synthetic_static["wrf_lons"][6]) / 2.0)
    cell_bi, rows_bi = extract_point_series(
        y_grad[:2],
        times[:2],
        synthetic_static["wrf_lats"],
        synthetic_static["wrf_lons"],
        mid_lat,
        mid_lon,
        dem=synthetic_static["dem"],
        mode="bilinear",
    )
    assert cell_bi["mode"] == "bilinear"
    assert rows_bi[0]["t"] == pytest.approx(290.5 - 273.15, abs=1e-3)

    with pytest.raises(ValueError, match="fuera de la cobertura"):
        extract_point_series(
            y,
            times,
            synthetic_static["wrf_lats"],
            synthetic_static["wrf_lons"],
            -12.0,
            -77.0,
        )
