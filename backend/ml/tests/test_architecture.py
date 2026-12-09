"""Pruebas unitarias de las arquitecturas ConvLSTM, TerrainEncoder y StarterNet."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from ml.architecture import (
    ConvLSTMCell,
    ConvLSTMStack,
    DownscalingConvLSTMModel,
    StarterNet,
    TerrainEncoder,
    compute_terrain_features,
)


def test_convlstm_cell_and_stack_support_arbitrary_spatial_and_temporal_shapes():
    cell = ConvLSTMCell(in_channels=4, hidden_channels=12, kernel_size=3)
    x = torch.randn(2, 4, 17, 13)
    h0, c0 = cell.init_state(2, (17, 13), device=x.device, dtype=x.dtype)
    h1, c1 = cell(x, h0, c0)
    assert h1.shape == (2, 12, 17, 13)
    assert c1.shape == (2, 12, 17, 13)

    stack = ConvLSTMStack(in_channels=6, hidden_channels=[8, 10], kernel_size=3)
    for seq_len in (1, 3, 6, 12):
        seq = torch.randn(2, seq_len, 6, 17, 13)
        last, states = stack(seq, return_sequences=False)
        assert last.shape == (2, 10, 17, 13)
        assert len(states) == 2
        all_steps, _ = stack(seq, return_sequences=True)
        assert all_steps.shape == (2, seq_len, 10, 17, 13)


def test_terrain_encoder_and_features(synthetic_static):
    feats = compute_terrain_features(
        synthetic_static["dem"],
        wrf_lats=synthetic_static["wrf_lats"],
        wrf_lons=synthetic_static["wrf_lons"],
    )
    assert feats.shape == (4, 70, 35)
    assert np.isfinite(feats).all()

    enc = TerrainEncoder(in_channels=4, out_channels=16)
    out = enc(torch.from_numpy(feats).unsqueeze(0))
    assert out.shape == (1, 16, 70, 35)


def test_downscaling_convlstm_model_17x13_to_70x35_and_terrain_toggle(synthetic_static):
    model = DownscalingConvLSTMModel(
        hidden_channels=8,
        num_layers=2,
        use_time_features=True,
        use_terrain=True,
        terrain_out_channels=6,
        gfs_lats=synthetic_static["gfs_lats"],
        gfs_lons=synthetic_static["gfs_lons"],
        wrf_lats=synthetic_static["wrf_lats"],
        wrf_lons=synthetic_static["wrf_lons"],
    )
    terrain = torch.from_numpy(
        compute_terrain_features(
            synthetic_static["dem"],
            wrf_lats=synthetic_static["wrf_lats"],
            wrf_lons=synthetic_static["wrf_lons"],
        )
    ).unsqueeze(0)

    # Distintas longitudes de secuencia T=3 y T=7 deben funcionar sin hardcodeo de 24h.
    for seq_len in (3, 7):
        x = torch.randn(2, seq_len, 17, 13, 4)
        hours = torch.tensor([5.0, 18.0])
        y = model(x, hours_utc=hours, terrain=terrain)
        assert y.shape == (2, 70, 35, 4)
        assert torch.isfinite(y).all()

    with pytest.raises(ValueError, match="hours_utc"):
        model(torch.randn(1, 3, 17, 13, 4), hours_utc=None, terrain=terrain)

    with pytest.raises(ValueError, match="terrain=None"):
        model(torch.randn(1, 3, 17, 13, 4), hours_utc=torch.tensor([12.0]), terrain=None)

    no_terrain_model = DownscalingConvLSTMModel(
        hidden_channels=8,
        num_layers=1,
        use_time_features=False,
        use_terrain=False,
    )
    y_no_terrain = no_terrain_model(torch.randn(2, 5, 4, 17, 13), terrain=None)
    assert y_no_terrain.shape == (2, 70, 35, 4)


def test_starter_net_reference_remains_isolated_and_valid(synthetic_static):
    net = StarterNet(synthetic_static, w=8)
    x = torch.randn(2, 3, 17, 13, 4)
    h = torch.tensor([0.0, 15.0])
    out = net(x, h)
    assert out.shape == (2, 70, 35, 4)

    with pytest.raises(ValueError, match="Starter Net requiere"):
        net(torch.randn(2, 6, 17, 13, 4), h)
