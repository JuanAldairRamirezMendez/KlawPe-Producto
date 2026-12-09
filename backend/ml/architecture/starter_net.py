"""Arquitectura de referencia provisional del starter oficial de Kaggle.

Se mantiene explícitamente separada de DownscalingConvLSTMModel para evitar asumir que
el modelo definitivo comparte exactamente esta topología.
Referencia: starter_notebook.ipynb oficial de Kaggle (Net w=64).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .convlstm_model import build_coordinate_sampling_grid


class Net(nn.Module):
    """CNN base oficial con grid_sample (17x13 -> 70x35), DEM normalizado y mapa estático."""

    def __init__(self, static: dict[str, np.ndarray], w: int = 64) -> None:
        super().__init__()
        grid = build_coordinate_sampling_grid(
            static["gfs_lats"],
            static["gfs_lons"],
            static["wrf_lats"],
            static["wrf_lons"],
        )
        self.register_buffer("grid", grid, persistent=False)

        dem = np.asarray(static["dem"], dtype=np.float32)
        dem_std = float(dem.std())
        if dem_std <= 0:
            raise ValueError("DEM inválido: desviación estándar debe ser positiva")
        self.register_buffer(
            "dem",
            torch.tensor((dem - dem.mean()) / dem_std, dtype=torch.float32)[None, None],
            persistent=False,
        )
        self.enc = nn.Sequential(
            nn.Conv2d(14, w, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(w, w, 3, padding=1),
            nn.GELU(),
        )
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.dec = nn.Sequential(
            nn.Conv2d(w + 9, w, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(w, w, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(w, 4, 1),
        )

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, 17, 13, 4) normalizado; h: (B,) hora UTC [0..23]."""
        if x.ndim != 5 or x.shape[1:] != (3, 17, 13, 4):
            raise ValueError(f"Starter Net requiere (B, 3, 17, 13, 4), recibido {tuple(x.shape)}")
        b = x.shape[0]
        x_flat = x.permute(0, 1, 4, 2, 3).reshape(b, 12, 17, 13)
        ang = 2.0 * np.pi * h / 24.0
        hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None].expand(b, 2, 17, 13)
        feat = self.enc(torch.cat([x_flat, hh], 1))
        feat = F.grid_sample(feat, self.grid.expand(b, -1, -1, -1), align_corners=True)
        feat = torch.cat([feat, self.dem.expand(b, -1, -1, -1), self.static.expand(b, -1, -1, -1)], 1)
        return self.dec(feat).permute(0, 2, 3, 1)
