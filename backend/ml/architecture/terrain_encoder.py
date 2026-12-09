"""Extracción de atributos topográficos y encoder de relieve (DEM + pendiente + aspecto)."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def _grid_spacing_meters(
    dem: np.ndarray,
    wrf_lats: np.ndarray | None,
    wrf_lons: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcula pasos aproximados (dy, dx) en metros para derivadas topográficas."""
    rows, cols = dem.shape
    if wrf_lats is None or wrf_lons is None:
        # Paso nominal de la grilla WRF oficial (~3 km) si no se pasan coordenadas explícitas.
        return np.full(rows, 3000.0, dtype=np.float32), np.full((rows, cols), 3000.0, dtype=np.float32)

    lats = np.asarray(wrf_lats, dtype=np.float64)
    lons = np.asarray(wrf_lons, dtype=np.float64)
    if lats.shape != (rows,) or lons.shape != (cols,):
        raise ValueError(
            f"wrf_lats/wrf_lons incompatibles con DEM {dem.shape}: {lats.shape}, {lons.shape}"
        )
    dlat = np.gradient(lats)
    dlon = np.gradient(lons)
    dy = np.maximum(np.abs(dlat) * 111_320.0, 1.0)
    cos_lat = np.maximum(np.cos(np.deg2rad(lats)), 0.1)
    dx = np.maximum(np.abs(dlon)[None, :] * 111_320.0 * cos_lat[:, None], 1.0)
    return dy.astype(np.float32), dx.astype(np.float32)


def compute_terrain_features(
    dem: np.ndarray,
    wrf_lats: np.ndarray | None = None,
    wrf_lons: np.ndarray | None = None,
) -> np.ndarray:
    """Construye 4 canales topográficos (4, H, W): [dem_z, slope_mag, sin_aspect, cos_aspect]."""
    dem_arr = np.asarray(dem, dtype=np.float32)
    if dem_arr.ndim != 2 or not np.isfinite(dem_arr).all():
        raise ValueError("DEM inválido: debe ser matriz 2D con valores finitos")

    dem_std = float(dem_arr.std())
    dem_norm = (dem_arr - float(dem_arr.mean())) / dem_std if dem_std > 0 else np.zeros_like(dem_arr)

    dy_vec, dx_mat = _grid_spacing_meters(dem_arr, wrf_lats, wrf_lons)
    dz_dy, dz_dx = np.gradient(dem_arr)
    dz_dy = dz_dy / dy_vec[:, None]
    dz_dx = dz_dx / dx_mat

    slope = np.hypot(dz_dx, dz_dy).astype(np.float32)
    slope_std = float(slope.std())
    slope_norm = (slope - float(slope.mean())) / slope_std if slope_std > 0 else np.zeros_like(slope)

    aspect_rad = np.arctan2(-dz_dx, dz_dy).astype(np.float32)
    flat_mask = slope < 1e-7
    sin_aspect = np.where(flat_mask, 0.0, np.sin(aspect_rad)).astype(np.float32)
    cos_aspect = np.where(flat_mask, 0.0, np.cos(aspect_rad)).astype(np.float32)

    return np.stack([dem_norm.astype(np.float32), slope_norm.astype(np.float32), sin_aspect, cos_aspect], axis=0)


class TerrainEncoder(nn.Module):
    """Rama convolucional para mapa topográfico de alta resolución (B, C_t, H_wrf, W_wrf)."""

    def __init__(self, in_channels: int = 4, out_channels: int = 32) -> None:
        super().__init__()
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError("in_channels y out_channels deben ser positivos")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GELU(),
        )

    def forward(self, terrain: torch.Tensor) -> torch.Tensor:
        if terrain.ndim != 4 or terrain.shape[1] != self.in_channels:
            raise ValueError(
                f"Se esperaba terrain (B, {self.in_channels}, H, W), recibido {tuple(terrain.shape)}"
            )
        return self.net(terrain)
