"""Arquitectura candidata ConvLSTM para downscaling GFS (17x13) -> WRF (70x35).

Esta arquitectura es parametrizable para distintos horizontes de contexto T y dimensiones
espaciales, evitando suposiciones fijas de 3x3 o 24h y permaneciendo separada del starter oficial.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .convlstm_cell import ConvLSTMStack
from .terrain_encoder import TerrainEncoder


def build_coordinate_sampling_grid(
    gfs_lats: np.ndarray,
    gfs_lons: np.ndarray,
    wrf_lats: np.ndarray,
    wrf_lons: np.ndarray,
) -> torch.Tensor:
    """Construye grilla normalizada [-1, 1] para F.grid_sample de GFS -> WRF.

    Respeta las orientaciones reales: GFS fila 0 = norte (lat descendente),
    WRF fila 0 = sur (lat ascendente), columna 0 = oeste en ambas.
    """
    lat_grid, lon_grid = np.meshgrid(wrf_lats, wrf_lons, indexing="ij")
    gy = (lat_grid - gfs_lats[0]) / (gfs_lats[-1] - gfs_lats[0]) * 2.0 - 1.0
    gx = (lon_grid - gfs_lons[0]) / (gfs_lons[-1] - gfs_lons[0]) * 2.0 - 1.0
    grid = np.stack([gx, gy], axis=-1)[None]  # (1, H_wrf, W_wrf, 2)
    return torch.tensor(grid, dtype=torch.float32)


class DownscalingConvLSTMModel(nn.Module):
    """Encoder espacio-temporal ConvLSTM sobre grilla GFS + proyección a grilla WRF + decoder con relieve."""

    def __init__(
        self,
        *,
        in_vars: int = 4,
        out_vars: int = 4,
        gfs_shape: tuple[int, int] = (17, 13),
        wrf_shape: tuple[int, int] = (70, 35),
        hidden_channels: int = 64,
        num_layers: int = 2,
        kernel_size: int = 3,
        use_time_features: bool = True,
        use_terrain: bool = True,
        terrain_in_channels: int = 4,
        terrain_out_channels: int = 32,
        gfs_lats: np.ndarray | None = None,
        gfs_lons: np.ndarray | None = None,
        wrf_lats: np.ndarray | None = None,
        wrf_lons: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.in_vars = in_vars
        self.out_vars = out_vars
        self.gfs_shape = tuple(gfs_shape)
        self.wrf_shape = tuple(wrf_shape)
        self.use_time_features = use_time_features
        self.use_terrain = use_terrain
        self.terrain_in_channels = terrain_in_channels

        seq_channels = in_vars + (2 if use_time_features else 0)
        self.encoder = ConvLSTMStack(
            in_channels=seq_channels,
            hidden_channels=[hidden_channels] * num_layers,
            kernel_size=kernel_size,
        )

        if all(arr is not None for arr in (gfs_lats, gfs_lons, wrf_lats, wrf_lons)):
            sample_grid = build_coordinate_sampling_grid(gfs_lats, gfs_lons, wrf_lats, wrf_lons)
        else:
            sample_grid = None
        self.register_buffer("sample_grid", sample_grid, persistent=False)

        dec_in_channels = hidden_channels
        if use_terrain:
            self.terrain_encoder = TerrainEncoder(
                in_channels=terrain_in_channels,
                out_channels=terrain_out_channels,
            )
            dec_in_channels += terrain_out_channels
        else:
            self.terrain_encoder = None

        self.decoder = nn.Sequential(
            nn.Conv2d(dec_in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, out_vars, kernel_size=1),
        )

    def _encode_time_channels(
        self,
        batch_size: int,
        seq_len: int,
        height: int,
        width: int,
        hours_utc: torch.Tensor | None,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if hours_utc is None:
            raise ValueError(
                "hours_utc es obligatorio cuando use_time_features=True para preservar contexto temporal"
            )
        if hours_utc.ndim == 1:
            if hours_utc.shape != (batch_size,):
                raise ValueError(f"hours_utc 1D debe tener forma ({batch_size},), recibido {tuple(hours_utc.shape)}")
            # Reconstruye la hora UTC de cada paso [t-(T-1), ..., t] en el eje temporal.
            offsets = torch.arange(-(seq_len - 1), 1, device=device, dtype=dtype).view(1, seq_len)
            hours_seq = (hours_utc.to(device=device, dtype=dtype).unsqueeze(1) + offsets) % 24.0
        elif hours_utc.ndim == 2:
            if hours_utc.shape != (batch_size, seq_len):
                raise ValueError(
                    f"hours_utc 2D debe tener forma ({batch_size}, {seq_len}), recibido {tuple(hours_utc.shape)}"
                )
            hours_seq = hours_utc.to(device=device, dtype=dtype) % 24.0
        else:
            raise ValueError(f"hours_utc debe ser 1D o 2D, recibido {tuple(hours_utc.shape)}")

        ang = (2.0 * math.pi / 24.0) * hours_seq
        sin_cos = torch.stack([torch.sin(ang), torch.cos(ang)], dim=2)  # (B, T, 2)
        return sin_cos[..., None, None].expand(batch_size, seq_len, 2, height, width)

    def _project_to_wrf(self, feat: torch.Tensor) -> torch.Tensor:
        batch_size = feat.shape[0]
        if self.sample_grid is not None:
            return F.grid_sample(
                feat,
                self.sample_grid.expand(batch_size, -1, -1, -1),
                mode="bilinear",
                align_corners=True,
            )
        return F.interpolate(feat, size=self.wrf_shape, mode="bilinear", align_corners=True)

    def forward(
        self,
        x: torch.Tensor,
        hours_utc: torch.Tensor | None = None,
        terrain: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Ejecuta forward sobre x (B, T, H_gfs, W_gfs, C) o (B, T, C, H_gfs, W_gfs).

        Retorna tensor físico o residual en grilla WRF: (B, H_wrf, W_wrf, out_vars).
        """
        if x.ndim != 5:
            raise ValueError(f"Se esperaba tensor 5D, recibido {tuple(x.shape)}")

        if x.shape[-1] == self.in_vars and x.shape[2:4] == self.gfs_shape:
            x_seq = x.permute(0, 1, 4, 2, 3).contiguous()
        elif x.shape[2] == self.in_vars and x.shape[3:5] == self.gfs_shape:
            x_seq = x
        else:
            raise ValueError(
                f"Forma de entrada incompatible {tuple(x.shape)}; esperado "
                f"(B, T, {self.gfs_shape[0]}, {self.gfs_shape[1]}, {self.in_vars}) o canales primero"
            )

        batch_size, seq_len, _, h_gfs, w_gfs = x_seq.shape
        if self.use_time_features:
            t_feat = self._encode_time_channels(
                batch_size,
                seq_len,
                h_gfs,
                w_gfs,
                hours_utc,
                device=x_seq.device,
                dtype=x_seq.dtype,
            )
            x_seq = torch.cat([x_seq, t_feat], dim=2)

        encoded, _ = self.encoder(x_seq, return_sequences=False)
        wrf_feat = self._project_to_wrf(encoded)

        if self.use_terrain:
            if terrain is None:
                raise ValueError(
                    "El modelo requiere features de terreno (use_terrain=True) y terrain=None"
                )
            if terrain.shape[0] == 1 and batch_size > 1:
                terrain = terrain.expand(batch_size, -1, -1, -1)
            if terrain.shape[0] != batch_size or terrain.shape[2:] != self.wrf_shape:
                raise ValueError(
                    f"Forma de terrain incompatible {tuple(terrain.shape)}; esperado "
                    f"({batch_size}, {self.terrain_in_channels}, {self.wrf_shape[0]}, {self.wrf_shape[1]})"
                )
            t_emb = self.terrain_encoder(terrain)
            wrf_feat = torch.cat([wrf_feat, t_emb], dim=1)

        out = self.decoder(wrf_feat)  # (B, out_vars, H_wrf, W_wrf)
        return out.permute(0, 2, 3, 1).contiguous()
