"""Adaptador provisional del modelo starter oficial (Net w=64).

Mantiene la implementación de referencia separada de la arquitectura definitiva ConvLSTM.
No usa strict=False al cargar pesos y requiere normalization.npz compatible.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

from ml.architecture.starter_net import Net
from .contracts import WRF_SHAPE
from .grid_builder import build_temporal_windows, normalize_gfs_windows
from .point_extractor import validate_y


def _load_normalization(norm_path: str | Path) -> dict[str, np.ndarray]:
    path = Path(norm_path)
    if not path.is_file():
        raise FileNotFoundError(f"Falta archivo de normalización requerido por starter: '{path}'")
    with np.load(path, allow_pickle=False) as z:
        required = ("mu_x", "sd_x", "clim_all", "anom_sd")
        missing = [k for k in required if k not in z]
        if missing:
            raise ValueError(f"Faltan arreglos en normalization.npz: {missing}")
        arrays = {k: z[k].astype(np.float32) for k in required}

    expected_shapes = {
        "mu_x": (4,),
        "sd_x": (4,),
        "clim_all": (24, WRF_SHAPE[0], WRF_SHAPE[1], 4),
        "anom_sd": (4,),
    }
    for key, exp_shape in expected_shapes.items():
        arr = arrays[key]
        if arr.shape != exp_shape or not np.isfinite(arr).all():
            raise ValueError(f"Estadística inválida en normalization.npz '{key}': {arr.shape}")
    if (arrays["sd_x"] <= 0).any() or (arrays["anom_sd"] <= 0).any():
        raise ValueError("sd_x y anom_sd deben ser estrictamente positivos")
    return arrays


class StarterPredictor:
    """Adaptador provisional compatible con checkpoints del starter oficial (Net)."""

    past_hours: int = 2

    def __init__(
        self,
        *,
        static: Mapping[str, np.ndarray],
        weights_path: str | Path,
        normalization_path: str | Path,
        device: str = "cpu",
        batch_size: int = 16,
    ) -> None:
        self.device = torch.device(device)
        self.batch_size = int(batch_size)
        if self.batch_size <= 0:
            raise ValueError("batch_size debe ser positivo")

        w_path = Path(weights_path)
        if not w_path.is_file():
            raise FileNotFoundError(f"No existen pesos starter en '{w_path}'")

        state = torch.load(w_path, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
            state = state["state_dict"]
        if not isinstance(state, dict) or "enc.0.weight" not in state:
            raise ValueError(
                "Checkpoint incompatible con StarterNet: falta clave 'enc.0.weight'"
            )

        hidden_w = int(state["enc.0.weight"].shape[0])
        self.model = Net(dict(static), w=hidden_w)
        # strict=True obligatorio: prohibido ocultar claves faltantes o incompatibles.
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()

        norm = _load_normalization(normalization_path)
        self.mu_x = norm["mu_x"]
        self.sd_x = norm["sd_x"]
        self.clim_all = torch.as_tensor(norm["clim_all"], device=self.device, dtype=torch.float32)
        self.anom_sd = torch.as_tensor(norm["anom_sd"], device=self.device, dtype=torch.float32)

    def predict(
        self,
        x: np.ndarray,
        times: Sequence[str] | np.ndarray,
        *,
        terrain_features: np.ndarray | None = None,
        strict: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        del terrain_features  # StarterNet utiliza internamente static['dem'] y su mapa aprendido.
        windows, ts_out = build_temporal_windows(x, times, past_hours=self.past_hours, strict=strict)
        norm_windows = normalize_gfs_windows(windows, self.mu_x, self.sd_x)

        batches: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(norm_windows), self.batch_size):
                end = start + self.batch_size
                xb = torch.as_tensor(norm_windows[start:end], device=self.device, dtype=torch.float32)
                hours_utc = torch.tensor([int(t[-2:]) for t in ts_out[start:end]], device=self.device)
                pred = self.clim_all[hours_utc] + self.model(xb, hours_utc.float()) * self.anom_sd
                batches.append(pred.detach().cpu().numpy())

        y_phys = validate_y(np.concatenate(batches, axis=0), ts_out)
        return y_phys, ts_out
