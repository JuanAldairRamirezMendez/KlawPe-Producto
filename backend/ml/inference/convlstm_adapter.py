"""Adaptadores de inferencia para la arquitectura ConvLSTM candidata y ONNX opcional."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from ml.architecture.convlstm_model import DownscalingConvLSTMModel
from .contracts import GFS_SHAPE, WRF_SHAPE
from .grid_builder import build_temporal_windows, normalize_gfs_windows
from .point_extractor import validate_y


def _load_optional_normalization(
    norm_path: str | Path | None,
    *,
    wrf_shape: tuple[int, int],
    prediction_mode: str,
) -> dict[str, np.ndarray] | None:
    if norm_path is None:
        if prediction_mode == "anomaly":
            raise ValueError("prediction_mode='anomaly' requiere normalization.npz")
        return None

    path = Path(norm_path)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró normalization.npz en '{path}'")

    with np.load(path, allow_pickle=False) as z:
        out: dict[str, np.ndarray] = {}
        for key in ("mu_x", "sd_x"):
            if key not in z:
                raise ValueError(f"Falta '{key}' en normalization.npz")
            arr = z[key].astype(np.float32)
            if arr.shape != (4,) or not np.isfinite(arr).all():
                raise ValueError(f"'{key}' inválido en normalization.npz: {arr.shape}")
            out[key] = arr
        if (out["sd_x"] <= 0).any():
            raise ValueError("sd_x en normalization.npz debe ser estrictamente positivo")

        if prediction_mode == "anomaly":
            for key, exp_shape in (("clim_all", (24, wrf_shape[0], wrf_shape[1], 4)), ("anom_sd", (4,))):
                if key not in z:
                    raise ValueError(f"prediction_mode='anomaly' requiere '{key}' en normalization.npz")
                arr = z[key].astype(np.float32)
                if arr.shape != exp_shape or not np.isfinite(arr).all():
                    raise ValueError(f"'{key}' inválido en normalization.npz: {arr.shape}")
                out[key] = arr
            if (out["anom_sd"] <= 0).any():
                raise ValueError("anom_sd en normalization.npz debe ser estrictamente positivo")
        elif "mu_y" in z and "sd_y" in z:
            mu_y = z["mu_y"].astype(np.float32)
            sd_y = z["sd_y"].astype(np.float32)
            if mu_y.shape != (4,) or sd_y.shape != (4,) or not np.isfinite(mu_y).all() or (sd_y <= 0).any():
                raise ValueError("mu_y / sd_y inválidos en normalization.npz")
            out["mu_y"] = mu_y
            out["sd_y"] = sd_y

    return out


class ConvLSTMPredictor:
    """Adaptador PyTorch para DownscalingConvLSTMModel con carga estricta."""

    def __init__(
        self,
        *,
        weights_path: str | Path,
        static: Mapping[str, np.ndarray] | None = None,
        normalization_path: str | Path | None = None,
        past_hours: int = 2,
        gfs_shape: tuple[int, int] = GFS_SHAPE,
        wrf_shape: tuple[int, int] = WRF_SHAPE,
        model_params: Mapping[str, Any] | None = None,
        device: str = "cpu",
        batch_size: int = 16,
    ) -> None:
        self.past_hours = int(past_hours)
        if self.past_hours < 0:
            raise ValueError("past_hours debe ser >= 0")
        self.gfs_shape = tuple(gfs_shape)
        self.wrf_shape = tuple(wrf_shape)
        self.device = torch.device(device)
        self.batch_size = int(batch_size)

        params = dict(model_params or {})
        self.prediction_mode = str(params.pop("prediction_mode", "direct")).strip().lower()
        if self.prediction_mode not in {"direct", "anomaly"}:
            raise ValueError(f"prediction_mode inválido: {self.prediction_mode!r}")

        norm = _load_optional_normalization(
            normalization_path,
            wrf_shape=self.wrf_shape,
            prediction_mode=self.prediction_mode,
        )
        self.norm = norm

        coord_kwargs = {}
        if static is not None:
            coord_kwargs = {
                "gfs_lats": static["gfs_lats"],
                "gfs_lons": static["gfs_lons"],
                "wrf_lats": static["wrf_lats"],
                "wrf_lons": static["wrf_lons"],
            }

        self.model = DownscalingConvLSTMModel(
            gfs_shape=self.gfs_shape,
            wrf_shape=self.wrf_shape,
            **params,
            **coord_kwargs,
        )

        w_path = Path(weights_path)
        if not w_path.is_file():
            raise FileNotFoundError(f"No existen pesos ConvLSTM en '{w_path}'")

        state = torch.load(w_path, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
            state = state["state_dict"]
        if not isinstance(state, dict):
            raise ValueError("Checkpoint inválido: se esperaba un state_dict de PyTorch")
        # Prohibido strict=False: cualquier incompatibilidad debe fallar explícitamente.
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()

    def predict(
        self,
        x: np.ndarray,
        times: Sequence[str] | np.ndarray,
        *,
        terrain_features: np.ndarray | None = None,
        strict: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        windows, ts_out = build_temporal_windows(
            x,
            times,
            past_hours=self.past_hours,
            strict=strict,
            expected_grid_shape=self.gfs_shape,
        )
        if self.norm is not None:
            x_in = normalize_gfs_windows(windows, self.norm["mu_x"], self.norm["sd_x"])
        else:
            x_in = windows.astype(np.float32)

        terrain_t = None
        if self.model.use_terrain:
            if terrain_features is None:
                raise ValueError(
                    "El modelo ConvLSTM está configurado con use_terrain=True y no recibió terrain_features"
                )
            t_arr = np.asarray(terrain_features, dtype=np.float32)
            if t_arr.ndim == 3:
                t_arr = t_arr[None]
            terrain_t = torch.as_tensor(t_arr, device=self.device, dtype=torch.float32)

        batches: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(x_in), self.batch_size):
                end = start + self.batch_size
                xb = torch.as_tensor(x_in[start:end], device=self.device, dtype=torch.float32)
                hours_utc = torch.tensor(
                    [int(t[-2:]) for t in ts_out[start:end]],
                    device=self.device,
                    dtype=torch.float32,
                )
                pred = self.model(xb, hours_utc=hours_utc, terrain=terrain_t)
                pred_np = pred.detach().cpu().numpy()

                if self.prediction_mode == "anomaly" and self.norm is not None:
                    h_idx = np.array([int(t[-2:]) for t in ts_out[start:end]], dtype=np.int64)
                    pred_np = self.norm["clim_all"][h_idx] + pred_np * self.norm["anom_sd"]
                elif self.norm is not None and "mu_y" in self.norm and "sd_y" in self.norm:
                    pred_np = self.norm["mu_y"] + pred_np * self.norm["sd_y"]

                batches.append(pred_np)

        y_phys = validate_y(np.concatenate(batches, axis=0), ts_out, expected_grid_shape=self.wrf_shape)
        return y_phys, ts_out


class OnnxWeatherPredictor:
    """Adaptador ONNX Runtime opcional para producción cuando exista artefacto validado."""

    def __init__(
        self,
        *,
        weights_path: str | Path,
        normalization_path: str | Path | None = None,
        past_hours: int = 2,
        gfs_shape: tuple[int, int] = GFS_SHAPE,
        wrf_shape: tuple[int, int] = WRF_SHAPE,
        prediction_mode: str = "direct",
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "onnxruntime no está instalado en el entorno actual; requerido solo para artefactos .onnx"
            ) from exc

        w_path = Path(weights_path)
        if not w_path.is_file():
            raise FileNotFoundError(f"No existe modelo ONNX en '{w_path}'")

        self.past_hours = int(past_hours)
        self.gfs_shape = tuple(gfs_shape)
        self.wrf_shape = tuple(wrf_shape)
        self.prediction_mode = prediction_mode.strip().lower()
        self.norm = _load_optional_normalization(
            normalization_path,
            wrf_shape=self.wrf_shape,
            prediction_mode=self.prediction_mode,
        )
        self.session = ort.InferenceSession(str(w_path), providers=["CPUExecutionProvider"])
        self.input_names = [inp.name for inp in self.session.get_inputs()]

    def predict(
        self,
        x: np.ndarray,
        times: Sequence[str] | np.ndarray,
        *,
        terrain_features: np.ndarray | None = None,
        strict: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        windows, ts_out = build_temporal_windows(
            x,
            times,
            past_hours=self.past_hours,
            strict=strict,
            expected_grid_shape=self.gfs_shape,
        )
        x_in = (
            normalize_gfs_windows(windows, self.norm["mu_x"], self.norm["sd_x"])
            if self.norm is not None
            else windows.astype(np.float32)
        )
        feeds: dict[str, np.ndarray] = {self.input_names[0]: x_in}
        if "hours_utc" in self.input_names:
            feeds["hours_utc"] = np.array([int(t[-2:]) for t in ts_out], dtype=np.float32)
        if "terrain" in self.input_names:
            if terrain_features is None:
                raise ValueError("El grafo ONNX requiere entrada 'terrain'")
            t_arr = np.asarray(terrain_features, dtype=np.float32)
            if t_arr.ndim == 3:
                t_arr = np.broadcast_to(t_arr[None], (len(x_in),) + t_arr.shape).copy()
            feeds["terrain"] = t_arr

        raw_out = self.session.run(None, feeds)[0].astype(np.float32)
        if self.prediction_mode == "anomaly" and self.norm is not None:
            h_idx = np.array([int(t[-2:]) for t in ts_out], dtype=np.int64)
            raw_out = self.norm["clim_all"][h_idx] + raw_out * self.norm["anom_sd"]
        elif self.norm is not None and "mu_y" in self.norm and "sd_y" in self.norm:
            raw_out = self.norm["mu_y"] + raw_out * self.norm["sd_y"]

        return validate_y(raw_out, ts_out, expected_grid_shape=self.wrf_shape), ts_out
