"""Registro configurable y validación estricta de artefactos para modelos ML."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import torch
import yaml

from ml.inference.aire_adapter import AirePredictor
from ml.inference.contracts import GFS_SHAPE, WRF_SHAPE, WeatherPredictor, load_static
from ml.inference.convlstm_adapter import ConvLSTMPredictor, OnnxWeatherPredictor
from ml.inference.starter_adapter import StarterPredictor

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


class ModelCompatibilityError(RuntimeError):
    """Error explícito cuando un artefacto o checkpoint es incompatible."""


@dataclass(frozen=True)
class ModelConfig:
    """Configuración estructurada para instanciar un predictor desde artefactos."""

    model_version: str
    adapter: str = "convlstm"
    runtime: str = "pytorch"
    weights_path: Path | None = None
    normalization_path: Path | None = None
    static_path: Path | None = None
    gfs_shape: tuple[int, int] = GFS_SHAPE
    wrf_shape: tuple[int, int] = WRF_SHAPE
    past_hours: int = 2
    channels: tuple[str, ...] = ("RH", "T", "U", "V")
    model_params: dict[str, Any] = field(default_factory=dict)
    base_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent)

    def with_overrides(self, **kwargs: Any) -> ModelConfig:
        updates = {}
        for key, val in kwargs.items():
            if key in {"weights_path", "normalization_path", "static_path"} and val is not None:
                updates[key] = Path(val)
            else:
                updates[key] = val
        return replace(self, **updates)

    def resolve_path(self, path: Path | None) -> Path | None:
        if path is None:
            return None
        return path if path.is_absolute() else (self.base_dir / path).resolve()


@dataclass(frozen=True)
class AvailabilityReport:
    """Resultado de verificación no destructiva de disponibilidad de artefactos."""

    available: bool
    reason: str | None
    model_version: str
    adapter: str
    weights_exists: bool
    normalization_exists: bool
    static_exists: bool


@dataclass(frozen=True)
class LoadedModelBundle:
    """Paquete verificado de predictor + estática + configuración y procedencia."""

    config: ModelConfig
    predictor: WeatherPredictor
    static: dict[str, np.ndarray] | None
    device: str = "cpu"
    provenance: dict[str, Any] = field(default_factory=dict)


def _sha256_file(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_device(device: str = "cpu") -> str:
    """Resuelve dispositivo ('cpu', 'cuda' o 'auto') validando disponibilidad real."""
    req = str(device or "cpu").strip().lower()
    if req == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if req.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Se solicitó ejecución en CUDA pero no hay GPU disponible en PyTorch")
    return req


AdapterFactory = Callable[..., WeatherPredictor]


class ModelRegistry:
    """Gestiona adaptadores registrados, carga YAML, estática y checkpoints con strict=True."""

    def __init__(self) -> None:
        self._factories: dict[str, AdapterFactory] = {}
        self._register_builtin_adapters()

    def _register_builtin_adapters(self) -> None:
        self.register("aire", self._build_aire)
        self.register("convlstm", self._build_convlstm)
        self.register("starter", self._build_starter)
        self.register("onnx", self._build_onnx)

    @staticmethod
    def _build_aire(
        *,
        config: ModelConfig,
        static: dict[str, np.ndarray] | None,
        device: str,
    ) -> WeatherPredictor:
        weights = config.resolve_path(config.weights_path)
        if weights is None or not weights.is_file():
            raise FileNotFoundError(
                f"No se encontraron pesos del modelo AIRE en '{weights}'. "
                "El servicio permanece con available=False hasta recibir checkpoint definitivo."
            )
        batch_size = int(config.model_params.get("batch_size", 64))
        try:
            return AirePredictor(
                weights_path=weights,
                static_override=static,
                past_hours=config.past_hours,
                gfs_shape=config.gfs_shape,
                wrf_shape=config.wrf_shape,
                batch_size=batch_size,
                device=device,
            )
        except (RuntimeError, ValueError, TypeError) as exc:
            raise ModelCompatibilityError(
                f"Artefactos incompatibles para adaptador 'aire': {exc}"
            ) from exc

    @staticmethod
    def _build_convlstm(
        *,
        config: ModelConfig,
        static: dict[str, np.ndarray] | None,
        device: str,
    ) -> WeatherPredictor:
        weights = config.resolve_path(config.weights_path)
        if weights is None or not weights.is_file():
            raise FileNotFoundError(
                f"No se encontraron pesos del modelo en '{weights}'. "
                "El servicio permanece con available=False hasta recibir checkpoint definitivo."
            )
        norm = config.resolve_path(config.normalization_path)
        if norm is not None and not norm.is_file():
            raise FileNotFoundError(
                f"Falta archivo de normalización '{norm}' compatible con el checkpoint"
            )
        try:
            return ConvLSTMPredictor(
                weights_path=weights,
                static=static,
                normalization_path=norm,
                past_hours=config.past_hours,
                gfs_shape=config.gfs_shape,
                wrf_shape=config.wrf_shape,
                model_params=config.model_params,
                device=device,
            )
        except (RuntimeError, ValueError, TypeError) as exc:
            raise ModelCompatibilityError(
                f"Artefactos incompatibles para adaptador 'convlstm': {exc}"
            ) from exc

    @staticmethod
    def _build_starter(
        *,
        config: ModelConfig,
        static: dict[str, np.ndarray] | None,
        device: str,
    ) -> WeatherPredictor:
        if static is None:
            raise FileNotFoundError(
                "El adaptador 'starter' requiere static.npz válido (static_path o KLAWPE_STATIC_PATH)"
            )
        weights = config.resolve_path(config.weights_path)
        if weights is None or not weights.is_file():
            raise FileNotFoundError(f"No se encontraron pesos starter en '{weights}'")
        norm = config.resolve_path(config.normalization_path)
        if norm is None or not norm.is_file():
            raise FileNotFoundError(
                f"El adaptador 'starter' requiere normalization.npz compatible en '{norm}'"
            )
        try:
            return StarterPredictor(
                static=static,
                weights_path=weights,
                normalization_path=norm,
                device=device,
            )
        except (RuntimeError, ValueError, TypeError) as exc:
            raise ModelCompatibilityError(
                f"Artefactos incompatibles para adaptador 'starter': {exc}"
            ) from exc

    @staticmethod
    def _build_onnx(
        *,
        config: ModelConfig,
        static: dict[str, np.ndarray] | None,
        device: str,
    ) -> WeatherPredictor:
        del static, device
        weights = config.resolve_path(config.weights_path)
        if weights is None or not weights.is_file():
            raise FileNotFoundError(f"No se encontró modelo ONNX en '{weights}'")
        norm = config.resolve_path(config.normalization_path)
        if norm is not None and not norm.is_file():
            raise FileNotFoundError(f"Falta normalization.npz para ONNX en '{norm}'")
        prediction_mode = str(config.model_params.get("prediction_mode", "direct"))
        return OnnxWeatherPredictor(
            weights_path=weights,
            normalization_path=norm,
            past_hours=config.past_hours,
            gfs_shape=config.gfs_shape,
            wrf_shape=config.wrf_shape,
            prediction_mode=prediction_mode,
        )

    def register(self, name: str, factory: AdapterFactory) -> None:
        key = name.strip().lower()
        if not key:
            raise ValueError("El nombre del adaptador no puede estar vacío")
        self._factories[key] = factory

    def available_adapters(self) -> list[str]:
        return sorted(self._factories)

    def load_config(self, config_path: str | Path | None = None) -> ModelConfig:
        path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
        if not path.is_file():
            raise FileNotFoundError(f"Archivo de configuración ML no encontrado: '{path}'")
        with path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        if not isinstance(raw, Mapping):
            raise ValueError("config.yaml debe ser un mapeo YAML válido")

        artifacts = raw.get("artifacts") or {}
        grid = raw.get("grid") or {}
        params = raw.get("model_params") or {}

        gfs_shape = tuple(int(v) for v in grid.get("gfs_shape", GFS_SHAPE))
        wrf_shape = tuple(int(v) for v in grid.get("wrf_shape", WRF_SHAPE))
        if len(gfs_shape) != 2 or len(wrf_shape) != 2:
            raise ValueError("gfs_shape y wrf_shape en config.yaml deben tener 2 dimensiones")

        w_raw = artifacts.get("weights_path")
        n_raw = artifacts.get("normalization_path")
        s_raw = artifacts.get("static_path")

        return ModelConfig(
            model_version=str(raw.get("model_version", "unconfigured")),
            adapter=str(raw.get("adapter", "convlstm")).strip().lower(),
            runtime=str(raw.get("runtime", "pytorch")).strip().lower(),
            weights_path=Path(w_raw) if w_raw else None,
            normalization_path=Path(n_raw) if n_raw else None,
            static_path=Path(s_raw) if s_raw else None,
            gfs_shape=(gfs_shape[0], gfs_shape[1]),
            wrf_shape=(wrf_shape[0], wrf_shape[1]),
            past_hours=int(grid.get("past_hours", 2)),
            channels=tuple(str(c) for c in grid.get("channels", ("RH", "T", "U", "V"))),
            model_params=dict(params),
            base_dir=path.resolve().parent,
        )

    def check_availability(
        self,
        config: ModelConfig,
        *,
        static_override: Mapping[str, np.ndarray] | None = None,
    ) -> AvailabilityReport:
        weights = config.resolve_path(config.weights_path)
        norm = config.resolve_path(config.normalization_path)
        static = config.resolve_path(config.static_path)

        w_ok = bool(weights is not None and weights.is_file())
        n_ok = bool(norm is not None and norm.is_file())
        s_ok = bool(static_override is not None or (static is not None and static.is_file()))

        reason = None
        if config.adapter not in self._factories:
            reason = f"Adaptador desconocido: {config.adapter!r}"
        elif not w_ok:
            reason = f"Faltan pesos del modelo en '{weights}'"
        elif config.adapter == "starter" and not n_ok:
            reason = f"Falta normalization.npz requerido en '{norm}'"
        elif config.adapter == "starter" and not s_ok:
            reason = "Falta static.npz requerido para StarterNet"

        return AvailabilityReport(
            available=reason is None,
            reason=reason,
            model_version=config.model_version,
            adapter=config.adapter,
            weights_exists=w_ok,
            normalization_exists=n_ok,
            static_exists=s_ok,
        )

    def load_bundle(
        self,
        config: ModelConfig,
        *,
        device: str = "cpu",
        static_override: Mapping[str, np.ndarray] | None = None,
    ) -> LoadedModelBundle:
        key = config.adapter.strip().lower()
        if key not in self._factories:
            raise ValueError(
                f"Adaptador desconocido: {config.adapter!r}. Registrados: {self.available_adapters()}"
            )

        static_data: dict[str, np.ndarray] | None = None
        if static_override is not None:
            static_data = {k: np.asarray(v, dtype=np.float32) for k, v in static_override.items()}
        elif config.static_path is not None:
            resolved_static = config.resolve_path(config.static_path)
            if resolved_static is None or not resolved_static.is_file():
                raise FileNotFoundError(f"No existe static.npz en '{resolved_static}'")
            static_data = load_static(resolved_static)

        resolved_device = resolve_device(device)
        predictor = self._factories[key](config=config, static=static_data, device=resolved_device)
        if not isinstance(predictor, WeatherPredictor):
            raise TypeError(f"El adaptador {key!r} no implementa WeatherPredictor")

        weights_abs = config.resolve_path(config.weights_path)
        norm_abs = config.resolve_path(config.normalization_path)
        static_abs = config.resolve_path(config.static_path)
        if static_data is None and getattr(predictor, "static", None) is not None:
            static_data = {
                k: np.asarray(v, dtype=np.float32)
                for k, v in dict(getattr(predictor, "static")).items()
            }

        provenance = {
            "model_version": config.model_version,
            "adapter": key,
            "runtime": config.runtime,
            "device": resolved_device,
            "weights_path": str(weights_abs) if weights_abs else None,
            "weights_sha256": _sha256_file(weights_abs),
            "normalization_path": str(norm_abs) if norm_abs else None,
            "static_path": str(static_abs) if static_abs else None,
        }
        predictor_prov = getattr(predictor, "provenance", None)
        if isinstance(predictor_prov, Mapping):
            for p_key, p_val in predictor_prov.items():
                if p_val is not None and p_key not in provenance:
                    provenance[p_key] = p_val
        return LoadedModelBundle(
            config=config,
            predictor=predictor,
            static=static_data,
            device=resolved_device,
            provenance=provenance,
        )
