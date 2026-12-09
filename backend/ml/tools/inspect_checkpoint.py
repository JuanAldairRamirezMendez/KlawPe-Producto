"""Inspector seguro de checkpoints PyTorch para recepción del modelo de Kaggle."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Mapping

import numpy as np
import torch

from ml.architecture.convlstm_model import DownscalingConvLSTMModel
from ml.architecture.starter_net import Net as StarterNet
from ml.inference.contracts import load_static
from ml.model.registry import ModelRegistry

_STATE_DICT_CANDIDATE_KEYS = ("state_dict", "model_state_dict", "model", "net", "weights")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _synthetic_geometry_static() -> dict[str, np.ndarray]:
    """Geometría mínima para comparar claves/formas de StarterNet si no hay static.npz."""
    return {
        "gfs_lats": np.linspace(-7.25, -11.25, 17, dtype=np.float32),
        "gfs_lons": np.linspace(-79.0, -76.0, 13, dtype=np.float32),
        "wrf_lats": np.linspace(-10.2642, -8.4031, 70, dtype=np.float32),
        "wrf_lons": np.linspace(-78.0330, -77.1036, 35, dtype=np.float32),
        "dem": np.linspace(150.0, 5400.0, 70 * 35, dtype=np.float32).reshape(70, 35),
    }


def _summarize_scalar(val: Any) -> Any:
    if isinstance(val, (str, int, float, bool)) or val is None:
        return val
    if isinstance(val, (list, tuple)) and len(val) <= 12:
        return [_summarize_scalar(v) for v in val]
    if isinstance(val, Mapping) and len(val) <= 20:
        return {str(k): _summarize_scalar(v) for k, v in val.items()}
    return f"<{type(val).__name__}>"


def _extract_state_dict(loaded: Any) -> tuple[str, Mapping[str, torch.Tensor] | None, dict[str, Any]]:
    if not isinstance(loaded, Mapping):
        return f"unsupported_{type(loaded).__name__}", None, {}

    if loaded and all(isinstance(v, torch.Tensor) for v in loaded.values()):
        return "direct_state_dict", loaded, {}

    metadata: dict[str, Any] = {}
    extracted: Mapping[str, torch.Tensor] | None = None
    for key, value in loaded.items():
        if key in _STATE_DICT_CANDIDATE_KEYS and isinstance(value, Mapping):
            if value and all(isinstance(t, torch.Tensor) for t in value.values()):
                extracted = value
                continue
        if isinstance(value, torch.Tensor):
            metadata[str(key)] = f"Tensor{tuple(value.shape)}"
        else:
            metadata[str(key)] = _summarize_scalar(value)

    if extracted is not None:
        return "structured_checkpoint", extracted, metadata

    tensor_entries = {str(k): v for k, v in loaded.items() if isinstance(v, torch.Tensor)}
    if tensor_entries:
        return "structured_checkpoint_mixed", tensor_entries, {
            str(k): _summarize_scalar(v) for k, v in loaded.items() if not isinstance(v, torch.Tensor)
        }
    return "structured_without_tensors", None, metadata


def _compare_state_dict(
    expected_state: Mapping[str, torch.Tensor],
    candidate_state: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    expected_keys = set(expected_state.keys())
    candidate_keys = set(candidate_state.keys())
    missing = sorted(expected_keys - candidate_keys)
    unexpected = sorted(candidate_keys - expected_keys)
    shape_mismatches = []
    for k in sorted(expected_keys & candidate_keys):
        exp_shape = list(expected_state[k].shape)
        got_shape = list(candidate_state[k].shape)
        if exp_shape != got_shape:
            shape_mismatches.append({"key": k, "expected": exp_shape, "got": got_shape})
    compatible = not missing and not unexpected and not shape_mismatches
    return {
        "compatible_strict": compatible,
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "shape_mismatches": shape_mismatches,
    }


def _infer_convlstm_hints(state: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    hints: dict[str, Any] = {}
    layer_indices = sorted(
        {
            int(parts[2])
            for k in state
            for parts in [k.split(".")]
            if len(parts) >= 4 and parts[0] == "encoder" and parts[1] == "layers" and parts[2].isdigit()
        }
    )
    if layer_indices:
        hints["num_layers"] = len(layer_indices)
        first_conv = state.get(f"encoder.layers.{layer_indices[0]}.conv.weight")
        if first_conv is not None and first_conv.ndim == 4:
            hidden = int(first_conv.shape[0] // 4)
            in_ch = int(first_conv.shape[1] - hidden)
            hints["hidden_channels"] = hidden
            hints["encoder_in_channels"] = in_ch
            hints["use_time_features_inferred"] = in_ch == 6
    hints["use_terrain_inferred"] = any(k.startswith("terrain_encoder.") for k in state)
    t_last = state.get("terrain_encoder.net.2.weight")
    if t_last is not None and t_last.ndim == 4:
        hints["terrain_out_channels"] = int(t_last.shape[0])
    return hints


def inspect_checkpoint(
    checkpoint_path: str | Path,
    *,
    config_path: str | Path | None = None,
    static_path: str | Path | None = None,
    allow_unsafe_fallback: bool = False,
) -> dict[str, Any]:
    """Inspecciona un archivo .pt/.pth de PyTorch sin alterar el checkpoint original."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint no encontrado en '{ckpt_path}'")

    file_bytes = ckpt_path.stat().st_size
    sha256 = _sha256_file(ckpt_path)

    safe_weights_only = True
    load_warning: str | None = None
    try:
        raw_obj = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        if not allow_unsafe_fallback:
            return {
                "path": str(ckpt_path),
                "file_size_bytes": file_bytes,
                "file_size_mb": round(file_bytes / (1024 * 1024), 4),
                "sha256": sha256,
                "safe_weights_only": False,
                "load_error": (
                    f"torch.load(..., weights_only=True) falló ({type(exc).__name__}: {exc}). "
                    "Reintentar solo si la fuente es confiable usando allow_unsafe_fallback=True / --allow-unsafe."
                ),
            }
        safe_weights_only = False
        load_warning = (
            f"Carga segura weights_only=True falló ({type(exc).__name__}); "
            "cargado con weights_only=False bajo solicitud explícita."
        )
        raw_obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    ckpt_format, state, metadata = _extract_state_dict(raw_obj)
    if state is None:
        return {
            "path": str(ckpt_path),
            "file_size_bytes": file_bytes,
            "file_size_mb": round(file_bytes / (1024 * 1024), 4),
            "sha256": sha256,
            "safe_weights_only": safe_weights_only,
            "warning": load_warning,
            "format": ckpt_format,
            "metadata": metadata,
            "parameters": [],
            "compatibility": {},
            "required_auxiliary_artifacts": ["Se requiere un state_dict de PyTorch inspeccionable."],
        }

    param_rows = []
    total_params = 0
    total_tensor_bytes = 0
    for name, tensor in state.items():
        numel = int(tensor.numel())
        nbytes = int(numel * tensor.element_size())
        total_params += numel
        total_tensor_bytes += nbytes
        param_rows.append(
            {
                "name": str(name),
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "numel": numel,
            }
        )

    # Chequeo de compatibilidad contra arquitecturas registradas actualmente en ml/
    compatibility: dict[str, Any] = {}
    registry = ModelRegistry()
    cfg = registry.load_config(config_path)

    static_used = "synthetic_geometry_only"
    if static_path is not None and Path(static_path).is_file():
        static_data = load_static(static_path)
        static_used = str(Path(static_path))
    elif cfg.static_path is not None and cfg.resolve_path(cfg.static_path).is_file():
        static_data = load_static(cfg.resolve_path(cfg.static_path))
        static_used = str(cfg.resolve_path(cfg.static_path))
    else:
        static_data = _synthetic_geometry_static()

    conv_allowed = {
        "in_vars",
        "out_vars",
        "hidden_channels",
        "num_layers",
        "kernel_size",
        "use_time_features",
        "use_terrain",
        "terrain_in_channels",
        "terrain_out_channels",
    }
    conv_params = (
        {k: v for k, v in cfg.model_params.items() if k in conv_allowed}
        if cfg.adapter == "convlstm"
        else {}
    )
    conv_configured = DownscalingConvLSTMModel(
        gfs_shape=cfg.gfs_shape,
        wrf_shape=cfg.wrf_shape,
        **conv_params,
        gfs_lats=static_data["gfs_lats"],
        gfs_lons=static_data["gfs_lons"],
        wrf_lats=static_data["wrf_lats"],
        wrf_lons=static_data["wrf_lons"],
    )
    compatibility["convlstm_from_config"] = _compare_state_dict(conv_configured.state_dict(), state)

    hints = _infer_convlstm_hints(state)
    if hints.get("hidden_channels") and hints.get("num_layers"):
        conv_inferred = DownscalingConvLSTMModel(
            gfs_shape=cfg.gfs_shape,
            wrf_shape=cfg.wrf_shape,
            hidden_channels=hints["hidden_channels"],
            num_layers=hints["num_layers"],
            use_time_features=hints.get("use_time_features_inferred", True),
            use_terrain=hints.get("use_terrain_inferred", False),
            terrain_out_channels=hints.get("terrain_out_channels", 32),
            gfs_lats=static_data["gfs_lats"],
            gfs_lons=static_data["gfs_lons"],
            wrf_lats=static_data["wrf_lats"],
            wrf_lons=static_data["wrf_lons"],
        )
        compatibility["convlstm_inferred"] = {
            "inferred_params": hints,
            **_compare_state_dict(conv_inferred.state_dict(), state),
        }

    starter_w = int(state["enc.0.weight"].shape[0]) if "enc.0.weight" in state and state["enc.0.weight"].ndim == 4 else 64
    starter_model = StarterNet(static_data, w=starter_w)
    compatibility["starter_net"] = {
        "inferred_w": starter_w,
        "static_used": static_used,
        **_compare_state_dict(starter_model.state_dict(), state),
    }

    # Determinar artefactos auxiliares requeridos según compatibilidad
    aux_required: list[str] = ["static.npz (grillas GFS 17x13, WRF 70x35 y DEM oficial)"]
    if compatibility["starter_net"]["compatible_strict"]:
        aux_required.extend(
            [
                "normalization.npz con mu_x (4,), sd_x (4,), clim_all (24,70,35,4), anom_sd (4,)",
                "reference_predictions.npz (Y, times) para validar paridad numérica contra el notebook",
                "config.yaml con adapter='starter' y past_hours=2",
            ]
        )
    elif compatibility["convlstm_from_config"]["compatible_strict"] or compatibility.get("convlstm_inferred", {}).get(
        "compatible_strict"
    ):
        aux_required.extend(
            [
                "normalization.npz (mu_x, sd_x y mu_y/sd_y o clim_all/anom_sd según prediction_mode)",
                "confirmación de past_hours y parámetros exactos en backend/ml/model/config.yaml",
                "reference_predictions.npz (Y, times) para validar paridad numérica",
            ]
        )
    else:
        aux_required.extend(
            [
                "DEFINICIÓN DE ARQUITECTURA NUEVA: el checkpoint no coincide con StarterNet ni con DownscalingConvLSTMModel",
                "nuevo módulo en backend/ml/architecture/ + adaptador WeatherPredictor en backend/ml/inference/ + registro en ModelRegistry",
                "normalization.npz + código exacto de pre/postprocesamiento + reference_predictions.npz",
            ]
        )

    return {
        "path": str(ckpt_path),
        "file_size_bytes": file_bytes,
        "file_size_mb": round(file_bytes / (1024 * 1024), 4),
        "sha256": sha256,
        "safe_weights_only": safe_weights_only,
        "warning": load_warning,
        "format": ckpt_format,
        "metadata": metadata,
        "tensor_count": len(param_rows),
        "total_params": total_params,
        "total_tensor_bytes": total_tensor_bytes,
        "total_tensor_mb": round(total_tensor_bytes / (1024 * 1024), 4),
        "parameters": param_rows,
        "compatibility": compatibility,
        "required_auxiliary_artifacts": aux_required,
    }


def format_inspection_report(report: dict[str, Any]) -> str:
    """Formatea un resumen legible del resultado de inspect_checkpoint."""
    lines = [
        f"Checkpoint: {report['path']}",
        f"Tamaño: {report['file_size_bytes']} bytes ({report['file_size_mb']} MB) | SHA-256: {report['sha256']}",
        f"Carga segura (weights_only=True): {report.get('safe_weights_only')}",
    ]
    if report.get("load_error"):
        lines.append(f"ERROR DE CARGA: {report['load_error']}")
        return "\n".join(lines)
    if report.get("warning"):
        lines.append(f"AVISO: {report['warning']}")
    lines.append(
        f"Formato: {report.get('format')} | Tensores: {report.get('tensor_count')} | "
        f"Parámetros totales: {report.get('total_params'):,}"
    )
    if report.get("metadata"):
        lines.append(f"Metadatos extra: {json.dumps(report['metadata'], ensure_ascii=False)}")
    lines.append("Compatibilidad:")
    for arch_name, info in report.get("compatibility", {}).items():
        lines.append(
            f"  - {arch_name}: compatible={info.get('compatible_strict')} "
            f"(missing={len(info.get('missing_keys', []))}, "
            f"unexpected={len(info.get('unexpected_keys', []))}, "
            f"shape_mismatch={len(info.get('shape_mismatches', []))})"
        )
    lines.append("Artefactos adicionales requeridos:")
    for item in report.get("required_auxiliary_artifacts", []):
        lines.append(f"  * {item}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspecciona un checkpoint PyTorch (.pt/.pth) sin entrenarlo ni modificarlo")
    parser.add_argument("checkpoint", help="Ruta al archivo .pt / .pth")
    parser.add_argument("--config", default=None, help="Ruta opcional a config.yaml")
    parser.add_argument("--static", default=None, help="Ruta opcional a static.npz")
    parser.add_argument("--allow-unsafe", action="store_true", help="Permitir fallback weights_only=False si el checkpoint incluye objetos no primitivos")
    parser.add_argument("--json", action="store_true", help="Imprimir reporte completo en JSON")
    args = parser.parse_args(argv)

    report = inspect_checkpoint(
        args.checkpoint,
        config_path=args.config,
        static_path=args.static,
        allow_unsafe_fallback=args.allow_unsafe,
    )
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(format_inspection_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
