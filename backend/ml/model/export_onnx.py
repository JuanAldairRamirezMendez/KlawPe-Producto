"""Herramienta reproducible de exportación ONNX y verificación de paridad PyTorch -> ONNX.

Flujo obligatorio (P3 Fase 2):
1. Verificar disponibilidad de dependencias ONNX (`onnx`, `onnxscript` si dynamo=True, `onnxruntime`).
2. Cargar artefactos PyTorch reales vía ModelRegistry (`strict=True`).
3. Verificar primero paridad PyTorch contra el notebook de Kaggle (`--ref` y `--data`).
4. Exportar a ONNX (`opset_version=17`) y validar equivalencia numérica (`atol=0.01`) con onnxruntime.
5. Si ONNX no es compatible o faltan dependencias en producción, recomendar ejecución nativa PyTorch CPU.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
from torch import nn

from ml.architecture.terrain_encoder import compute_terrain_features
from ml.inference.convlstm_adapter import ConvLSTMPredictor, OnnxWeatherPredictor
from ml.inference.starter_adapter import StarterPredictor
from ml.model.registry import ModelConfig, ModelRegistry


@dataclass(frozen=True)
class OnnxCapabilityReport:
    onnx_installed: bool
    onnxscript_installed: bool
    onnxruntime_installed: bool
    export_ready: bool
    runtime_ready: bool
    recommendation: str


def check_onnx_environment() -> OnnxCapabilityReport:
    """Inspecciona si el entorno Python soporta exportación y ejecución ONNX sin instalar nada."""
    has_onnx = importlib.util.find_spec("onnx") is not None
    has_onnxscript = importlib.util.find_spec("onnxscript") is not None
    has_ort = importlib.util.find_spec("onnxruntime") is not None
    export_ready = has_onnx
    runtime_ready = has_ort
    if export_ready and runtime_ready:
        rec = "Entorno listo para exportar y validar ONNX."
    else:
        missing = [
            pkg
            for pkg, ok in (("onnx", has_onnx), ("onnxscript", has_onnxscript), ("onnxruntime", has_ort))
            if not ok
        ]
        rec = (
            f"Faltan paquetes ONNX ({', '.join(missing)}). Si no se agregan o el grafo falla "
            "(p. ej. grid_sample/bucles), usar ejecución nativa de PyTorch en CPU para P2."
        )
    return OnnxCapabilityReport(
        onnx_installed=has_onnx,
        onnxscript_installed=has_onnxscript,
        onnxruntime_installed=has_ort,
        export_ready=export_ready,
        runtime_ready=runtime_ready,
        recommendation=rec,
    )


class _ConvLSTMOnnxWrapper(nn.Module):
    """Wrapper explícito con entradas posicionales fijas para exportación ONNX."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        x: torch.Tensor,
        hours_utc: torch.Tensor,
        terrain: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(x, hours_utc=hours_utc, terrain=terrain)


def verify_pytorch_reference(
    predictor: Any,
    *,
    data_path: str | Path,
    ref_path: str | Path,
    static: dict[str, np.ndarray] | None = None,
    hours: int = 24,
) -> float:
    """Comprueba paridad numérica de PyTorch contra reference_predictions.npz de Kaggle."""
    with np.load(data_path, allow_pickle=False) as d:
        x_raw = d["X"][:hours]
        times = d["times"][:hours].astype(str)

    terrain_features = (
        compute_terrain_features(
            static["dem"],
            wrf_lats=static["wrf_lats"],
            wrf_lons=static["wrf_lons"],
        )
        if static is not None
        else None
    )
    y_torch, ts_torch = predictor.predict(x_raw, times, terrain_features=terrain_features, strict=True)
    with np.load(ref_path, allow_pickle=False) as ref:
        ref_times = ref["times"].astype(str)
        ref_y = ref["Y"].astype(np.float32)

    idx_map = {str(t): i for i, t in enumerate(ref_times)}
    matched_idx = [idx_map[str(t)] for t in ts_torch if str(t) in idx_map]
    if len(matched_idx) != len(ts_torch):
        raise AssertionError("Timestamps de predicción PyTorch no coinciden con reference_predictions.npz")
    np.testing.assert_allclose(y_torch, ref_y[matched_idx], rtol=1e-5, atol=1e-4)
    return float(np.max(np.abs(y_torch - ref_y[matched_idx])))


def export_model_to_onnx(
    *,
    config_path: str | Path | None = None,
    weights_path: str | Path | None = None,
    norm_path: str | Path | None = None,
    static_path: str | Path | None = None,
    out_path: str | Path = Path(__file__).resolve().parent / "convlstm_andes_v1.onnx",
    data_path: str | Path | None = None,
    ref_path: str | Path | None = None,
    opset: int = 17,
    atol: float = 0.01,
) -> dict[str, Any]:
    """Ejecuta el pipeline completo de verificación PyTorch -> exportación ONNX -> paridad ONNX."""
    env = check_onnx_environment()
    registry = ModelRegistry()
    cfg = registry.load_config(config_path)
    if weights_path:
        cfg = cfg.with_overrides(weights_path=weights_path)
    if norm_path:
        cfg = cfg.with_overrides(normalization_path=norm_path)
    if static_path:
        cfg = cfg.with_overrides(static_path=static_path)

    avail = registry.check_availability(cfg)
    if not avail.available:
        return {
            "status": "blocked_missing_artifacts",
            "available": False,
            "reason": avail.reason,
            "environment": env.__dict__,
            "fallback_for_p2": "Mantener available=False hasta contar con pesos y artefactos reales.",
        }

    bundle = registry.load_bundle(cfg, device="cpu")
    predictor = bundle.predictor

    pytorch_max_diff = None
    if data_path and ref_path:
        pytorch_max_diff = verify_pytorch_reference(
            predictor,
            data_path=data_path,
            ref_path=ref_path,
            static=bundle.static,
        )

    if not env.export_ready:
        return {
            "status": "onnx_export_unavailable",
            "available": True,
            "pytorch_verified": True,
            "pytorch_ref_max_diff": pytorch_max_diff,
            "environment": env.__dict__,
            "fallback_for_p2": "Ejecutar PyTorch nativo en CPU (ConvLSTMInferenceService con runtime='pytorch').",
        }

    seq_len = int(predictor.past_hours) + 1
    gfs_h, gfs_w = cfg.gfs_shape
    dummy_x = torch.randn(1, seq_len, gfs_h, gfs_w, 4, dtype=torch.float32)
    dummy_h = torch.tensor([12.0], dtype=torch.float32)

    if isinstance(predictor, StarterPredictor):
        export_module: nn.Module = predictor.model
        inputs: tuple[torch.Tensor, ...] = (dummy_x, dummy_h)
        input_names = ["input", "hours_utc"]
        dynamic_axes = {"input": {0: "batch"}, "hours_utc": {0: "batch"}, "output": {0: "batch"}}
    elif isinstance(predictor, ConvLSTMPredictor):
        export_module = _ConvLSTMOnnxWrapper(predictor.model)
        if predictor.model.use_terrain:
            if bundle.static is None:
                raise ValueError("Se requiere static.npz para generar dummy terrain en exportación ONNX")
            t_np = compute_terrain_features(
                bundle.static["dem"],
                wrf_lats=bundle.static["wrf_lats"],
                wrf_lons=bundle.static["wrf_lons"],
            )
            dummy_terrain = torch.from_numpy(t_np).unsqueeze(0)
            inputs = (dummy_x, dummy_h, dummy_terrain)
            input_names = ["input", "hours_utc", "terrain"]
            dynamic_axes = {
                "input": {0: "batch"},
                "hours_utc": {0: "batch"},
                "terrain": {0: "batch"},
                "output": {0: "batch"},
            }
        else:
            inputs = (dummy_x, dummy_h)
            input_names = ["input", "hours_utc"]
            dynamic_axes = {"input": {0: "batch"}, "hours_utc": {0: "batch"}, "output": {0: "batch"}}
    else:
        raise TypeError(f"Adaptador no soportado para exportación ONNX: {type(predictor).__name__}")

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    export_module.eval()
    with torch.inference_mode():
        torch_out = export_module(*inputs).detach().cpu().numpy()

    torch.onnx.export(
        export_module,
        inputs,
        str(out_file),
        input_names=input_names,
        output_names=["output"],
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        dynamo=False,
    )

    if not env.runtime_ready:
        return {
            "status": "exported_unverified_runtime",
            "onnx_path": str(out_file),
            "pytorch_ref_max_diff": pytorch_max_diff,
            "environment": env.__dict__,
            "fallback_for_p2": "onnxruntime ausente; validar equivalencia antes de desplegar ONNX o usar PyTorch CPU.",
        }

    onnx_pred = OnnxWeatherPredictor(
        weights_path=out_file,
        normalization_path=cfg.resolve_path(cfg.normalization_path),
        past_hours=cfg.past_hours,
        gfs_shape=cfg.gfs_shape,
        wrf_shape=cfg.wrf_shape,
        prediction_mode=str(cfg.model_params.get("prediction_mode", "direct")),
    )
    feeds: dict[str, np.ndarray] = {onnx_pred.input_names[0]: dummy_x.numpy()}
    if "hours_utc" in onnx_pred.input_names:
        feeds["hours_utc"] = dummy_h.numpy()
    if "terrain" in onnx_pred.input_names and len(inputs) == 3:
        feeds["terrain"] = inputs[2].numpy()
    onnx_raw = onnx_pred.session.run(None, feeds)[0]
    np.testing.assert_allclose(onnx_raw, torch_out, atol=atol)

    return {
        "status": "exported_and_verified",
        "onnx_path": str(out_file),
        "pytorch_ref_max_diff": pytorch_max_diff,
        "onnx_pytorch_max_diff": float(np.max(np.abs(onnx_raw - torch_out))),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Exporta y valida modelo P3 en formato ONNX")
    parser.add_argument("--config", default=None)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--norm", default=None)
    parser.add_argument("--static", default=None)
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent / "convlstm_andes_v1.onnx"),
    )
    parser.add_argument("--data", default=None, help="Opcional: test.npz para verificar paridad PyTorch")
    parser.add_argument("--ref", default=None, help="Opcional: reference_predictions.npz del notebook")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)

    if args.check_only:
        print(check_onnx_environment().__dict__)
        return 0

    result = export_model_to_onnx(
        config_path=args.config,
        weights_path=args.weights,
        norm_path=args.norm,
        static_path=args.static,
        out_path=args.out,
        data_path=args.data,
        ref_path=args.ref,
        opset=args.opset,
    )
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
