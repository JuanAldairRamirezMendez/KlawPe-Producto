"""Utilidades para empaquetar de forma segura los artefactos reales de Kaggle (sin inventar datos)."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import torch


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def export_handoff_bundle(
    out_dir: str | Path,
    *,
    state_dict: Mapping[str, torch.Tensor] | None = None,
    model: torch.nn.Module | None = None,
    normalization: Mapping[str, np.ndarray] | None = None,
    ref_predictions: np.ndarray | None = None,
    ref_times: Sequence[str] | np.ndarray | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Guarda pesos puros (.pt), normalization.npz y reference_predictions.npz validados.

    No inventa estadísticas ni predicciones: solo persiste artefactos explícitos y finitos
    provenientes de la corrida real del notebook.
    """
    if state_dict is None and model is None:
        raise ValueError("Debe proporcionar 'model' o 'state_dict' reales para exportar")
    if normalization is None or not normalization:
        raise ValueError("Debe proporcionar estadísticas reales en 'normalization' (no se inventan)")

    raw_state = model.state_dict() if model is not None else state_dict
    assert raw_state is not None
    clean_state = {
        str(k): v.detach().cpu() if isinstance(v, torch.Tensor) else torch.as_tensor(v)
        for k, v in raw_state.items()
    }
    if not clean_state:
        raise ValueError("state_dict vacío")

    # Validación de estadísticas reales sin fabricar valores
    norm_clean: dict[str, np.ndarray] = {}
    for key, arr in normalization.items():
        np_arr = np.asarray(arr, dtype=np.float32)
        if not np.isfinite(np_arr).all():
            raise ValueError(f"Estadística no finita en normalization['{key}']")
        if key in {"sd_x", "sd_y", "anom_sd"} and (np_arr <= 0).any():
            raise ValueError(f"Desviación no positiva en normalization['{key}']")
        norm_clean[str(key)] = np_arr

    for req in ("mu_x", "sd_x"):
        if req not in norm_clean or norm_clean[req].shape != (4,):
            raise ValueError(f"normalization debe incluir '{req}' con forma (4,)")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    weights_file = out_path / "modelo.pt"
    torch.save(clean_state, weights_file)

    norm_file = out_path / "normalization.npz"
    np.savez_compressed(norm_file, **norm_clean)

    ref_file = None
    if ref_predictions is not None or ref_times is not None:
        if ref_predictions is None or ref_times is None:
            raise ValueError("ref_predictions y ref_times deben entregarse juntos")
        ref_y = np.asarray(ref_predictions, dtype=np.float32)
        ref_t = np.asarray(ref_times, dtype=str)
        if ref_y.ndim != 4 or ref_y.shape[1:] != (70, 35, 4) or not np.isfinite(ref_y).all():
            raise ValueError(f"ref_predictions inválido: esperado (N, 70, 35, 4) finito, recibido {ref_y.shape}")
        if len(ref_t) != len(ref_y):
            raise ValueError("Longitud de ref_times no coincide con ref_predictions")
        ref_file = out_path / "reference_predictions.npz"
        np.savez_compressed(ref_file, Y=ref_y, times=ref_t)

    manifest = {
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "weights": {
            "file": weights_file.name,
            "sha256": _sha256_file(weights_file),
            "tensor_count": len(clean_state),
        },
        "normalization": {
            "file": norm_file.name,
            "sha256": _sha256_file(norm_file),
            "keys": {k: list(v.shape) for k, v in norm_clean.items()},
        },
        "reference_predictions": (
            {
                "file": ref_file.name,
                "sha256": _sha256_file(ref_file),
                "shape": list(np.asarray(ref_predictions).shape),
            }
            if ref_file is not None
            else None
        ),
        "metadata": dict(metadata or {}),
    }
    manifest_file = out_path / "handoff_manifest.json"
    manifest_file.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def generate_notebook_export_snippet(prediction_mode: str = "anomaly") -> str:
    """Devuelve el fragmento exacto para pegar al final del notebook de Kaggle de Christian."""
    mode = prediction_mode.strip().lower()
    if mode == "anomaly":
        norm_block = "    normalization={'mu_x': mu_x, 'sd_x': sd_x, 'clim_all': clim_all, 'anom_sd': anom_sd},"
    else:
        norm_block = "    normalization={'mu_x': mu_x, 'sd_x': sd_x, 'mu_y': mu_y, 'sd_y': sd_y},"
    return "\n".join(
        [
            "# Pegar al final de la corrida oficial DESPUÉS de restaurar best_state:",
            "from ml.tools.export_handoff import export_handoff_bundle",
            "p_ref = predict(model, Wte[:24], tte[:24])  # salida física sin redondear (N, 70, 35, 4)",
            "manifest = export_handoff_bundle(",
            "    'ml_export',",
            "    model=model,",
            norm_block,
            "    ref_predictions=p_ref,",
            "    ref_times=tte[:24],",
            "    metadata={'prediction_mode': %r}," % mode,
            ")",
            "print(manifest)",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Genera snippet o valida empaquetado de handoff desde notebook")
    parser.add_argument("--print-snippet", choices=("anomaly", "direct"), default="anomaly")
    args = parser.parse_args(argv)
    print(generate_notebook_export_snippet(args.print_snippet))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
