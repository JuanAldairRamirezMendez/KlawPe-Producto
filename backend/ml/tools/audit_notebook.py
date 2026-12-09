"""Auditor estático de notebooks (.ipynb) para extraer contrato de entrenamiento/inferencia sin ejecutar celdas."""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re
import sys
from typing import Any

_VAR_RE = re.compile(r"\b(RH|T|U|V)\b")
_SHAPE_RE = re.compile(
    r"\((?:\s*(?:\d+|B|N|T|H|W)\s*,\s*)*(?:17\s*,\s*13|70\s*,\s*35|24\s*,\s*70\s*,\s*35)(?:\s*,\s*(?:\d+|4|2))*\s*\)"
)
_CUTOFF_RE = re.compile(r"['\"](20\d{8})['\"]")
_SEED_RE = re.compile(r"(manual_seed|random\.seed|seed\s*=|seeds\s*=)")
_ENSEMBLE_HINT_RE = re.compile(r"(ensemble|seeds|checkpoints|state_dicts|models\s*=|mean\s*\(\s*0\s*\))", re.IGNORECASE)


def _clean_notebook_source(source: str | list[str]) -> str:
    raw = "".join(source) if isinstance(source, list) else str(source)
    cleaned_lines = []
    for line in raw.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("%") or stripped.startswith("!"):
            cleaned_lines.append(f"# [magic/shell omitted] {stripped}")
        else:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def _call_name(node: ast.Call) -> str:
    fn = node.func
    if isinstance(fn, ast.Name):
        return fn.id
    if isinstance(fn, ast.Attribute):
        parts = [fn.attr]
        cur = fn.value
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
        return ".".join(reversed(parts))
    return "<call>"


def audit_notebook(notebook_path: str | Path) -> dict[str, Any]:
    """Analiza estáticamente un notebook Jupyter (.ipynb) sin ejecutar ninguna celda."""
    nb_path = Path(notebook_path)
    if not nb_path.is_file():
        raise FileNotFoundError(f"Notebook no encontrado en '{nb_path}'")

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = nb.get("cells", [])

    architectures: list[dict[str, Any]] = []
    functions: list[dict[str, Any]] = []
    variables_mentioned: set[str] = set()
    shapes_detected: set[str] = set()
    cutoffs_detected: set[str] = set()
    temporal_window_signals: list[dict[str, Any]] = []
    normalization_signals: list[dict[str, Any]] = []
    climatology_signals: list[dict[str, Any]] = []
    static_feature_signals: list[dict[str, Any]] = []
    inference_signals: list[dict[str, Any]] = []
    ensemble_signals: list[dict[str, Any]] = []
    unparsed_cells: list[int] = []

    code_cell_count = 0
    for idx, cell in enumerate(cells):
        if cell.get("cell_type") != "code":
            continue
        code_cell_count += 1
        src = _clean_notebook_source(cell.get("source", ""))
        lines = src.splitlines()

        for m in _VAR_RE.findall(src):
            variables_mentioned.add(m)
        for m in _SHAPE_RE.findall(src):
            shapes_detected.add(m)
        for m in _CUTOFF_RE.findall(src):
            cutoffs_detected.add(m)

        # Inspección por línea para señales semánticas claras
        for line_no, line in enumerate(lines, start=1):
            low = line.lower()
            if any(k in low for k in ("mu_x", "sd_x", "mu_y", "sd_y", "anom_sd", "standardscaler", "minmaxscaler", "normalize", "normaliza")):
                normalization_signals.append({"cell": idx, "line": line_no, "snippet": line.strip()})
            if any(k in low for k in ("climatology", "clim_all", "clim_trn", "clim[", "clim =")):
                climatology_signals.append({"cell": idx, "line": line_no, "snippet": line.strip()})
            if any(k in low for k in ("static.npz", "st['dem']", 'st["dem"]', "wrf_lats", "wrf_lons", "gfs_lats", "gfs_lons", "slope", "aspect", "self.static", "grid_sample")):
                static_feature_signals.append({"cell": idx, "line": line_no, "snippet": line.strip()})
            if any(k in low for k in ("windows(", "make_windows", "timedelta(hours=", "lag in", "strict")):
                temporal_window_signals.append({"cell": idx, "line": line_no, "snippet": line.strip()})
            if any(k in low for k in ("def predict", "model.eval", "torch.no_grad", "torch.inference_mode", "torch.save", "submission.csv")):
                inference_signals.append({"cell": idx, "line": line_no, "snippet": line.strip()})
            if _ENSEMBLE_HINT_RE.search(line) or _SEED_RE.search(line):
                ensemble_signals.append({"cell": idx, "line": line_no, "snippet": line.strip()})

        try:
            tree = ast.parse(src)
        except SyntaxError:
            unparsed_cells.append(idx)
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                bases = [ast.unparse(b) for b in node.bases] if hasattr(ast, "unparse") else []
                layer_calls = sorted(
                    {
                        _call_name(sub)
                        for sub in ast.walk(node)
                        if isinstance(sub, ast.Call)
                        and any(
                            tok in _call_name(sub)
                            for tok in (
                                "Conv",
                                "LSTM",
                                "GRU",
                                "Linear",
                                "BatchNorm",
                                "GroupNorm",
                                "LayerNorm",
                                "Attention",
                                "Upsample",
                                "Interpolate",
                                "grid_sample",
                                "interpolate",
                                "Parameter",
                            )
                        )
                    }
                )
                methods = [n.name for n in node.body if isinstance(n, ast.FunctionDef)]
                architectures.append(
                    {
                        "cell": idx,
                        "class_name": node.name,
                        "bases": bases,
                        "methods": methods,
                        "layer_primitives": layer_calls,
                    }
                )
            elif isinstance(node, ast.FunctionDef) and node.col_offset == 0:
                args = [a.arg for a in node.args.args]
                functions.append({"cell": idx, "name": node.name, "args": args})

    return {
        "notebook": str(nb_path),
        "executed_during_audit": False,
        "total_cells": len(cells),
        "code_cells": code_cell_count,
        "unparsed_cells": unparsed_cells,
        "architectures": architectures or "NOT_DETECTED_IN_NOTEBOOK",
        "top_level_functions": functions,
        "input_variables_detected": sorted(variables_mentioned) or "NOT_DETECTED_IN_NOTEBOOK",
        "tensor_shapes_detected": sorted(shapes_detected) or "NOT_DETECTED_IN_NOTEBOOK",
        "temporal_cutoffs_detected": sorted(cutoffs_detected) or "NOT_DETECTED_IN_NOTEBOOK",
        "temporal_windows": temporal_window_signals or "NOT_DETECTED_IN_NOTEBOOK",
        "normalization_and_denormalization": normalization_signals or "NOT_DETECTED_IN_NOTEBOOK",
        "climatology": climatology_signals or "NOT_DETECTED_IN_NOTEBOOK",
        "static_features": static_feature_signals or "NOT_DETECTED_IN_NOTEBOOK",
        "inference_and_export": inference_signals or "NOT_DETECTED_IN_NOTEBOOK",
        "seeds_and_ensemble_signals": ensemble_signals or "NOT_DETECTED_IN_NOTEBOOK",
    }


def format_notebook_audit(report: dict[str, Any]) -> str:
    """Formatea un resumen Markdown legible de la auditoría estática del notebook."""
    lines = [
        f"# Auditoría estática de notebook: {Path(report['notebook']).name}",
        "",
        f"- **Celdas ejecutadas durante auditoría:** `False` (solo lectura AST/JSON)",
        f"- **Celdas totales / código:** {report['total_cells']} / {report['code_cells']}",
        f"- **Variables detectadas:** {report['input_variables_detected']}",
        f"- **Formas detectadas:** {report['tensor_shapes_detected']}",
        f"- **Cortes temporales detectados:** {report['temporal_cutoffs_detected']}",
        "",
        "## Arquitecturas detectadas",
    ]
    archs = report["architectures"]
    if isinstance(archs, list):
        for a in archs:
            lines.append(
                f"- Celda {a['cell']}: `class {a['class_name']}({', '.join(a['bases'])})` "
                f"| métodos={a['methods']} | capas={a['layer_primitives']}"
            )
    else:
        lines.append(f"- {archs}")

    for title, key in [
        ("Ventanas temporales", "temporal_windows"),
        ("Normalización / desnormalización", "normalization_and_denormalization"),
        ("Climatología", "climatology"),
        ("Variables estáticas / relieve", "static_features"),
        ("Inferencia / exportación", "inference_and_export"),
        ("Semillas y señales de ensemble", "seeds_and_ensemble_signals"),
    ]:
        lines.append(f"\n## {title}")
        val = report[key]
        if isinstance(val, list):
            for item in val[:15]:
                lines.append(f"- [Celda {item['cell']}:L{item['line']}] `{item['snippet']}`")
            if len(val) > 15:
                lines.append(f"- ... (+{len(val) - 15} líneas adicionales)")
        else:
            lines.append(f"- {val}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audita estáticamente un notebook .ipynb sin ejecutar celdas")
    parser.add_argument("notebook", help="Ruta al archivo .ipynb")
    parser.add_argument("--out-json", default=None, help="Ruta opcional para guardar JSON")
    parser.add_argument("--out-md", default=None, help="Ruta opcional para guardar resumen Markdown")
    args = parser.parse_args(argv)

    report = audit_notebook(args.notebook)
    md = format_notebook_audit(report)

    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.out_md:
        p = Path(args.out_md)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md, encoding="utf-8")

    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
