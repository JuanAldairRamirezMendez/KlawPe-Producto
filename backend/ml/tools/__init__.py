"""Herramientas de recepción, auditoría estática y empaquetado de modelos (P3)."""
from __future__ import annotations

from typing import Any


def __getattr__(name: str) -> Any:
    if name in {"audit_notebook", "format_notebook_audit"}:
        from . import audit_notebook as mod

        return getattr(mod, name)
    if name in {"export_handoff_bundle", "generate_notebook_export_snippet"}:
        from . import export_handoff as mod

        return getattr(mod, name)
    if name in {"format_inspection_report", "inspect_checkpoint"}:
        from . import inspect_checkpoint as mod

        return getattr(mod, name)
    raise AttributeError(f"module 'ml.tools' has no attribute {name!r}")


__all__ = [
    "audit_notebook",
    "export_handoff_bundle",
    "format_inspection_report",
    "format_notebook_audit",
    "generate_notebook_export_snippet",
    "inspect_checkpoint",
]
