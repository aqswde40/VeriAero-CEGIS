"""Programmatic reporting, publication figures, and rubric compliance for VeriAero-CEGIS v3.2.

All modules in `veriaero.reporting` accept file paths or parsed JSON dictionaries and
NEVER import from `eval_quarantine`.
"""

from __future__ import annotations

from veriaero.reporting.compliance import run_compliance_audit
from veriaero.reporting.figures import render_freeze_figures
from veriaero.reporting.tables import build_freeze_tables

__all__ = [
    "build_freeze_tables",
    "render_freeze_figures",
    "run_compliance_audit",
]
