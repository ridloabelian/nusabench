"""NusaBench 1.0: Reproducible Benchmark & Zero-Leakage Auditor for NusaStack."""

from .auditor import audit_ecosystem, resolve_workspace_root, summarize_ecosystem
from .exporter import export_audit, export_parity, export_summary
from .latex import assert_pure_ascii, escape_latex, format_pct
from .models import AuditReport, BenchmarkSpec, EcosystemReport, MetricSummary, ParityCheckResult
from .parity import verify_ecosystem_parity
from .specs import ECOSYSTEM_SPECS

__version__ = "1.0.0"

__all__ = [
    "AuditReport",
    "BenchmarkSpec",
    "ECOSYSTEM_SPECS",
    "EcosystemReport",
    "MetricSummary",
    "ParityCheckResult",
    "__version__",
    "assert_pure_ascii",
    "audit_ecosystem",
    "escape_latex",
    "export_audit",
    "export_parity",
    "export_summary",
    "format_pct",
    "resolve_workspace_root",
    "summarize_ecosystem",
    "verify_ecosystem_parity",
]
