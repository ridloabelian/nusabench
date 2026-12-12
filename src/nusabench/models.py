"""Data models for NusaBench benchmark audits, metric summaries, and SHA-256 parity."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class BenchmarkSpec:
    """Declarative specification of a NusaStack benchmark and model evaluation."""

    slug: str
    stage: str
    model_name: str
    version: str
    backbone: str
    dataset_repo: str
    model_repo: str
    gguf_repo: str | None = None
    space_repo: str | None = None
    registry_role: str | None = None
    audit_relpath: str | None = None
    audit_subkey: str | None = None
    eval_relpath: str | None = None
    space_eval_relpath: str | None = None
    secondary_eval_relpath: str | None = None
    checksums_relpaths: tuple[str, ...] = ()
    task_scope: str = ""
    isolation_rule: str = ""
    metric_profile: str = "generic"
    wave: int = 1
    wave6_pending: bool = False
    audit_required_zero_keys: tuple[str, ...] = ()
    audit_required_true_keys: tuple[str, ...] = ()
    expected_test_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AuditReport:
    """Normalized zero-leakage dataset audit for a single benchmark."""

    slug: str
    stage: str
    model_name: str
    dataset_repo: str
    status: str  # "pass" | "fail" | "pending" | "missing"
    source: str
    total_samples: int
    split_counts: dict[str, int] = field(default_factory=dict)
    leakage_checks: dict[str, Any] = field(default_factory=dict)
    real_pii_hits: int | None = None
    test_sha256: str | None = None
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MetricSummary:
    """Normalized Base vs. Fine-Tuned/ONNX evaluation summary for one model."""

    slug: str
    stage: str
    model_name: str
    version: str
    backbone: str
    dataset_repo: str
    model_repo: str
    gguf_repo: str | None
    status: str  # "verified" | "pending" | "missing"
    source: str
    eval_count: int
    base_headline: str
    ft_headline: str
    delta_headline: str
    primary_metric_name: str
    base_primary: float | None = None
    ft_primary: float | None = None
    delta_primary: float | None = None
    indonesian_purity_rate: float | None = None
    non_english_drift_rate: float | None = None
    safety_or_abstention: float | None = None
    false_abstention_rate: float | None = None
    test_sha256: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ParityCheckResult:
    """Single parity verification check (SHA-256, test_sha256, or JSON equality)."""

    slug: str
    check_type: str  # "checksum_file" | "registry_vs_checksum" | "eval_vs_space" | "test_sha256_parity" | "gguf_vs_checksum" | "hub_remote"
    target: str
    status: str  # "pass" | "fail" | "pending" | "missing"
    expected: str | None = None
    actual: str | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EcosystemReport:
    """Complete ecosystem report combining audits, summaries, and parity checks."""

    generated_from: str
    audits: list[AuditReport]
    summaries: list[MetricSummary]
    parity_checks: list[ParityCheckResult]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
