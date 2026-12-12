"""Reproducible JSON, Markdown, CSV, and pure-ASCII LaTeX exporters."""

from __future__ import annotations

import csv
import io
import json
from typing import Iterable

from .latex import assert_pure_ascii, escape_latex
from .models import AuditReport, MetricSummary, ParityCheckResult


def _csv_dump(headers: list[str], rows: list[list[str]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(rows)
    return buf.getvalue()


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        safe = [str(cell).replace("|", "\\|").replace("\n", " ") for cell in row]
        lines.append("| " + " | ".join(safe) + " |")
    return "\n".join(lines) + "\n"


def export_audit(reports: Iterable[AuditReport], fmt: str = "markdown") -> str:
    """Serialize benchmark audit reports to `json`, `markdown`, `csv`, or `latex`."""
    items = list(reports)
    if fmt == "json":
        return json.dumps([r.to_dict() for r in items], indent=2) + "\n"

    headers = ["Slug", "Stage", "Dataset", "Status", "Samples", "Real PII", "Issues"]
    rows = [
        [
            r.slug,
            r.stage,
            r.dataset_repo,
            r.status.upper(),
            str(r.total_samples),
            str(r.real_pii_hits) if r.real_pii_hits is not None else "n/a",
            str(len(r.issues)),
        ]
        for r in items
    ]
    if fmt == "csv":
        return _csv_dump(headers, rows)
    if fmt == "markdown":
        return _md_table(headers, rows)
    if fmt == "latex":
        body = "\n".join(
            f"\\texttt{{{escape_latex(r.slug)}}} & {escape_latex(r.stage)} & "
            f"\\texttt{{{escape_latex(r.dataset_repo)}}} & {escape_latex(r.status.upper())} & "
            f"{r.total_samples:,} & {escape_latex(str(r.real_pii_hits) if r.real_pii_hits is not None else '--')} \\\\"
            for r in items
        )
        tex = "\n".join([
            r"\begin{table*}[t]",
            r"\centering",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabularx}{\textwidth}{@{}ll>{\raggedright\arraybackslash}Xlrr@{}}",
            r"\toprule",
            r"\textbf{Benchmark} & \textbf{Stage} & \textbf{HF Dataset} & \textbf{Status} & \textbf{Samples} & \textbf{Real PII} \\",
            r"\midrule",
            body,
            r"\bottomrule",
            r"\end{tabularx}",
            r"\caption{NusaBench 1.0 zero-leakage benchmark audit across all NusaStack datasets.}",
            r"\label{tab:nusabench_audit}",
            r"\end{table*}",
            "",
        ])
        return assert_pure_ascii(tex, "export_audit.latex")
    raise ValueError(f"Unsupported format: {fmt!r}")


def export_summary(summaries: Iterable[MetricSummary], fmt: str = "markdown") -> str:
    """Serialize model metric summaries to `json`, `markdown`, `csv`, or `latex`."""
    items = list(summaries)
    if fmt == "json":
        return json.dumps([s.to_dict() for s in items], indent=2) + "\n"

    headers = ["Stage", "Model", "Status", "Eval n", "Untuned Base", "NusaStack FT/ONNX", "Delta"]
    rows = [
        [s.stage, s.model_name, s.status.upper(), str(s.eval_count), s.base_headline, s.ft_headline, s.delta_headline]
        for s in items
    ]
    if fmt == "csv":
        return _csv_dump(headers, rows)
    if fmt == "markdown":
        return _md_table(headers, rows)
    if fmt == "latex":
        body = "\n".join(
            f"{escape_latex(s.stage)} & \\textbf{{{escape_latex(s.model_name)}}} & "
            f"{s.eval_count} & {escape_latex(s.base_headline)} & "
            f"\\textbf{{{escape_latex(s.ft_headline)}}} & {escape_latex(s.delta_headline)} \\\\"
            for s in items
        )
        tex = "\n".join([
            r"\begin{table*}[t]",
            r"\centering",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabularx}{\textwidth}{@{}llr>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}Xl@{}}",
            r"\toprule",
            r"\textbf{Stage} & \textbf{Model} & \textbf{Eval ($n$)} & \textbf{Untuned Base} & \textbf{NusaStack FT / ONNX} & \textbf{Delta} \\",
            r"\midrule",
            body,
            r"\bottomrule",
            r"\end{tabularx}",
            r"\caption{Reproducible NusaBench 1.0 evaluation summary across the full NusaStack ecosystem.}",
            r"\label{tab:nusabench_summary}",
            r"\end{table*}",
            "",
        ])
        return assert_pure_ascii(tex, "export_summary.latex")
    raise ValueError(f"Unsupported format: {fmt!r}")


def export_parity(checks: Iterable[ParityCheckResult], fmt: str = "markdown") -> str:
    """Serialize parity checks to `json`, `markdown`, `csv`, or `latex`."""
    items = list(checks)
    if fmt == "json":
        return json.dumps([c.to_dict() for c in items], indent=2) + "\n"

    headers = ["Slug", "Check Type", "Target", "Status", "Expected", "Actual"]
    rows = [
        [
            c.slug,
            c.check_type,
            c.target,
            c.status.upper(),
            (c.expected or "")[:16],
            (c.actual or "")[:16],
        ]
        for c in items
    ]
    if fmt == "csv":
        return _csv_dump(headers, rows)
    if fmt == "markdown":
        return _md_table(headers, rows)
    if fmt == "latex":
        body = "\n".join(
            f"\\texttt{{{escape_latex(c.slug)}}} & {escape_latex(c.check_type)} & "
            f"\\texttt{{{escape_latex(c.target)}}} & {escape_latex(c.status.upper())} & "
            f"\\texttt{{{escape_latex((c.expected or '--')[:12])}}} \\\\"
            for c in items
        )
        tex = "\n".join([
            r"\begin{table*}[t]",
            r"\centering",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabularx}{\textwidth}{@{}ll>{\raggedright\arraybackslash}Xll@{}}",
            r"\toprule",
            r"\textbf{Model} & \textbf{Check} & \textbf{Target} & \textbf{Status} & \textbf{SHA-256 Prefix} \\",
            r"\midrule",
            body,
            r"\bottomrule",
            r"\end{tabularx}",
            r"\caption{SHA-256 and cross-artifact parity audit generated by NusaBench 1.0.}",
            r"\label{tab:nusabench_parity}",
            r"\end{table*}",
            "",
        ])
        return assert_pure_ascii(tex, "export_parity.latex")
    raise ValueError(f"Unsupported format: {fmt!r}")
