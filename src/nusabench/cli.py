"""Command-line interface for NusaBench 1.0."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .auditor import audit_ecosystem, summarize_ecosystem
from .exporter import export_audit, export_parity, export_summary
from .parity import verify_ecosystem_parity
from .snapshot_gen import write_snapshot


def _write_output(text: str, output_path: str | None) -> None:
    if output_path:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


def _add_common_flags(parser: argparse.ArgumentParser, default_format: str = "markdown") -> None:
    parser.add_argument("--workspace", default=None, help="Path to NusaStack workspace root")
    parser.add_argument(
        "--format",
        choices=("json", "markdown", "csv", "latex"),
        default=default_format,
        help="Output format",
    )
    parser.add_argument("--output", default=None, help="Optional output file path")
    parser.add_argument(
        "--allow-pending",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Allow Wave 6 pending artifacts without failing (default: true)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero immediately on any failed, missing, or disallowed-pending item",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nusabench",
        description="NusaBench 1.0: Reproducible NusaStack zero-leakage benchmark auditor & parity CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Audit zero-leakage dataset isolation across all benchmarks.")
    _add_common_flags(p_audit, default_format="markdown")

    p_summary = sub.add_parser("summary", help="Aggregate Base vs. Fine-Tuned/ONNX evaluation summaries.")
    _add_common_flags(p_summary, default_format="markdown")
    p_summary.add_argument("--stage", default=None, help="Optional filter by stage prefix (e.g. 2.5)")

    p_parity = sub.add_parser("verify-parity", help="Verify SHA-256 and JSON parity across artifacts & registry.")
    _add_common_flags(p_parity, default_format="markdown")
    p_parity.add_argument("--online", action="store_true", help="Also query Hugging Face Hub metadata online")

    p_export = sub.add_parser("export-table", help="Export reproducible tables (benchmarks, cascade, parity, or all).")
    _add_common_flags(p_export, default_format="latex")
    p_export.add_argument(
        "--kind",
        choices=("benchmarks", "cascade", "parity", "all"),
        default="cascade",
        help="Table kind to export",
    )

    p_snap = sub.add_parser("snapshot", help="Refresh bundled verified snapshot from a live workspace.")
    p_snap.add_argument("--workspace", required=True, help="Path to NusaStack workspace root")
    p_snap.add_argument("--output", default=None, help="Destination snapshot JSON path")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "audit":
        reports = audit_ecosystem(
            workspace=args.workspace,
            allow_pending=args.allow_pending,
            strict=False,
        )
        _write_output(export_audit(reports, fmt=args.format), args.output)
        bad = [r for r in reports if r.status in ("fail", "missing") or (not args.allow_pending and r.status == "pending")]
        return 1 if bad else 0

    if args.command == "summary":
        summaries = summarize_ecosystem(
            workspace=args.workspace,
            allow_pending=args.allow_pending,
            strict=False,
        )
        if args.stage:
            summaries = [s for s in summaries if s.stage.startswith(args.stage)]
        _write_output(export_summary(summaries, fmt=args.format), args.output)
        bad = [s for s in summaries if s.status == "missing" or (not args.allow_pending and s.status == "pending")]
        return 1 if (args.strict and bad) else 0

    if args.command == "verify-parity":
        checks = verify_ecosystem_parity(
            workspace=args.workspace,
            allow_pending=args.allow_pending,
            strict=False,
            online=args.online,
        )
        _write_output(export_parity(checks, fmt=args.format), args.output)
        bad = [c for c in checks if c.status in ("fail", "missing") or (not args.allow_pending and c.status == "pending")]
        return 1 if bad else 0

    if args.command == "export-table":
        if args.kind == "benchmarks":
            reports = audit_ecosystem(workspace=args.workspace, allow_pending=args.allow_pending)
            _write_output(export_audit(reports, fmt=args.format), args.output)
        elif args.kind == "cascade":
            summaries = summarize_ecosystem(workspace=args.workspace, allow_pending=args.allow_pending)
            _write_output(export_summary(summaries, fmt=args.format), args.output)
        elif args.kind == "parity":
            checks = verify_ecosystem_parity(workspace=args.workspace, allow_pending=args.allow_pending)
            _write_output(export_parity(checks, fmt=args.format), args.output)
        else:
            reports = audit_ecosystem(workspace=args.workspace, allow_pending=args.allow_pending)
            summaries = summarize_ecosystem(workspace=args.workspace, allow_pending=args.allow_pending)
            checks = verify_ecosystem_parity(workspace=args.workspace, allow_pending=args.allow_pending)
            if args.format == "json":
                payload = {
                    "audits": [r.to_dict() for r in reports],
                    "summaries": [s.to_dict() for s in summaries],
                    "parity": [c.to_dict() for c in checks],
                }
                _write_output(json.dumps(payload, indent=2) + "\n", args.output)
            else:
                combined = "\n".join([
                    export_audit(reports, fmt=args.format),
                    export_summary(summaries, fmt=args.format),
                    export_parity(checks, fmt=args.format),
                ])
                _write_output(combined, args.output)
        return 0

    if args.command == "snapshot":
        dest = write_snapshot(args.workspace, args.output)
        sys.stdout.write(f"Wrote NusaBench snapshot: {dest}\n")
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
