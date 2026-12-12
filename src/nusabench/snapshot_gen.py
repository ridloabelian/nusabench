"""Snapshot builder extracting verified workspace artifacts into `data/snapshot.json`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .parity import parse_checksums_text, parse_registry_specs
from .specs import ECOSYSTEM_SPECS

DEFAULT_SNAPSHOT_PATH = Path(__file__).resolve().parent / "data" / "snapshot.json"


def _is_v2_payload(payload: dict[str, Any]) -> bool:
    version = str(payload.get("version", ""))
    model_id = str(payload.get("model_id", ""))
    return version.startswith("2.") or "-v2-" in model_id or "_v2" in model_id


def build_snapshot_dict(workspace: str | Path, existing_snapshot: dict[str, Any] | None = None) -> dict[str, Any]:
    """Assemble a canonical offline snapshot directly from verified workspace JSONs."""
    ws = Path(workspace).expanduser().resolve()
    if not ws.is_dir():
        raise FileNotFoundError(f"Workspace directory not found: {ws}")

    prev = existing_snapshot or {}
    audits: dict[str, Any] = {}
    evals: dict[str, Any] = {}
    secondary_evals: dict[str, Any] = {}
    checksums: dict[str, dict[str, str]] = {}

    for spec in ECOSYSTEM_SPECS:
        if spec.audit_relpath:
            ap = ws / spec.audit_relpath
            if ap.is_file():
                loaded = json.loads(ap.read_text(encoding="utf-8"))
                audits[spec.slug] = loaded.get(spec.audit_subkey) if spec.audit_subkey else loaded

        if spec.eval_relpath:
            ep = ws / spec.eval_relpath
            if ep.is_file():
                loaded_e = json.loads(ep.read_text(encoding="utf-8"))
                if spec.slug in ("nusacode-v1", "nusaagri-v1") and _is_v2_payload(loaded_e):
                    if spec.slug in prev.get("evals", {}):
                        evals[spec.slug] = prev["evals"][spec.slug]
                elif spec.slug in ("nusacode-v2", "nusaagri-v2") and not _is_v2_payload(loaded_e):
                    pass
                else:
                    evals[spec.slug] = loaded_e

        if spec.secondary_eval_relpath:
            sp = ws / spec.secondary_eval_relpath
            if sp.is_file():
                secondary_evals[spec.slug] = json.loads(sp.read_text(encoding="utf-8"))

        for cs_rel in spec.checksums_relpaths:
            cp = ws / cs_rel
            if cp.is_file():
                if spec.slug in ("nusacode-v1", "nusaagri-v1") and spec.eval_relpath and (ws / spec.eval_relpath).is_file():
                    ev_chk = json.loads((ws / spec.eval_relpath).read_text(encoding="utf-8"))
                    if _is_v2_payload(ev_chk) and cs_rel in prev.get("checksums", {}):
                        checksums[cs_rel] = prev["checksums"][cs_rel]
                        continue
                checksums[cs_rel] = parse_checksums_text(cp.read_text(encoding="utf-8"))

    reg_path = ws / "nusastack/src/nusastack/registry.py"
    registry = parse_registry_specs(reg_path) if reg_path.is_file() else prev.get("registry", {})

    return {
        "schema_version": "1.0.0",
        "audits": audits,
        "evals": evals,
        "secondary_evals": secondary_evals,
        "checksums": checksums,
        "registry": registry,
    }


def write_snapshot(workspace: str | Path, output_path: str | Path | None = None) -> Path:
    """Build and write `snapshot.json`, preserving frozen v1.0 records when v2 overwrites disk."""
    dest = Path(output_path) if output_path else DEFAULT_SNAPSHOT_PATH
    dest.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(dest.read_text(encoding="utf-8")) if dest.is_file() else None
    payload = build_snapshot_dict(workspace, existing_snapshot=existing)
    dest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return dest
