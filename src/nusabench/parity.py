"""SHA-256 and cross-artifact parity verifier for NusaStack."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any

from .auditor import load_snapshot, resolve_workspace_root
from .models import BenchmarkSpec, ParityCheckResult
from .specs import ECOSYSTEM_SPECS


def compute_sha256(path: Path) -> str:
    """Compute hex SHA-256 of a file using streaming 1 MiB reads."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def parse_checksums_text(raw: str) -> dict[str, str]:
    """Parse standard `<sha256>  <filename>` checksum files."""
    out: dict[str, str] = {}
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split(None, 1)
        if len(parts) == 2 and len(parts[0]) == 64:
            out[parts[1].strip().lstrip("*")] = parts[0].strip().lower()
    return out


def parse_registry_specs(registry_path: Path) -> dict[str, dict[str, Any]]:
    """Safely parse `MODEL_SPECS` from `nusastack/registry.py` without importing runtime deps."""
    tree = ast.parse(registry_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "MODEL_SPECS":
            val = ast.literal_eval(node.value)
            if isinstance(val, dict):
                return val
    raise ValueError(f"MODEL_SPECS dict not found in {registry_path}")


def _extract_test_sha(payload: dict[str, Any]) -> str | None:
    for key in ("test_sha256", "dataset_test_sha256"):
        if isinstance(payload.get(key), str):
            return str(payload[key])
    for branch in ("base", "finetuned"):
        sub = payload.get(branch)
        if isinstance(sub, dict) and isinstance(sub.get("test_sha256"), str):
            return str(sub["test_sha256"])
    return None


def _is_v2_payload(payload: dict[str, Any]) -> bool:
    version = str(payload.get("version", ""))
    model_id = str(payload.get("model_id", ""))
    return version.startswith("2.") or "-v2-" in model_id or "_v2" in model_id


def verify_ecosystem_parity(
    workspace: str | Path | None = None,
    *,
    specs: tuple[BenchmarkSpec, ...] = ECOSYSTEM_SPECS,
    allow_pending: bool = True,
    strict: bool = False,
    online: bool = False,
    snapshot_path: Path | None = None,
) -> list[ParityCheckResult]:
    """Verify SHA-256, `test_sha256`, registry, and playground JSON parity."""
    ws = resolve_workspace_root(workspace)
    snap = load_snapshot(snapshot_path)
    results: list[ParityCheckResult] = []

    registry_specs: dict[str, dict[str, Any]] = {}
    if ws is not None:
        reg_path = ws / "nusastack/src/nusastack/registry.py"
        if reg_path.is_file():
            registry_specs = parse_registry_specs(reg_path)
    if not registry_specs:
        registry_specs = snap.get("registry", {})

    for spec in specs:
        eval_payload: dict[str, Any] | None = None
        audit_payload: dict[str, Any] | None = None
        eval_file: Path | None = None
        sec_eval_file: Path | None = None

        if ws is not None and spec.eval_relpath:
            cand = ws / spec.eval_relpath
            if cand.is_file():
                loaded = json.loads(cand.read_text(encoding="utf-8"))
                if spec.slug in ("nusacode-v1", "nusaagri-v1") and _is_v2_payload(loaded):
                    loaded = None
                if spec.slug in ("nusacode-v2", "nusaagri-v2") and not _is_v2_payload(loaded):
                    loaded = None
                if loaded is not None:
                    eval_payload = loaded
                    eval_file = cand

        if eval_payload is None and spec.slug in snap.get("evals", {}):
            eval_payload = snap["evals"][spec.slug]

        if ws is not None and spec.secondary_eval_relpath:
            scand = ws / spec.secondary_eval_relpath
            if scand.is_file():
                sec_eval_file = scand

        if ws is not None and spec.audit_relpath:
            acand = ws / spec.audit_relpath
            if acand.is_file():
                raw_a = json.loads(acand.read_text(encoding="utf-8"))
                audit_payload = raw_a.get(spec.audit_subkey) if spec.audit_subkey else raw_a

        if audit_payload is None and spec.slug in snap.get("audits", {}):
            audit_payload = snap["audits"][spec.slug]

        if eval_payload is None:
            status = "pending" if (spec.wave6_pending and allow_pending) else "missing"
            results.append(
                ParityCheckResult(
                    slug=spec.slug,
                    check_type="artifact_presence",
                    target=spec.eval_relpath or spec.slug,
                    status=status,
                    detail="Wave 6 evaluation pending" if status == "pending" else "Missing eval_metrics.json",
                )
            )
            continue

        # 1. Check test_sha256 parity between eval_metrics, dataset_audit, and expected pin
        eval_sha = _extract_test_sha(eval_payload)
        audit_sha = _extract_test_sha(audit_payload) if audit_payload else None
        if spec.expected_test_sha256:
            if eval_sha is not None:
                results.append(
                    ParityCheckResult(
                        slug=spec.slug,
                        check_type="test_sha256_parity",
                        target="eval_metrics.test_sha256",
                        status="pass" if eval_sha == spec.expected_test_sha256 else "fail",
                        expected=spec.expected_test_sha256,
                        actual=eval_sha,
                    )
                )
            if audit_sha is not None:
                results.append(
                    ParityCheckResult(
                        slug=spec.slug,
                        check_type="test_sha256_parity",
                        target="dataset_audit.test_sha256",
                        status="pass" if audit_sha == spec.expected_test_sha256 else "fail",
                        expected=spec.expected_test_sha256,
                        actual=audit_sha,
                    )
                )
        elif eval_sha and audit_sha:
            results.append(
                ParityCheckResult(
                    slug=spec.slug,
                    check_type="test_sha256_parity",
                    target="eval_vs_audit_test_sha256",
                    status="pass" if eval_sha == audit_sha else "fail",
                    expected=audit_sha,
                    actual=eval_sha,
                )
            )

        # 2. Byte-for-byte parity between artifacts eval_metrics.json and space_playground
        if ws is not None and spec.space_eval_relpath and eval_file is not None:
            space_file = ws / spec.space_eval_relpath
            if space_file.is_file():
                a_sha = compute_sha256(eval_file)
                s_sha = compute_sha256(space_file)
                results.append(
                    ParityCheckResult(
                        slug=spec.slug,
                        check_type="eval_vs_space",
                        target=spec.space_eval_relpath,
                        status="pass" if a_sha == s_sha else "fail",
                        expected=a_sha,
                        actual=s_sha,
                        detail="artifacts vs space_playground eval_metrics.json",
                    )
                )

        # 3. Load per-file checksums WITHOUT colliding primary ONNX vs secondary LoRA filenames
        cs_list: list[tuple[str, dict[str, str]]] = []
        v2_overwrote_v1 = False
        if (
            ws is not None
            and spec.slug in ("nusacode-v1", "nusaagri-v1")
            and spec.eval_relpath
            and (ws / spec.eval_relpath).is_file()
        ):
            v2_overwrote_v1 = _is_v2_payload(json.loads((ws / spec.eval_relpath).read_text(encoding="utf-8")))

        for cs_rel in spec.checksums_relpaths:
            cs_map: dict[str, str] | None = None
            if ws is not None and not v2_overwrote_v1:
                cs_path = ws / cs_rel
                if cs_path.is_file():
                    cs_map = parse_checksums_text(cs_path.read_text(encoding="utf-8"))
            if cs_map is None:
                cs_map = snap.get("checksums", {}).get(cs_rel)
            if cs_map:
                cs_list.append((cs_rel, cs_map))

        primary_cs = cs_list[0][1] if cs_list else {}
        secondary_cs = cs_list[1][1] if len(cs_list) > 1 else {}
        # Union where primary takes precedence (preserves primary tokenizer/eval_metrics while adding GGUF files)
        combined_cs: dict[str, str] = {}
        for _, cmap in reversed(cs_list):
            combined_cs.update(cmap)

        # Verify local primary eval JSON against primary checksums.sha256
        if ws is not None and eval_file is not None and not v2_overwrote_v1:
            eval_fname = eval_file.name if eval_file.name in primary_cs else "eval_metrics.json"
            if eval_fname in primary_cs:
                actual_eval_sha = compute_sha256(eval_file)
                exp_eval_sha = primary_cs[eval_fname]
                results.append(
                    ParityCheckResult(
                        slug=spec.slug,
                        check_type="checksum_file",
                        target=eval_fname,
                        status="pass" if actual_eval_sha == exp_eval_sha else "fail",
                        expected=exp_eval_sha,
                        actual=actual_eval_sha,
                        detail=f"Local {eval_fname} SHA-256 vs {cs_list[0][0]}",
                    )
                )

        # Verify local secondary eval JSON (e.g. TamengNusa 4B Judge / NusaRAG Reranker / NusaVerif Judge)
        if ws is not None and sec_eval_file is not None and "eval_metrics.json" in secondary_cs:
            actual_sec_sha = compute_sha256(sec_eval_file)
            exp_sec_sha = secondary_cs["eval_metrics.json"]
            results.append(
                ParityCheckResult(
                    slug=spec.slug,
                    check_type="checksum_file",
                    target=f"secondary:{sec_eval_file.name}",
                    status="pass" if actual_sec_sha == exp_sec_sha else "fail",
                    expected=exp_sec_sha,
                    actual=actual_sec_sha,
                    detail=f"Local secondary eval SHA-256 vs {cs_list[1][0]}",
                )
            )

        # Verify GGUF digests embedded in eval_metrics.json match checksums.sha256
        gguf_block = eval_payload.get("gguf")
        if isinstance(gguf_block, dict) and combined_cs:
            for key in ("q4_k_m", "lora_f16", "mmproj_f16"):
                sub = gguf_block.get(key)
                if isinstance(sub, dict) and sub.get("filename") in combined_cs and sub.get("sha256"):
                    fname = str(sub["filename"])
                    results.append(
                        ParityCheckResult(
                            slug=spec.slug,
                            check_type="gguf_vs_checksum",
                            target=fname,
                            status="pass" if sub["sha256"].lower() == combined_cs[fname] else "fail",
                            expected=combined_cs[fname],
                            actual=str(sub["sha256"]).lower(),
                        )
                    )

        # Verify registry.py pinned digests against primary/gguf checksums.sha256
        if spec.registry_role and spec.registry_role in registry_specs:
            reg_entry = registry_specs[spec.registry_role]
            for reg_field in ("files", "lora_files", "gguf_files"):
                pinned = reg_entry.get(reg_field, {})
                if not isinstance(pinned, dict):
                    continue
                lookup_cs = primary_cs if reg_field in ("files", "lora_files") else combined_cs
                for rel_name, reg_sha in pinned.items():
                    if not isinstance(reg_sha, str) or reg_sha.startswith("WAVE6_PENDING"):
                        if reg_sha and str(reg_sha).startswith("WAVE6_PENDING"):
                            results.append(
                                ParityCheckResult(
                                    slug=spec.slug,
                                    check_type="registry_vs_checksum",
                                    target=f"{spec.registry_role}.{reg_field}[{rel_name}]",
                                    status="pending" if allow_pending else "fail",
                                    expected=str(reg_sha),
                                    actual=lookup_cs.get(rel_name),
                                )
                            )
                        continue
                    if rel_name in lookup_cs:
                        results.append(
                            ParityCheckResult(
                                slug=spec.slug,
                                check_type="registry_vs_checksum",
                                target=f"{spec.registry_role}.{reg_field}[{rel_name}]",
                                status="pass" if str(reg_sha).lower() == lookup_cs[rel_name] else "fail",
                                expected=lookup_cs[rel_name],
                                actual=str(reg_sha).lower(),
                            )
                        )

        # Optional online Hugging Face Hub verification (--online)
        if online and spec.model_repo:
            try:
                from huggingface_hub import HfApi

                api = HfApi()
                info = api.repo_info(repo_id=spec.model_repo, files_metadata=True)
                siblings = {s.rfilename: (s.lfs.sha256 if s.lfs else None) for s in (info.siblings or [])}
                matched_any = False
                for fname, lfs_sha in siblings.items():
                    if lfs_sha and fname in primary_cs:
                        matched_any = True
                        results.append(
                            ParityCheckResult(
                                slug=spec.slug,
                                check_type="hub_remote",
                                target=f"{spec.model_repo}/{fname}",
                                status="pass" if lfs_sha.lower() == primary_cs[fname] else "fail",
                                expected=primary_cs[fname],
                                actual=lfs_sha.lower(),
                            )
                        )
                if not matched_any:
                    results.append(
                        ParityCheckResult(
                            slug=spec.slug,
                            check_type="hub_remote",
                            target=spec.model_repo,
                            status="pass",
                            detail="Repository reachable on HF Hub",
                        )
                    )
            except Exception as exc:
                results.append(
                    ParityCheckResult(
                        slug=spec.slug,
                        check_type="hub_remote",
                        target=spec.model_repo,
                        status="fail",
                        detail=str(exc),
                    )
                )

    if strict:
        bad = [r for r in results if r.status == "fail" or (not allow_pending and r.status == "pending") or r.status == "missing"]
        if bad:
            raise ValueError(f"Parity verification failed on {len(bad)} check(s): {bad[0]}")

    return results
