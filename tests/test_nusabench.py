"""Offline pytest suite for NusaBench 1.0 aggregation, zero-leakage, parity, and LaTeX escaping."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nusabench import (  # noqa: E402
    ECOSYSTEM_SPECS,
    assert_pure_ascii,
    audit_ecosystem,
    escape_latex,
    export_audit,
    export_parity,
    export_summary,
    format_pct,
    summarize_ecosystem,
    verify_ecosystem_parity,
)
from nusabench.cli import main as cli_main  # noqa: E402
from nusabench.latex import format_pp, make_macro  # noqa: E402
from nusabench.models import BenchmarkSpec  # noqa: E402


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_ecosystem_specs_cover_all_15_models_and_evolutions() -> None:
    slugs = {s.slug for s in ECOSYSTEM_SPECS}
    expected = {
        "nusadoc-v1",
        "nusadoc-v2",
        "nusadoc-v3",
        "nusavoice",
        "nusaspeak",
        "tamengnusa",
        "nusadialek",
        "nusarag",
        "nusaagent-v1",
        "nusaagent-v2",
        "nusaedu",
        "nusahukum",
        "nusamed",
        "nusafin",
        "nusacode-v1",
        "nusacode-v2",
        "nusaagri-v1",
        "nusaagri-v2",
        "nusaverif",
        "quantreality",
    }
    assert expected.issubset(slugs)


def test_snapshot_aggregation_and_zero_leakage_offline(tmp_path: Path) -> None:
    # Point workspace to an empty directory so packaged snapshot.json is exercised directly
    audits = audit_ecosystem(workspace=tmp_path, allow_pending=True)
    summaries = summarize_ecosystem(workspace=tmp_path, allow_pending=True)
    checks = verify_ecosystem_parity(workspace=tmp_path, allow_pending=True)

    assert len(audits) == len(ECOSYSTEM_SPECS)
    assert len(summaries) == len(ECOSYSTEM_SPECS)
    assert all(a.status in ("pass", "pending") for a in audits)
    assert all(s.status in ("verified", "pending") for s in summaries)
    assert all(c.status in ("pass", "pending") for c in checks)

    by_slug = {s.slug: s for s in summaries}
    assert by_slug["nusadoc-v3"].ft_primary == pytest.approx(0.9514)
    assert by_slug["nusahukum"].ft_primary == pytest.approx(0.6861)
    assert by_slug["nusamed"].ft_primary == pytest.approx(0.7583)
    assert by_slug["nusafin"].ft_primary == pytest.approx(0.6306)
    assert by_slug["nusacode-v1"].ft_primary == pytest.approx(0.4889)
    assert by_slug["nusaagri-v1"].ft_primary == pytest.approx(0.6056)
    assert by_slug["nusaagent-v1"].ft_primary == pytest.approx(0.9976)


def test_zero_leakage_catches_overlap_and_pii(tmp_path: Path) -> None:
    spec = BenchmarkSpec(
        slug="synthetic-leak",
        stage="99",
        model_name="Synthetic",
        version="1.0.0",
        backbone="Qwen3-8B",
        dataset_repo="ridloabelian/synthetic-bench",
        model_repo="ridloabelian/synthetic-lora",
        audit_relpath="audit.json",
        audit_required_zero_keys=("cross_split_entity_overlap.train_vs_test",),
        audit_required_true_keys=("synthetic_pii_only",),
    )
    audit_file = tmp_path / "audit.json"
    audit_file.write_text(
        json.dumps(
            {
                "total_samples": 100,
                "cross_split_entity_overlap": {"train_vs_test": 2},
                "real_pii_hits": 1,
                "synthetic_pii_only": False,
            }
        ),
        encoding="utf-8",
    )
    reports = audit_ecosystem(workspace=tmp_path, specs=(spec,), snapshot_path=tmp_path / "no_snap.json")
    assert len(reports) == 1
    rep = reports[0]
    assert rep.status == "fail"
    assert len(rep.issues) >= 3
    with pytest.raises(ValueError, match="Zero-leakage audit failed"):
        audit_ecosystem(workspace=tmp_path, specs=(spec,), strict=True, snapshot_path=tmp_path / "no_snap.json")


def test_missing_file_guards(tmp_path: Path) -> None:
    req_spec = BenchmarkSpec(
        slug="required-missing",
        stage="1",
        model_name="MissingModel",
        version="1.0.0",
        backbone="Qwen3-8B",
        dataset_repo="ridloabelian/missing-bench",
        model_repo="ridloabelian/missing-lora",
        audit_relpath="missing/dataset_audit.json",
        eval_relpath="missing/eval_metrics.json",
        wave6_pending=False,
    )
    audits = audit_ecosystem(workspace=tmp_path, specs=(req_spec,), snapshot_path=tmp_path / "no_snap.json")
    assert audits[0].status == "missing"
    summaries = summarize_ecosystem(workspace=tmp_path, specs=(req_spec,), snapshot_path=tmp_path / "no_snap.json")
    assert summaries[0].status == "missing"

    with pytest.raises(FileNotFoundError):
        audit_ecosystem(workspace=tmp_path, specs=(req_spec,), strict=True, snapshot_path=tmp_path / "no_snap.json")

    with pytest.raises(FileNotFoundError):
        summarize_ecosystem(workspace=tmp_path, specs=(req_spec,), strict=True, snapshot_path=tmp_path / "no_snap.json")

    with pytest.raises(FileNotFoundError):
        audit_ecosystem(workspace=tmp_path / "does_not_exist")

    pending_spec = BenchmarkSpec(
        slug="pending-v2",
        stage="2.5-v2",
        model_name="PendingV2",
        version="2.0.0",
        backbone="Qwen3-8B",
        dataset_repo="ridloabelian/pending-v2-bench",
        model_repo="ridloabelian/pending-v2-lora",
        audit_relpath="missing/v2_audit.json",
        eval_relpath="missing/v2_eval.json",
        wave6_pending=True,
    )
    assert audit_ecosystem(workspace=tmp_path, specs=(pending_spec,), allow_pending=True, snapshot_path=tmp_path / "no_snap.json")[0].status == "pending"
    assert audit_ecosystem(workspace=tmp_path, specs=(pending_spec,), allow_pending=False, snapshot_path=tmp_path / "no_snap.json")[0].status == "missing"


def test_parity_verification_pass_and_tamper_detection(tmp_path: Path) -> None:
    (tmp_path / "nusastack/src/nusastack").mkdir(parents=True)
    (tmp_path / "nusadoc").mkdir(parents=True)
    (tmp_path / "model/artifacts").mkdir(parents=True)
    (tmp_path / "model/space").mkdir(parents=True)

    test_sha = "a" * 64
    eval_bytes = json.dumps(
        {
            "version": "1.0.0",
            "test_sha256": test_sha,
            "base": {"overall": {"count": 10, "exact_answer_acc": 0.2, "indonesian_purity_rate": 0.0}},
            "finetuned": {"overall": {"count": 10, "exact_answer_acc": 0.8, "indonesian_purity_rate": 1.0}},
            "gguf": {"q4_k_m": {"filename": "model.gguf", "sha256": "b" * 64}},
        }
    ).encode("utf-8")
    eval_path = tmp_path / "model/artifacts/eval_metrics.json"
    eval_path.write_bytes(eval_bytes)
    space_path = tmp_path / "model/space/eval_metrics.json"
    space_path.write_bytes(eval_bytes)

    audit_path = tmp_path / "model/artifacts/dataset_audit.json"
    audit_path.write_text(json.dumps({"total_samples": 100, "test_sha256": test_sha}), encoding="utf-8")

    eval_sha = _sha256_bytes(eval_bytes)
    cs_path = tmp_path / "model/artifacts/checksums.sha256"
    cs_path.write_text(f"{eval_sha}  eval_metrics.json\n{'b' * 64}  model.gguf\n", encoding="utf-8")

    reg_path = tmp_path / "nusastack/src/nusastack/registry.py"
    reg_path.write_text(
        f'MODEL_SPECS: dict = {{"demo": {{"lora_files": {{"eval_metrics.json": "{eval_sha}"}}, "gguf_files": {{"model.gguf": "{"b" * 64}"}}}}}}\n',
        encoding="utf-8",
    )

    spec = BenchmarkSpec(
        slug="demo",
        stage="2.5",
        model_name="DemoModel",
        version="1.0.0",
        backbone="Qwen3-8B",
        dataset_repo="ridloabelian/demo-bench",
        model_repo="ridloabelian/demo-lora",
        registry_role="demo",
        audit_relpath="model/artifacts/dataset_audit.json",
        eval_relpath="model/artifacts/eval_metrics.json",
        space_eval_relpath="model/space/eval_metrics.json",
        checksums_relpaths=("model/artifacts/checksums.sha256",),
        expected_test_sha256=test_sha,
    )

    ok_checks = verify_ecosystem_parity(workspace=tmp_path, specs=(spec,), strict=True, snapshot_path=tmp_path / "no_snap.json")
    assert all(c.status == "pass" for c in ok_checks)
    assert len(ok_checks) >= 6

    # Now tamper with space_playground/eval_metrics.json and verify parity fails strictly
    space_path.write_text('{"tampered": true}', encoding="utf-8")
    tampered_checks = verify_ecosystem_parity(workspace=tmp_path, specs=(spec,), strict=False, snapshot_path=tmp_path / "no_snap.json")
    assert any(c.check_type == "eval_vs_space" and c.status == "fail" for c in tampered_checks)
    with pytest.raises(ValueError, match="Parity verification failed"):
        verify_ecosystem_parity(workspace=tmp_path, specs=(spec,), strict=True, snapshot_path=tmp_path / "no_snap.json")


def test_latex_escaping_and_pure_ascii_enforcement() -> None:
    raw = r"Model_v2 & 100% #1 $5 {a} ~ ^ \ → × ≥ ≤ — – ·"
    escaped = escape_latex(raw)
    assert assert_pure_ascii(escaped) == escaped
    assert r"\_" in escaped
    assert r"\&" in escaped
    assert r"\%" in escaped
    assert r"\#" in escaped
    assert r"\$" in escaped
    assert r"\{" in escaped and r"\}" in escaped
    assert r"\textasciitilde{}" in escaped
    assert r"\textasciicircum{}" in escaped
    assert r"\textbackslash{}" in escaped
    assert "->" in escaped

    with pytest.raises(ValueError, match="Non-ASCII"):
        assert_pure_ascii("Halo \u2192 Dunia")

    assert format_pct(0.9514) == r"95.14\%"
    assert format_pct(None) == "--"
    assert format_pp(0.2278) == "+22.78 pp"
    assert make_macro("mTestVal", "99.76\\%") == r"\newcommand{\mTestVal}{99.76\%}"


def test_exporters_and_cli_roundtrip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    audits = audit_ecosystem(workspace=tmp_path, allow_pending=True)
    summaries = summarize_ecosystem(workspace=tmp_path, allow_pending=True)
    checks = verify_ecosystem_parity(workspace=tmp_path, allow_pending=True)

    for fn, items in ((export_audit, audits), (export_summary, summaries), (export_parity, checks)):
        tex = fn(items, fmt="latex")
        assert assert_pure_ascii(tex) == tex
        assert r"\toprule" in tex and r"\bottomrule" in tex

        csv_txt = fn(items, fmt="csv")
        rows = list(csv.reader(io.StringIO(csv_txt)))
        assert len(rows) == len(items) + 1

        md_txt = fn(items, fmt="markdown")
        assert "| --- |" in md_txt

    out_tex = tmp_path / "cascade.tex"
    rc = cli_main(["export-table", "--workspace", str(tmp_path), "--kind", "cascade", "--format", "latex", "--output", str(out_tex)])
    assert rc == 0
    assert out_tex.is_file()
    assert assert_pure_ascii(out_tex.read_text(encoding="utf-8"))

    rc_audit = cli_main(["audit", "--workspace", str(tmp_path), "--format", "json", "--allow-pending"])
    assert rc_audit == 0
    captured = json.loads(capsys.readouterr().out)
    assert len(captured) == len(ECOSYSTEM_SPECS)

    rc_sum = cli_main(["summary", "--workspace", str(tmp_path), "--stage", "2.5-Hukum", "--format", "json"])
    assert rc_sum == 0
    sum_rows = json.loads(capsys.readouterr().out)
    assert len(sum_rows) == 1
    assert sum_rows[0]["slug"] == "nusahukum"

    rc_strict_v2 = cli_main(["audit", "--workspace", str(tmp_path), "--format", "json", "--no-allow-pending"])
    assert rc_strict_v2 == 1
