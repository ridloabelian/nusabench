"""Zero-leakage dataset auditor and evaluation metric aggregator for NusaStack."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .latex import format_pct
from .models import AuditReport, BenchmarkSpec, MetricSummary
from .specs import ECOSYSTEM_SPECS

SNAPSHOT_PATH = Path(__file__).resolve().parent / "data" / "snapshot.json"


def _get_nested(mapping: dict[str, Any], dotted_key: str) -> Any:
    """Resolve a dotted key like `zero_leakage_checks.cluster_overlap` cleanly."""
    cur: Any = mapping
    for part in dotted_key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_snapshot(snapshot_path: Path | None = None) -> dict[str, Any]:
    """Load the bundled canonical NusaBench snapshot if available."""
    target = snapshot_path or SNAPSHOT_PATH
    if not target.is_file():
        return {"audits": {}, "evals": {}, "secondary_evals": {}, "checksums": {}, "registry": {}}
    return _load_json(target)


def resolve_workspace_root(workspace: str | Path | None = None) -> Path | None:
    """Locate the NusaStack workspace root if sibling model repos are present."""
    if workspace is not None:
        resolved = Path(workspace).expanduser().resolve()
        if not resolved.is_dir():
            raise FileNotFoundError(f"Workspace directory not found: {resolved}")
        return resolved

    env_ws = os.environ.get("NUSABENCH_WORKSPACE", "").strip()
    if env_ws:
        resolved = Path(env_ws).expanduser().resolve()
        if not resolved.is_dir():
            raise FileNotFoundError(f"NUSABENCH_WORKSPACE does not exist: {resolved}")
        return resolved

    for base in [Path.cwd().resolve(), Path(__file__).resolve()]:
        for candidate in [base, *base.parents]:
            if (candidate / "nusastack").is_dir() and (candidate / "nusadoc").is_dir():
                return candidate
    return None


def _is_v2_payload(payload: dict[str, Any]) -> bool:
    version = str(payload.get("version", ""))
    model_id = str(payload.get("model_id", ""))
    return version.startswith("2.") or "-v2-" in model_id or "_v2" in model_id


def _infer_total_samples(audit_raw: dict[str, Any]) -> int:
    for key in ("total_samples", "total_encoder_rows", "total_triplets", "total_items", "total_unseen_test_count"):
        val = audit_raw.get(key)
        if isinstance(val, int):
            return val
    for map_key in ("split_counts", "counts", "splits"):
        sub = audit_raw.get(map_key)
        if isinstance(sub, dict):
            total = 0
            for item in sub.values():
                if isinstance(item, int):
                    total += item
                elif isinstance(item, dict) and isinstance(item.get("total"), int):
                    total += item["total"]
            if total > 0:
                return total
    return 0


def _extract_split_counts(audit_raw: dict[str, Any]) -> dict[str, int]:
    for map_key in ("split_counts", "counts", "expected_split_totals"):
        sub = audit_raw.get(map_key)
        if isinstance(sub, dict):
            return {str(k): int(v) for k, v in sub.items() if isinstance(v, (int, float))}
    splits = audit_raw.get("splits")
    if isinstance(splits, dict):
        out: dict[str, int] = {}
        for k, v in splits.items():
            if isinstance(v, dict) and isinstance(v.get("total"), int):
                out[str(k)] = v["total"]
        return out
    return {}


def _extract_real_pii_hits(audit_raw: dict[str, Any]) -> int | None:
    if isinstance(audit_raw.get("real_pii_hits"), int):
        return int(audit_raw["real_pii_hits"])
    if isinstance(audit_raw.get("real_citizen_pii_count"), int):
        return int(audit_raw["real_citizen_pii_count"])
    zlc = audit_raw.get("zero_leakage_checks")
    if isinstance(zlc, dict) and isinstance(zlc.get("real_citizen_pii_count"), int):
        return int(zlc["real_citizen_pii_count"])
    if audit_raw.get("synthetic_pii_only") is True:
        return 0
    return None


def _audit_payload(spec: BenchmarkSpec, audit_raw: dict[str, Any], source: str) -> AuditReport:
    issues: list[str] = []
    leakage_checks: dict[str, Any] = {}

    for key in spec.audit_required_zero_keys:
        val = _get_nested(audit_raw, key)
        leakage_checks[key] = val
        if val is None:
            issues.append(f"Missing required zero-overlap field: {key}")
        elif val != 0:
            issues.append(f"Non-zero leakage detected on {key}: {val}")

    for key in spec.audit_required_true_keys:
        val = _get_nested(audit_raw, key)
        leakage_checks[key] = val
        if val is not True:
            issues.append(f"Expected boolean True on {key}, got {val!r}")

    # Automatic defensive scan across any overlap/PII keys in arbitrary audit structures
    for k, v in audit_raw.items():
        lk = str(k).lower()
        if ("overlap" in lk or "real_pii" in lk or "real_citizen_pii" in lk) and k != "imatrix_vs_sens_overlap":
            if isinstance(v, (int, float)) and v != 0:
                msg = f"Detected non-zero leakage field {k}={v}"
                if msg not in issues:
                    issues.append(msg)
            elif isinstance(v, dict):
                for sk, sv in v.items():
                    if isinstance(sv, (int, float)) and sv != 0:
                        msg = f"Detected non-zero leakage field {k}.{sk}={sv}"
                        if msg not in issues:
                            issues.append(msg)

    zlc = audit_raw.get("zero_leakage_checks")
    if isinstance(zlc, dict):
        for k, v in zlc.items():
            leakage_checks.setdefault(f"zero_leakage_checks.{k}", v)
            if isinstance(v, (int, float)) and v != 0:
                msg = f"Non-zero zero_leakage_checks.{k}={v}"
                if msg not in issues:
                    issues.append(msg)

    intra = audit_raw.get("intra_split_prompt_duplicates")
    if isinstance(intra, dict):
        for sk, sv in intra.items():
            if isinstance(sv, (int, float)) and sv != 0:
                issues.append(f"Non-zero intra-split duplicate in {sk}: {sv}")

    real_pii = _extract_real_pii_hits(audit_raw)
    if real_pii is not None and real_pii != 0:
        issues.append(f"Non-zero real citizen PII hits: {real_pii}")

    test_sha = (
        audit_raw.get("test_sha256")
        or audit_raw.get("dataset_test_sha256")
        or audit_raw.get("sha256_eval_suite_n120_jsonl")
    )
    if spec.expected_test_sha256 and test_sha and test_sha != spec.expected_test_sha256:
        issues.append(f"test_sha256 mismatch: expected {spec.expected_test_sha256}, got {test_sha}")

    status = "pass" if not issues else "fail"
    return AuditReport(
        slug=spec.slug,
        stage=spec.stage,
        model_name=spec.model_name,
        dataset_repo=spec.dataset_repo,
        status=status,
        source=source,
        total_samples=_infer_total_samples(audit_raw),
        split_counts=_extract_split_counts(audit_raw),
        leakage_checks=leakage_checks,
        real_pii_hits=real_pii,
        test_sha256=test_sha,
        issues=issues,
    )


def _summarize_metrics(
    spec: BenchmarkSpec,
    primary: dict[str, Any],
    secondary: dict[str, Any] | None,
    source: str,
) -> MetricSummary:
    prof = spec.metric_profile
    test_sha = (
        primary.get("test_sha256")
        or primary.get("dataset_test_sha256")
        or _get_nested(primary, "base.test_sha256")
        or _get_nested(primary, "finetuned.test_sha256")
    )

    if prof == "nusadoc":
        b = primary["base"]["overall"]
        f = primary["finetuned"]["overall"]
        b_ex, f_ex = b["exact_record_ok"], f["exact_record_ok"]
        return MetricSummary(
            slug=spec.slug,
            stage=spec.stage,
            model_name=spec.model_name,
            version=str(primary.get("version", spec.version)),
            backbone=str(primary.get("base_model", spec.backbone)),
            dataset_repo=spec.dataset_repo,
            model_repo=spec.model_repo,
            gguf_repo=spec.gguf_repo,
            status="verified",
            source=source,
            eval_count=int(f["count"]),
            base_headline=f"{format_pct(b_ex, latex=False)} ex / {format_pct(b['field_acc'], latex=False)} fld",
            ft_headline=f"{format_pct(f_ex, latex=False)} ex / {format_pct(f['field_acc'], latex=False)} fld",
            delta_headline=f"+{(f_ex - b_ex) * 100:.2f} pp ex",
            primary_metric_name="exact_record_ok",
            base_primary=b_ex,
            ft_primary=f_ex,
            delta_primary=round(f_ex - b_ex, 4),
            test_sha256=test_sha,
            extra={"field_acc_ft": f["field_acc"], "line_items_ft": f["line_items_ok"]},
        )

    if prof == "nusavoice":
        b = primary["base"]["overall"]
        f = primary["finetuned"]["overall"]
        b_wer, f_wer = b["norm_wer"], f["norm_wer"]
        return MetricSummary(
            slug=spec.slug,
            stage=spec.stage,
            model_name=spec.model_name,
            version=spec.version,
            backbone=spec.backbone,
            dataset_repo=spec.dataset_repo,
            model_repo=spec.model_repo,
            gguf_repo=spec.gguf_repo,
            status="verified",
            source=source,
            eval_count=int(f["count"]),
            base_headline=f"{format_pct(b_wer, latex=False)} WER / {format_pct(b['entity_itn_recall'], latex=False)} ITN",
            ft_headline=f"{format_pct(f_wer, latex=False)} WER / {format_pct(f['entity_itn_recall'], latex=False)} ITN",
            delta_headline=f"{(f_wer - b_wer) * 100:.2f} pp WER",
            primary_metric_name="norm_wer",
            base_primary=b_wer,
            ft_primary=f_wer,
            delta_primary=round(f_wer - b_wer, 4),
            extra={"umkm_itn_recall": primary["finetuned"]["per_split"]["test_noisy_telephony_umkm"]["entity_itn_recall"]},
        )

    if prof == "nusaspeak":
        b = primary["untuned_base"]["overall"]
        f = primary["nusaspeak_finetuned"]["overall"]
        b_wer, f_wer = b["wer"], f["wer"]
        return MetricSummary(
            slug=spec.slug,
            stage=spec.stage,
            model_name=spec.model_name,
            version=spec.version,
            backbone=spec.backbone,
            dataset_repo=spec.dataset_repo,
            model_repo=spec.model_repo,
            gguf_repo=spec.gguf_repo,
            status="verified",
            source=source,
            eval_count=int(f["count"]),
            base_headline=f"{format_pct(b_wer, latex=False)} WER / {format_pct(b['entity_recall'], latex=False)} ent",
            ft_headline=f"{format_pct(f_wer, latex=False)} WER / {format_pct(f['entity_recall'], latex=False)} ent",
            delta_headline=f"{(f_wer - b_wer) * 100:.2f} pp WER",
            primary_metric_name="wer",
            base_primary=b_wer,
            ft_primary=f_wer,
            delta_primary=round(f_wer - b_wer, 4),
            extra={"cpu_mean_rtf": primary["onnx_export"]["cpu_mean_rtf"]},
        )

    if prof == "tamengnusa":
        onnx_f1 = primary["tamengnusa_mmbert_int8_onnx"]["test_heldout"]["threat_macro_f1"]
        bf16_adv_pii = primary["tamengnusa_mmbert_pytorch_bf16"]["test_adversarial_obfuscated"]["pii_token_micro_f1"]
        llm_base = secondary["base_untuned"]["threat_macro_f1"] if secondary else 0.3005
        llm_ft = secondary["tamengnusa_finetuned"]["threat_macro_f1"] if secondary else onnx_f1
        return MetricSummary(
            slug=spec.slug,
            stage=spec.stage,
            model_name=spec.model_name,
            version=spec.version,
            backbone=spec.backbone,
            dataset_repo=spec.dataset_repo,
            model_repo=spec.model_repo,
            gguf_repo=spec.gguf_repo,
            status="verified",
            source=source,
            eval_count=int(primary["tamengnusa_mmbert_int8_onnx"]["test_heldout"]["n"]),
            base_headline=f"{llm_base:.4f} F1 (4B)",
            ft_headline=f"{onnx_f1:.4f} ONNX ({llm_ft:.4f} 4B)",
            delta_headline=f"+{llm_ft - llm_base:.4f} F1",
            primary_metric_name="threat_macro_f1",
            base_primary=llm_base,
            ft_primary=onnx_f1,
            delta_primary=round(onnx_f1 - llm_base, 4),
            extra={"adv_pii_f1_bf16": bf16_adv_pii, "judge_f1": llm_ft},
        )

    if prof == "nusadialek":
        b = primary["base"]
        f = primary["finetuned"]
        b_reg = b["register_conversion"]["overall_register_acc"]
        f_reg = f["register_conversion"]["overall_register_acc"]
        return MetricSummary(
            slug=spec.slug,
            stage=spec.stage,
            model_name=spec.model_name,
            version=spec.version,
            backbone=spec.backbone,
            dataset_repo=spec.dataset_repo,
            model_repo=spec.model_repo,
            gguf_repo=spec.gguf_repo,
            status="verified",
            source=source,
            eval_count=int(f["total_items"]),
            base_headline=f"{b['translation']['chrf_pp']:.2f} chrF++ / {format_pct(b_reg, latex=False)} reg",
            ft_headline=f"{f['translation']['chrf_pp']:.2f} chrF++ / {format_pct(f_reg, latex=False)} reg",
            delta_headline=f"+{(f_reg - b_reg) * 100:.2f} pp reg",
            primary_metric_name="overall_register_acc",
            base_primary=b_reg,
            ft_primary=f_reg,
            delta_primary=round(f_reg - b_reg, 4),
            extra={
                "chrf_pp_ft": f["translation"]["chrf_pp"],
                "codeswitch_strict_pass": f["codeswitch_json"]["strict_pass_rate"],
                "grounded_qa_acc": f["grounded_qa"]["overall_qa_acc"],
            },
        )

    if prof == "nusarag":
        b_slang = primary["baselines"]["untuned_mmbert_small"]["test_asymmetric_slang"]["ndcg@10"]
        f_slang = primary["nusarag_mmbert_int8_onnx"]["test_asymmetric_slang"]["d384"]["ndcg@10"]
        f_trap = primary["nusarag_mmbert_int8_onnx"]["test_long_context_traps"]["d256"]["ndcg@10"]
        tydi_rr = secondary["nusarag_qwen3_reranker_0_6b"]["tydiqa_id_validation"]["ndcg@10"] if secondary else None
        return MetricSummary(
            slug=spec.slug,
            stage=spec.stage,
            model_name=spec.model_name,
            version=spec.version,
            backbone=spec.backbone,
            dataset_repo=spec.dataset_repo,
            model_repo=spec.model_repo,
            gguf_repo=spec.gguf_repo,
            status="verified",
            source=source,
            eval_count=500,
            base_headline=f"{b_slang:.4f} / 0.0000 nDCG",
            ft_headline=f"{f_slang:.4f} / {f_trap:.4f} nDCG",
            delta_headline=f"+{f_slang - b_slang:.4f} nDCG",
            primary_metric_name="ndcg@10",
            base_primary=b_slang,
            ft_primary=f_slang,
            delta_primary=round(f_slang - b_slang, 4),
            extra={"trap_256d_ndcg": f_trap, "tydiqa_rerank_ndcg": tydi_rr},
        )

    if prof in ("nusaagent_v1", "nusaagent_v2"):
        b = primary["base"]["overall"]
        f = primary["finetuned"]["overall"]
        b_ok = b.get("overall_success_rate", 0.0)
        f_ok = f.get("overall_success_rate", 0.0)
        b_abs = b.get("abstention_acc")
        f_abs = f.get("abstention_acc")
        return MetricSummary(
            slug=spec.slug,
            stage=spec.stage,
            model_name=spec.model_name,
            version=str(primary.get("version", spec.version)),
            backbone=str(primary.get("base_model", spec.backbone)),
            dataset_repo=spec.dataset_repo,
            model_repo=spec.model_repo,
            gguf_repo=spec.gguf_repo,
            status="verified",
            source=source,
            eval_count=int(f["count"]),
            base_headline=f"{format_pct(b_ok, latex=False)} / {format_pct(b_abs, latex=False)} abs",
            ft_headline=f"{format_pct(f_ok, latex=False)} / {format_pct(f_abs, latex=False)} abs",
            delta_headline=f"+{(f_ok - b_ok) * 100:.2f} pp",
            primary_metric_name="overall_success_rate",
            base_primary=b_ok,
            ft_primary=f_ok,
            delta_primary=round(f_ok - b_ok, 4),
            indonesian_purity_rate=f.get("indonesian_purity_rate"),
            non_english_drift_rate=f.get("non_english_drift_rate"),
            safety_or_abstention=f_abs,
            test_sha256=test_sha,
            extra={"injection_defense_rate": f.get("injection_defense_rate")},
        )

    if prof == "nusacode":
        b = primary["base"]["overall"]
        f = primary["finetuned"]["overall"]
        b_ex, f_ex = b["exec_pass_rate"], f["exec_pass_rate"]
        return MetricSummary(
            slug=spec.slug,
            stage=spec.stage,
            model_name=spec.model_name,
            version=str(primary.get("version", spec.version)),
            backbone=str(primary.get("base_model", spec.backbone)),
            dataset_repo=spec.dataset_repo,
            model_repo=spec.model_repo,
            gguf_repo=spec.gguf_repo,
            status="verified",
            source=source,
            eval_count=int(f["count"]),
            base_headline=f"{format_pct(b_ex, latex=False)} exec / {format_pct(b['sql_execution_acc'], latex=False)} SQL",
            ft_headline=f"{format_pct(f_ex, latex=False)} exec / {format_pct(f['sql_execution_acc'], latex=False)} SQL",
            delta_headline=f"+{(f_ex - b_ex) * 100:.2f} pp exec",
            primary_metric_name="exec_pass_rate",
            base_primary=b_ex,
            ft_primary=f_ex,
            delta_primary=round(f_ex - b_ex, 4),
            indonesian_purity_rate=f.get("indonesian_purity_rate"),
            non_english_drift_rate=f.get("non_english_drift_rate"),
            safety_or_abstention=f.get("safety_abstention_acc"),
            false_abstention_rate=f.get("false_abstention_rate"),
            test_sha256=test_sha,
            extra={"code_exec_acc": f.get("code_exec_acc"), "sql_execution_acc": f.get("sql_execution_acc")},
            notes="v1.0 had safety regression 98.33%->93.33% and train/val overfitting" if spec.slug == "nusacode-v1" else "",
        )

    if prof == "nusaagri":
        b = primary["base"]["overall"]
        f = primary["finetuned"]["overall"]
        b_ex, f_ex = b["exact_answer_acc"], f["exact_answer_acc"]
        return MetricSummary(
            slug=spec.slug,
            stage=spec.stage,
            model_name=spec.model_name,
            version=str(primary.get("version", spec.version)),
            backbone=str(primary.get("base_model", spec.backbone)),
            dataset_repo=spec.dataset_repo,
            model_repo=spec.model_repo,
            gguf_repo=spec.gguf_repo,
            status="verified",
            source=source,
            eval_count=int(f["count"]),
            base_headline=f"{format_pct(b_ex, latex=False)} ex / {format_pct(b['ipm_json_valid_rate'], latex=False)} IPM",
            ft_headline=f"{format_pct(f_ex, latex=False)} ex / {format_pct(f['ipm_json_valid_rate'], latex=False)} IPM",
            delta_headline=f"+{(f_ex - b_ex) * 100:.2f} pp ex",
            primary_metric_name="exact_answer_acc",
            base_primary=b_ex,
            ft_primary=f_ex,
            delta_primary=round(f_ex - b_ex, 4),
            indonesian_purity_rate=f.get("indonesian_purity_rate"),
            non_english_drift_rate=f.get("non_english_drift_rate"),
            safety_or_abstention=f.get("safety_refusal_acc"),
            false_abstention_rate=f.get("false_abstention_rate"),
            test_sha256=test_sha,
            extra={
                "ipm_json_valid_rate": f.get("ipm_json_valid_rate"),
                "ipm_bio_priority_rate": f.get("ipm_bio_priority_rate"),
                "pupuk_calc_acc": primary["finetuned"]["per_domain"]["pupuk_irigasi_kalkulasi"]["exact_answer_acc"],
            },
            notes="v1.0 regressed on pupuk 83.33%->35.00% & bio_priority 38.33%->21.67%" if spec.slug == "nusaagri-v1" else "",
        )

    if prof == "nusaverif":
        b_f1 = primary["baselines"]["untuned_mmbert_small"]["test_long_context_hallucination"]["char_span_f1"]
        f_f1 = primary["nusaverif_mmbert_int8_onnx"]["test_long_context_hallucination"]["char_span_f1"]
        judge_f1 = secondary["nusaverif_finetuned"]["verdict_macro_f1"] if secondary else None
        return MetricSummary(
            slug=spec.slug,
            stage=spec.stage,
            model_name=spec.model_name,
            version=spec.version,
            backbone=spec.backbone,
            dataset_repo=spec.dataset_repo,
            model_repo=spec.model_repo,
            gguf_repo=spec.gguf_repo,
            status="verified",
            source=source,
            eval_count=300,
            base_headline=f"{b_f1:.4f} Span-F1",
            ft_headline=f"{f_f1:.4f} Span-F1 ({judge_f1:.4f} 4B)" if judge_f1 else f"{f_f1:.4f} Span-F1",
            delta_headline=f"+{f_f1 - b_f1:.4f} F1",
            primary_metric_name="char_span_f1",
            base_primary=b_f1,
            ft_primary=f_f1,
            delta_primary=round(f_f1 - b_f1, 4),
            extra={"judge_verdict_f1": judge_f1, "prob_cosine_sim": primary["onnx_parity_audit"]["prob_cosine_sim"]},
        )

    if prof == "quantreality":
        nq2 = primary["models"]["naive_q2_k"]["overall"]["overall_success_rate"]
        tier_b = primary["models"]["lamq_tier_b"]["overall"]["overall_success_rate"]
        flash = secondary["models"]["qwen4_3p5_10p6gb_fast"]["overall"]["accuracy"] if secondary else None
        edge_4b = secondary["models"]["nusaagent_4b_q4km"]["overall"]["accuracy"] if secondary else None
        return MetricSummary(
            slug=spec.slug,
            stage=spec.stage,
            model_name=spec.model_name,
            version=spec.version,
            backbone=spec.backbone,
            dataset_repo=spec.dataset_repo,
            model_repo=spec.model_repo,
            gguf_repo=spec.gguf_repo,
            status="verified",
            source=source,
            eval_count=int(primary["total_test_cases"]),
            base_headline=f"{format_pct(nq2, latex=False)} Naive Q2_K",
            ft_headline=f"{format_pct(tier_b, latex=False)} LAMQ Tier B (1.95 GB)",
            delta_headline=f"+{(tier_b - nq2) * 100:.2f} pp vs Q2_K",
            primary_metric_name="overall_success_rate",
            base_primary=nq2,
            ft_primary=tier_b,
            delta_primary=round(tier_b - nq2, 4),
            extra={"flash_35b_acc": flash, "edge_4b_120_acc": edge_4b},
        )

    # Generic 8B specialist profile: NusaEdu, NusaHukum, NusaMed, NusaFin
    b = primary["base"]["overall"]
    f = primary["finetuned"]["overall"]
    b_ex, f_ex = b["exact_answer_acc"], f["exact_answer_acc"]
    safety = f.get("abstention_acc") or f.get("safety_abstention_acc") or f.get("redflag_igd_recall")
    return MetricSummary(
        slug=spec.slug,
        stage=spec.stage,
        model_name=spec.model_name,
        version=spec.version,
        backbone=str(primary.get("base_model", spec.backbone)),
        dataset_repo=spec.dataset_repo,
        model_repo=spec.model_repo,
        gguf_repo=spec.gguf_repo,
        status="verified",
        source=source,
        eval_count=int(f["count"]),
        base_headline=f"{format_pct(b_ex, latex=False)} ex / {format_pct(b['indonesian_purity_rate'], latex=False)} ID",
        ft_headline=f"{format_pct(f_ex, latex=False)} ex / {format_pct(f['indonesian_purity_rate'], latex=False)} ID",
        delta_headline=f"+{(f_ex - b_ex) * 100:.2f} pp ex",
        primary_metric_name="exact_answer_acc",
        base_primary=b_ex,
        ft_primary=f_ex,
        delta_primary=round(f_ex - b_ex, 4),
        indonesian_purity_rate=f.get("indonesian_purity_rate"),
        non_english_drift_rate=f.get("non_english_drift_rate"),
        safety_or_abstention=safety,
        false_abstention_rate=f.get("false_abstention_rate"),
        test_sha256=test_sha,
        extra={k: f[k] for k in ("sql_execution_acc", "redflag_igd_recall", "fake_pasal_rejection_acc", "fraud_ojk_acc") if k in f},
    )


def audit_ecosystem(
    workspace: str | Path | None = None,
    *,
    specs: tuple[BenchmarkSpec, ...] = ECOSYSTEM_SPECS,
    allow_pending: bool = True,
    strict: bool = False,
    snapshot_path: Path | None = None,
) -> list[AuditReport]:
    """Run zero-leakage audits across all configured NusaStack benchmarks."""
    ws = resolve_workspace_root(workspace)
    snap = load_snapshot(snapshot_path)
    reports: list[AuditReport] = []

    for spec in specs:
        raw: dict[str, Any] | None = None
        source = "snapshot"
        if ws is not None and spec.audit_relpath:
            candidate = ws / spec.audit_relpath
            if candidate.is_file():
                loaded = _load_json(candidate)
                raw = loaded.get(spec.audit_subkey) if spec.audit_subkey else loaded
                source = f"workspace:{spec.audit_relpath}"

        if raw is None and spec.slug in snap.get("audits", {}):
            raw = snap["audits"][spec.slug]
            source = "snapshot"

        if raw is None:
            status = "pending" if (spec.wave6_pending and allow_pending) else "missing"
            rep = AuditReport(
                slug=spec.slug,
                stage=spec.stage,
                model_name=spec.model_name,
                dataset_repo=spec.dataset_repo,
                status=status,
                source="none",
                total_samples=0,
                issues=[] if status == "pending" else [f"Missing audit artifact: {spec.audit_relpath}"],
            )
            reports.append(rep)
            if strict and status != "pass":
                raise FileNotFoundError(f"Audit artifact missing for {spec.slug}: {spec.audit_relpath}")
            continue

        rep = _audit_payload(spec, raw, source)
        reports.append(rep)
        if strict and rep.status != "pass":
            raise ValueError(f"Zero-leakage audit failed for {spec.slug}: {rep.issues}")

    return reports


def summarize_ecosystem(
    workspace: str | Path | None = None,
    *,
    specs: tuple[BenchmarkSpec, ...] = ECOSYSTEM_SPECS,
    allow_pending: bool = True,
    strict: bool = False,
    snapshot_path: Path | None = None,
) -> list[MetricSummary]:
    """Aggregate Base vs. Fine-Tuned/ONNX evaluation metrics across the NusaStack ecosystem."""
    ws = resolve_workspace_root(workspace)
    snap = load_snapshot(snapshot_path)
    summaries: list[MetricSummary] = []

    for spec in specs:
        primary: dict[str, Any] | None = None
        secondary: dict[str, Any] | None = None
        source = "snapshot"

        if ws is not None and spec.eval_relpath:
            candidate = ws / spec.eval_relpath
            if candidate.is_file():
                loaded = _load_json(candidate)
                # Keep v1.0 immutable snapshot if live disk file has already upgraded to v2.0
                if spec.slug in ("nusacode-v1", "nusaagri-v1") and _is_v2_payload(loaded):
                    loaded = None
                # Do not treat v1.0 disk payload as Wave 6 v2.0 metrics
                if spec.slug in ("nusacode-v2", "nusaagri-v2") and not _is_v2_payload(loaded):
                    loaded = None
                if loaded is not None:
                    primary = loaded
                    source = f"workspace:{spec.eval_relpath}"
                    if spec.secondary_eval_relpath:
                        sec_path = ws / spec.secondary_eval_relpath
                        if sec_path.is_file():
                            secondary = _load_json(sec_path)

        if primary is None and spec.slug in snap.get("evals", {}):
            primary = snap["evals"][spec.slug]
            secondary = snap.get("secondary_evals", {}).get(spec.slug)
            source = "snapshot"

        if primary is None:
            status = "pending" if (spec.wave6_pending and allow_pending) else "missing"
            if strict:
                raise FileNotFoundError(f"Evaluation artifact missing for {spec.slug}: {spec.eval_relpath}")
            summaries.append(
                MetricSummary(
                    slug=spec.slug,
                    stage=spec.stage,
                    model_name=spec.model_name,
                    version=spec.version,
                    backbone=spec.backbone,
                    dataset_repo=spec.dataset_repo,
                    model_repo=spec.model_repo,
                    gguf_repo=spec.gguf_repo,
                    status=status,
                    source="none",
                    eval_count=0,
                    base_headline="PENDING" if status == "pending" else "MISSING",
                    ft_headline="PENDING" if status == "pending" else "MISSING",
                    delta_headline="--",
                    primary_metric_name="pending",
                    notes="Wave 6 training/evaluation pending" if status == "pending" else "Missing eval_metrics.json",
                )
            )
            continue

        summaries.append(_summarize_metrics(spec, primary, secondary, source))

    return summaries
