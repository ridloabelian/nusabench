# NusaBench 1.0 (`ridloabelian/nusabench`)

[![CI](https://github.com/ridloabelian/nusabench/actions/workflows/ci.yml/badge.svg)](https://github.com/ridloabelian/nusabench/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache--2.0-lightgrey)](./LICENSE)

**NusaBench 1.0** is the open, dependency-light reproducible benchmark aggregator, zero-leakage auditor, SHA-256 parity verifier, and LaTeX/Markdown/CSV exporter across the entire **15-model NusaStack sovereign Indonesian AI ecosystem**:

- **Stage 0 (Multimodal & Speech):** `NusaDoc v1.0 / v2.0 / v3.0` (12 genres + 3D warp), `NusaVoice v1.0`, `NusaSpeak v1.0`
- **Stage 1 & 1.5 (Guardrails & Dialects):** `TamengNusa v1.0` (mmBERT ONNX + Qwen3-4B Judge), `NusaDialek-4B v1.0` (8 Nusantara varieties)
- **Stage 2 & 3 (Retrieval & Verification):** `NusaRAG v1.0` (8K Matryoshka ONNX + Qwen3-Reranker-0.6B), `NusaVerif v1.0` (mmBERT C5 INT8 + Qwen3-4B Judge)
- **Stage 2.5 (Agents & Vertical Specialists):** `NusaAgent-4B v1.0`, `NusaAgent-8B v2.0`, `NusaEdu-8B v1.0`, `NusaHukum-8B v1.0`, `NusaMed-8B v1.0`, `NusaFin-8B v1.0`, `NusaCode-8B v1.0 / v2.0`, `NusaAgri-8B v1.0 / v2.0`
- **Quantization Systems Physics:** `QuantReality` (`extreme-quant-reality-bench`: DP knapsack `LAMQ` GGUF vs. flash-offloaded 35B MoE)

---

## Installation

`NusaBench 1.0` uses pure Python standard library (`dependencies = []`, Python `>=3.10`) so it installs cleanly on Alpine `musl`, Python `3.14+`, serverless containers, and CI without PyTorch or native Rust wheels.

```bash
pip install -e .
# Optional online Hugging Face Hub verification support:
pip install -e ".[hub]"
```

---

## CLI Usage

`nusabench` automatically inspects a live NusaStack workspace when present (`--workspace /path/to/huggingface`) or falls back cleanly to its bundled verified snapshot (`src/nusabench/data/snapshot.json`).

### 1. Audit Zero-Leakage Dataset Isolation (`nusabench audit`)

Verifies `0` cross-split entity/issuer/speaker/cluster/prompt-hash/6-gram leakage, `0` real citizen PII (`real_pii_hits = 0`), and `test_sha256` pins across every benchmark:

```bash
nusabench audit --format markdown
nusabench audit --workspace /path/to/huggingface --format json
```

### 2. Summarize Verified Evaluation Metrics (`nusabench summary`)

Aggregates Base vs. Fine-Tuned/ONNX performance, delta gains, and safety/purity metrics across all models:

```bash
nusabench summary --format markdown
nusabench summary --stage 2.5 --format csv
```

### 3. Verify SHA-256 & Cross-Artifact Parity (`nusabench verify-parity`)

Checks SHA-256 consistency across `checksums.sha256`, local `eval_metrics.json`, `space_playground/data/eval_metrics.json`, `dataset_audit.json` `test_sha256` pins, GGUF metadata, and `nusastack/src/nusastack/registry.py` (`--online` optionally checks HF Hub LFS SHA-256 digests):

```bash
nusabench verify-parity --format markdown
nusabench verify-parity --workspace /path/to/huggingface --format json
```

### 4. Export Reproducible Tables (`nusabench export-table`)

Generates pure-ASCII, properly escaped `latex`, `markdown`, `csv`, or `json` tables:

```bash
nusabench export-table --kind cascade --format latex --output table_cascade.tex
nusabench export-table --kind benchmarks --format latex
nusabench export-table --kind all --format json
```

---

## Local Verification & Tests

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src pytest -v
```

## License

Apache-2.0 (see [`LICENSE`](./LICENSE)).
