# gguf-forge

[![CI](https://github.com/haolungg/gguf-forge/actions/workflows/ci.yml/badge.svg)](https://github.com/haolungg/gguf-forge/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/haolungg/gguf-forge/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-haochenggg-yellow)](https://huggingface.co/haochenggg)
[![HF Space](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20Space-gguf--forge-orange)](https://huggingface.co/spaces/haochenggg/gguf-forge)

**Reproducible `llama.cpp` imatrix GGUF quantization, GQA-aware VRAM planning, perplexity benchmarking, Hugging Face Model Card auditing, and an interactive Hugging Face Space + Gradio MCP Server.**

- **Live Web App (Free HF Space)**: [huggingface.co/spaces/haochenggg/gguf-forge](https://huggingface.co/spaces/haochenggg/gguf-forge)
- **Published Models Built with `gguf-forge`**:
  - [`haochenggg/ocr-decision-0.8b-GGUF`](https://huggingface.co/haochenggg/ocr-decision-0.8b-GGUF) — First imatrix GGUF + `mmproj` release for `davanstrien/ocr-decision-0.8b` (WikiText-2 PPL benchmarked)

---

## Why `gguf-forge`?

Quantizing and publishing GGUF models to Hugging Face involves repetitive, error-prone steps: estimating VRAM headroom across GPUs, generating importance matrices (`llama-imatrix`), measuring perplexity degradation (`llama-perplexity`), and writing Model Cards with valid YAML metadata so Hugging Face links your quantizations into the base model's **Model Tree**.

`gguf-forge` wraps the entire workflow into a **zero-dependency core Python library and CLI**, plus an optional **Gradio 5 MCP Space** so AI coding assistants (like Claude Code and Claude Desktop) can query VRAM requirements and audit GGUF repositories directly.

## Key Features

- **Zero-Dependency VRAM & Quant Planner (`gguf-forge plan`)**: Fetches live `config.json` and `safetensors` metadata from Hugging Face Hub, calculates GQA-aware KV cache (`f16`, `q8_0`, `q4_0`) + compute/mmproj overhead, and recommends the highest-quality GGUF tier for your GPU.
- **Reproducible `imatrix` Pipeline (`gguf-forge quantize`)**: Orchestrates HF download → `convert_hf_to_gguf.py` (including `--mmproj` for VLMs) → `llama-imatrix` → `llama-quantize` → `llama-perplexity` → structured `benchmarks.json` → HF Hub upload.
- **Model Card Generator & Repo Auditor (`gguf-forge card` / `gguf-forge audit`)**: Generates Model Tree–compliant YAML (`base_model`, `base_model_relation: quantized`, OSI license, tags) with ΔPPL tables, and scores existing HF GGUF repositories from 0 to 100.
- **Native MCP Server (`space/app.py`)**: Gradio 5 Space with `mcp_server=True` ready for free Hugging Face CPU Basic hosting.

---

## Installation

```bash
git clone https://github.com/haolungg/gguf-forge.git
cd gguf-forge
pip install -e .
```

Optional extras:

```bash
pip install -e ".[hub]"   # Enable Hugging Face Hub uploads (huggingface_hub)
pip install -e ".[mcp]"   # Run the Gradio 5 UI & native MCP Server locally
pip install -e ".[dev]"   # pytest + ruff for development
```

---

## Quick Start

### 1. Plan GGUF Quantizations & VRAM Fit for Any HF Model

```bash
gguf-forge plan allenai/DR-Tulu2-4B --vram 8 16 --context 8192 --kv-cache f16 --check-existing
```

Output includes per-quant weights, GQA KV-cache size, runtime overhead, total VRAM, headroom, and existing Model Tree GGUF derivatives. Add `--json` for machine-readable output.

### 2. Audit an Existing Hugging Face GGUF Repository

```bash
gguf-forge audit bartowski/allenai_DR-Tulu2-4B-GGUF
```

Checks `.gguf` artifacts, `base_model` Model Tree linkage, license metadata, core quant coverage (`Q4_K_M`, `Q8_0`, etc.), usage commands, and benchmark tables.

### 3. Run End-to-End `imatrix` Quantization & Perplexity Benchmarking

```bash
# Preview every command first with --dry-run
gguf-forge quantize \
  --base-model openbmb/MiniCPM5-15B-A2.5B-SFT \
  --target-repo haochenggg/MiniCPM5-15B-A2.5B-SFT-GGUF \
  --llama-cpp-dir /path/to/llama.cpp \
  --calibration ./calibration/wikitext-2-raw-v1.txt \
  --quants Q8_0,Q6_K,Q5_K_M,Q4_K_M,IQ4_XS,Q3_K_M \
  --dry-run
```

Remove `--dry-run` (and optionally pass `--push-to-hub` with `HF_TOKEN` exported) to execute and upload directly to Hugging Face Hub.

### 4. Generate a Model Card from Saved Benchmarks

```bash
gguf-forge card ./work/gguf_out/MiniCPM5-15B-A2.5B-SFT/benchmarks.json -o README.md
```

---

## Running the Gradio 5 MCP Server

Launch locally or deploy `space/` directly to Hugging Face Spaces (CPU Basic):

```bash
python space/app.py
```

When hosted on Hugging Face Spaces (e.g., `https://haochenggg-gguf-forge.hf.space`), MCP clients such as **Claude Desktop** or **Claude Code** can connect to the Gradio SSE MCP endpoint (`/gradio_api/mcp/sse`) to call:

- `plan_gguf_vram`
- `recommend_best_quant_json`
- `audit_hf_gguf`

---

## Development & Testing

```bash
ruff check src tests space
pytest -v
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines and [CHANGELOG.md](CHANGELOG.md) for release history.

---

## License

Released under the [MIT License](LICENSE).
