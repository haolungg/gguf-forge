# Changelog

All notable changes to `gguf-forge` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-06

### Added
- Zero-dependency Hugging Face Hub REST metadata & `config.json` parser (`gguf_forge.hub`) with VLM `text_config` and MoE architecture detection.
- GQA-aware GGUF VRAM & KV-cache planner (`gguf_forge.vram`) supporting `f16`, `bf16`, `q8_0`, and `q4_0` KV cache precisions across 12 standard `llama.cpp` quant tiers.
- Spec-compliant Hugging Face Model Card generator (`gguf_forge.card`) with `base_model` YAML frontmatter, ΔPPL benchmark tables, and `gguf-forge audit` repository scorer.
- Reproducible `llama.cpp` imatrix quantization & `llama-perplexity` runner (`gguf_forge.pipeline`) with `--dry-run` preview and optional `--push-to-hub`.
- Gradio 5 interactive web UI and native MCP Server (`space/app.py`) with `mcp_server=True`.
- Unit test suite and GitHub Actions CI matrix across Python 3.10–3.13.
