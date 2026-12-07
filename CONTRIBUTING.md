# Contributing to `gguf-forge`

Contributions, bug reports, quantization benchmarks, and feature requests are welcome!

## Local Setup

```bash
git clone https://github.com/haolungg/gguf-forge.git
cd gguf-forge
pip install -e ".[dev]"
```

## Running Checks

Before opening a Pull Request, please ensure linting and all unit tests pass:

```bash
ruff check src tests space
pytest -v
```

## Areas Where Help Is Appreciated

- Adding empirical BPW / memory profiles for newly introduced `llama.cpp` quantization types (e.g., new `IQ*` / `TQ*` formats).
- Expanding MoE and MLA (Multi-head Latent Attention) KV-cache memory formulas.
- Adding real benchmark calibration profiles and Model Card templates for multimodal Vision/Audio GGUF models.
