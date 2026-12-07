"""Hugging Face GGUF Model Card generator (YAML + PPL benchmarks) and repository auditor."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .hub import HFModelSpec, fetch_model_spec, fetch_readme_text

OSI_LICENSES: frozenset[str] = frozenset(
    {
        "mit",
        "apache-2.0",
        "bsd-2-clause",
        "bsd-3-clause",
        "gpl-3.0",
        "lgpl-3.0",
        "agpl-3.0",
        "mpl-2.0",
        "isc",
        "unlicense",
        "cc0-1.0",
    }
)


@dataclass(frozen=True)
class QuantBenchmark:
    """Measured file size and perplexity metrics for a single quantized GGUF artifact."""

    filename: str
    quant: str
    size_gib: float
    bpw: float | None = None
    ppl: float | None = None
    ppl_stderr: float | None = None
    tok_per_sec: float | None = None
    used_imatrix: bool = True


@dataclass(frozen=True)
class AuditCheck:
    """Single pass/warn/fail check produced by :func:`audit_gguf_repo`."""

    name: str
    status: str  # "pass" | "warn" | "fail"
    detail: str


@dataclass(frozen=True)
class AuditResult:
    """Structured audit report for a Hugging Face GGUF repository."""

    repo_id: str
    score: int
    checks: list[AuditCheck] = field(default_factory=list)
    gguf_files: list[str] = field(default_factory=list)


def parse_llama_perplexity_output(stdout: str) -> tuple[float | None, float | None]:
    """Extract final perplexity and stderr from `llama-perplexity` CLI output.

    Example line: `Final estimate: PPL = 6.4123 +/- 0.03812`
    """
    match = re.search(
        r"Final estimate:\s*PPL\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*\+/-\s*([0-9]+(?:\.[0-9]+)?)",
        stdout,
    )
    if match:
        return float(match.group(1)), float(match.group(2))
    fallback = re.search(r"PPL\s*=\s*([0-9]+(?:\.[0-9]+)?)", stdout)
    if fallback:
        return float(fallback.group(1)), None
    return None, None


def generate_model_card(
    base_model: str,
    target_repo: str,
    benchmarks: list[QuantBenchmark],
    license_name: str = "apache-2.0",
    quantized_by: str = "haochenggg",
    pipeline_tag: str = "text-generation",
    calibration_dataset: str = "wikitext-2-raw-v1",
    llama_cpp_version: str = "latest",
    has_mmproj: bool = False,
    mmproj_filename: str | None = None,
    tool_repo_url: str = "https://github.com/haolungg/gguf-forge",
) -> str:
    """Generate a Hugging Face Model Tree–compliant GGUF Model Card with benchmark tables."""
    tags = ["gguf", "llama.cpp", "quantized", "imatrix"]
    if has_mmproj:
        tags.append("multimodal")

    # Determine reference PPL (prefer BF16/F16, then Q8_0, else lowest PPL)
    ref_ppl: float | None = None
    for preferred in ("BF16", "F16", "Q8_0"):
        for b in benchmarks:
            if b.quant.upper() == preferred and b.ppl is not None:
                ref_ppl = b.ppl
                break
        if ref_ppl is not None:
            break

    yaml_lines = [
        "---",
        f"base_model: {base_model}",
        "base_model_relation: quantized",
        f"license: {license_name}",
        f"pipeline_tag: {pipeline_tag}",
        "library_name: gguf",
        "tags:",
        *[f"  - {t}" for t in tags],
        "---",
    ]

    default_sample = next(
        (b.filename for b in benchmarks if b.quant.upper() == "Q4_K_M"),
        benchmarks[0].filename if benchmarks else "model-Q4_K_M.gguf",
    )

    rows_md = [
        "| File | Quant | Size (GiB) | imatrix | PPL (WikiText-2) | ΔPPL | Notes |",
        "| :--- | :--- | ---: | :---: | ---: | ---: | :--- |",
    ]
    for b in benchmarks:
        if b.ppl is not None:
            ppl_str = f"{b.ppl:.4f}" + (f" ± {b.ppl_stderr:.4f}" if b.ppl_stderr else "")
            if ref_ppl is not None and ref_ppl > 0:
                delta = b.ppl - ref_ppl
                pct = (delta / ref_ppl) * 100.0
                delta_str = "ref" if abs(delta) < 1e-6 else f"{delta:+.4f} ({pct:+.2f}%)"
            else:
                delta_str = "—"
        else:
            ppl_str = "—"
            delta_str = "—"

        note = "Recommended balance" if b.quant.upper() == "Q4_K_M" else (
            "Near-lossless" if b.quant.upper() == "Q8_0" else (
                "High quality" if b.quant.upper() in ("Q6_K", "Q5_K_M") else "Compact"
            )
        )
        rows_md.append(
            f"| `{b.filename}` | `{b.quant}` | {b.size_gib:.2f} | "
            f"{'Yes' if b.used_imatrix else 'No'} | {ppl_str} | {delta_str} | {note} |"
        )

    mmproj_section = ""
    if has_mmproj and mmproj_filename:
        mmproj_section = (
            f"\n### Multimodal Vision Projector (`mmproj`)\n\n"
            f"This model includes a vision encoder. Pass `--mmproj {mmproj_filename}` when running with `llama-mtmd-cli` or `llama-server`.\n"
        )

    body = f"""# {target_repo}

Importance-matrix (**imatrix**) GGUF quantizations of [`{base_model}`](https://huggingface.co/{base_model}), built and benchmarked with [`gguf-forge`]({tool_repo_url}) and `llama.cpp` (`{llama_cpp_version}`).

- **Base Model**: [`{base_model}`](https://huggingface.co/{base_model})
- **License**: `{license_name}` (inherited from base model)
- **Quantized By**: [`{quantized_by}`](https://huggingface.co/{quantized_by})
- **Calibration Corpus**: `{calibration_dataset}`

## Available Quantizations & Perplexity Benchmarks

{chr(10).join(rows_md)}
{mmproj_section}
## Quick Start

### Option 1: `llama.cpp` (`llama-cli` / `llama-server`)

```bash
# Run directly from Hugging Face Hub
llama-cli -hf {target_repo}:{default_sample} -c 8192 -ngl 99 -cnv

# Or launch an OpenAI-compatible local API server
llama-server -hf {target_repo}:{default_sample} -c 8192 -ngl 99 --port 8080
```

### Option 2: Ollama

```bash
ollama run hf.co/{target_repo}:Q4_K_M
```

### Option 3: Download a Specific File with `hf` CLI

```bash
pip install -U huggingface_hub
hf download {target_repo} {default_sample} --local-dir ./models
```

## Reproducibility

All quantizations and perplexity measurements in this repository were produced using the open-source [`gguf-forge`]({tool_repo_url}) pipeline. Feel free to open a Community discussion if you would like an additional quantization tier (e.g., `IQ3_XS`, `Q3_K_L`, or `BF16`).
"""
    return "\n".join(yaml_lines) + "\n\n" + body


def evaluate_gguf_repo_audit(spec: HFModelSpec, readme_text: str) -> AuditResult:
    """Audit a Hugging Face GGUF repository for Model Tree linkage and community best practices."""
    checks: list[AuditCheck] = []
    score = 0

    gguf_files = sorted(f for f in spec.siblings if f.lower().endswith(".gguf"))
    if gguf_files:
        score += 25
        checks.append(AuditCheck("GGUF artifacts", "pass", f"Found {len(gguf_files)} .gguf file(s)."))
    else:
        checks.append(AuditCheck("GGUF artifacts", "fail", "No .gguf files found in repository."))

    # Check base_model metadata (critical for HF Model Tree discovery)
    base_model = spec.card_data.get("base_model")
    has_base_tag = any(t.startswith("base_model:") for t in spec.tags)
    if base_model or has_base_tag:
        score += 25
        checks.append(
            AuditCheck("base_model linkage", "pass", f"Linked to base model: {base_model or 'tag present'}.")
        )
    else:
        checks.append(
            AuditCheck(
                "base_model linkage",
                "fail",
                "Missing `base_model` YAML field — repo will NOT appear in the original model's Model Tree!",
            )
        )

    # Check license
    if spec.license_name:
        if spec.license_name.lower() in OSI_LICENSES:
            score += 15
            checks.append(AuditCheck("License metadata", "pass", f"OSI-approved license: `{spec.license_name}`."))
        else:
            score += 10
            checks.append(AuditCheck("License metadata", "warn", f"Non-OSI/custom license: `{spec.license_name}`."))
    else:
        checks.append(AuditCheck("License metadata", "fail", "No `license` field in Model Card YAML."))

    # Check core quant coverage (Q4_K_M / Q8_0)
    upper_names = " ".join(gguf_files).upper()
    has_q4km = "Q4_K_M" in upper_names
    has_q8 = "Q8_0" in upper_names
    if has_q4km and len(gguf_files) >= 3:
        score += 15
        checks.append(
            AuditCheck("Quant coverage", "pass", f"Includes Q4_K_M and {len(gguf_files)} total quant options.")
        )
    elif gguf_files:
        score += 8
        missing = []
        if not has_q4km:
            missing.append("Q4_K_M")
        if not has_q8:
            missing.append("Q8_0")
        checks.append(
            AuditCheck(
                "Quant coverage",
                "warn",
                f"Limited quant selection ({len(gguf_files)} file(s)); consider adding: {', '.join(missing) or 'Q5_K_M/Q6_K'}.",
            )
        )

    # Check README documentation quality
    has_run_cmd = any(k in readme_text.lower() for k in ("llama-cli", "llama-server", "ollama", "lm studio"))
    has_table = "|---" in readme_text.replace(" ", "") or "|:---" in readme_text.replace(" ", "")
    if len(readme_text) >= 400 and has_run_cmd:
        score += 10
        checks.append(AuditCheck("Usage docs", "pass", "README includes clear usage commands."))
    else:
        checks.append(AuditCheck("Usage docs", "warn", "README is short or missing copy-paste run commands."))

    if has_table:
        score += 10
        checks.append(AuditCheck("Comparison table", "pass", "README includes a structured Markdown table."))
    else:
        checks.append(
            AuditCheck("Comparison table", "warn", "Add a Markdown table with quant sizes and PPL benchmarks.")
        )

    return AuditResult(
        repo_id=spec.repo_id,
        score=min(100, score),
        checks=checks,
        gguf_files=gguf_files,
    )


def audit_gguf_repo(repo_id: str, token: str | None = None) -> AuditResult:
    """Fetch a live Hugging Face GGUF repo and score its Model Card & quant completeness."""
    spec = fetch_model_spec(repo_id, token=token)
    readme = fetch_readme_text(repo_id, token=token)
    return evaluate_gguf_repo_audit(spec, readme)


def format_audit_markdown(result: AuditResult) -> str:
    """Format an :class:`AuditResult` into readable Markdown."""
    icon = {"pass": "PASS", "warn": "WARN", "fail": "FAIL"}
    lines = [
        f"### GGUF Repository Audit: `{result.repo_id}`",
        "",
        f"**Overall Score**: `{result.score}/100` | **GGUF Files Detected**: `{len(result.gguf_files)}`",
        "",
        "| Check | Status | Details |",
        "| :--- | :---: | :--- |",
    ]
    for c in result.checks:
        lines.append(f"| {c.name} | **{icon.get(c.status, c.status)}** | {c.detail} |")
    return "\n".join(lines)
