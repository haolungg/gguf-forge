"""GGUF weight footprint, GQA-aware KV-cache, and hardware VRAM recommendation engine."""

from __future__ import annotations

from dataclasses import dataclass

from .hub import HFModelSpec


@dataclass(frozen=True)
class QuantSpec:
    """Empirical bits-per-weight (bpw) and quality metadata for llama.cpp GGUF quants."""

    name: str
    bpw: float
    imatrix_recommended: bool
    quality_tier: str
    notes: str


QUANT_SPECS: dict[str, QuantSpec] = {
    "BF16": QuantSpec("BF16", 16.00, False, "Reference", "Unquantized reference weights"),
    "Q8_0": QuantSpec("Q8_0", 8.50, False, "Near-lossless", "Virtually indistinguishable from BF16"),
    "Q6_K": QuantSpec("Q6_K", 6.57, False, "Very High", "Top quality/size sweet spot when VRAM allows"),
    "Q5_K_M": QuantSpec("Q5_K_M", 5.69, True, "High", "Very low perplexity loss; great on 16-24GB GPUs"),
    "Q5_K_S": QuantSpec("Q5_K_S", 5.54, True, "High", "Slightly smaller 5-bit option"),
    "Q4_K_M": QuantSpec("Q4_K_M", 4.85, True, "Balanced", "Default recommended everyday GGUF quant"),
    "Q4_K_S": QuantSpec("Q4_K_S", 4.58, True, "Balanced", "Compact 4-bit K-quant"),
    "IQ4_XS": QuantSpec("IQ4_XS", 4.25, True, "High-efficiency", "Strong imatrix 4-bit efficiency for tight VRAM"),
    "Q3_K_L": QuantSpec("Q3_K_L", 3.90, True, "Compact", "Noticeable savings; strongly benefits from imatrix"),
    "Q3_K_M": QuantSpec("Q3_K_M", 3.55, True, "Compact", "Usable on tight VRAM with imatrix calibration"),
    "IQ3_XS": QuantSpec("IQ3_XS", 3.30, True, "Ultra-compact", "Requires imatrix; good compression ratio"),
    "IQ2_XXS": QuantSpec("IQ2_XXS", 2.06, True, "Extreme", "Emergency low-VRAM tier; noticeable quality drop"),
}

DEFAULT_PLAN_QUANTS: tuple[str, ...] = (
    "Q8_0",
    "Q6_K",
    "Q5_K_M",
    "Q4_K_M",
    "IQ4_XS",
    "Q3_K_M",
    "IQ2_XXS",
)

KV_CACHE_BYTES_PER_ELEM: dict[str, float] = {
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 1.0625,
    "q4_0": 0.5625,
}


@dataclass(frozen=True)
class QuantPlanRow:
    """Estimated memory footprint and fit verdict for a single GGUF quantization level."""

    quant: str
    bpw: float
    weights_gib: float
    kv_cache_gib: float
    overhead_gib: float
    total_vram_gib: float
    fits: bool
    headroom_gib: float
    quality_tier: str
    imatrix_recommended: bool


def estimate_weights_gib(params_b: float, bpw: float) -> float:
    """Estimate GGUF model weight size in GiB from parameter count (billions) and bpw."""
    if params_b <= 0 or bpw <= 0:
        return 0.0
    total_bytes = params_b * 1e9 * (bpw / 8.0)
    return round(total_bytes / (1024**3), 2)


def estimate_kv_cache_gib(
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    context_length: int,
    kv_cache_type: str = "f16",
    batch_size: int = 1,
) -> float:
    """Estimate GQA-aware KV cache VRAM in GiB: 2 * layers * kv_heads * head_dim * ctx * bytes."""
    kv_key = kv_cache_type.lower()
    if kv_key not in KV_CACHE_BYTES_PER_ELEM:
        valid = ", ".join(sorted(KV_CACHE_BYTES_PER_ELEM))
        raise ValueError(f"Unsupported kv_cache_type '{kv_cache_type}'. Valid: {valid}")
    if context_length <= 0 or num_layers <= 0 or num_kv_heads <= 0 or head_dim <= 0:
        return 0.0
    bytes_per_elem = KV_CACHE_BYTES_PER_ELEM[kv_key]
    total_bytes = 2 * num_layers * num_kv_heads * head_dim * context_length * batch_size * bytes_per_elem
    return round(total_bytes / (1024**3), 3)


def estimate_runtime_overhead_gib(weights_gib: float, has_vision_encoder: bool = False) -> float:
    """Estimate CUDA/Metal compute buffer + activation scratch + optional mmproj overhead."""
    base = 0.35 + 0.06 * weights_gib
    if has_vision_encoder:
        base += 0.65
    return round(min(base, 4.5), 2)


def estimate_quant_plan(
    spec: HFModelSpec,
    vram_gb: float = 16.0,
    context_length: int = 8192,
    kv_cache_type: str = "f16",
    quants: tuple[str, ...] | list[str] = DEFAULT_PLAN_QUANTS,
) -> list[QuantPlanRow]:
    """Compute a complete VRAM fit plan across quantization tiers for a given model and GPU."""
    kv_gib = estimate_kv_cache_gib(
        num_layers=spec.num_hidden_layers,
        num_kv_heads=spec.num_key_value_heads,
        head_dim=spec.head_dim,
        context_length=context_length,
        kv_cache_type=kv_cache_type,
    )
    rows: list[QuantPlanRow] = []
    for qname in quants:
        qspec = QUANT_SPECS.get(qname.upper())
        if qspec is None:
            raise ValueError(f"Unknown quantization type '{qname}'.")
        weights_gib = estimate_weights_gib(spec.params_b, qspec.bpw)
        overhead_gib = estimate_runtime_overhead_gib(weights_gib, spec.has_vision_encoder)
        total_gib = round(weights_gib + kv_gib + overhead_gib, 2)
        headroom = round(vram_gb - total_gib, 2)
        rows.append(
            QuantPlanRow(
                quant=qspec.name,
                bpw=qspec.bpw,
                weights_gib=weights_gib,
                kv_cache_gib=round(kv_gib, 2),
                overhead_gib=overhead_gib,
                total_vram_gib=total_gib,
                fits=headroom >= 0.0,
                headroom_gib=headroom,
                quality_tier=qspec.quality_tier,
                imatrix_recommended=qspec.imatrix_recommended,
            )
        )
    return rows


def recommend_for_vram(
    spec: HFModelSpec,
    vram_gb: float,
    context_length: int = 8192,
    kv_cache_type: str = "f16",
) -> QuantPlanRow | None:
    """Return the highest-quality quantization tier that cleanly fits within `vram_gb`."""
    plan = estimate_quant_plan(
        spec=spec,
        vram_gb=vram_gb,
        context_length=context_length,
        kv_cache_type=kv_cache_type,
    )
    fitting = [row for row in plan if row.fits]
    if not fitting:
        return None
    # Plan is ordered highest quality -> smallest, so first fitting row is best quality
    return fitting[0]


def format_plan_markdown(
    spec: HFModelSpec,
    rows: list[QuantPlanRow],
    vram_gb: float,
    context_length: int,
    kv_cache_type: str,
) -> str:
    """Render a QuantPlanRow list as a clean GitHub/Hugging Face Markdown table."""
    lines = [
        f"### VRAM & Quantization Plan for `{spec.repo_id}`",
        "",
        f"- **Parameters**: `{spec.params_b:.2f}B` (`{spec.model_type}`"
        + (", MoE" if spec.is_moe else "")
        + (", Vision/VLM" if spec.has_vision_encoder else "")
        + ")",
        f"- **Target GPU**: `{vram_gb:.0f} GiB VRAM` | **Context**: `{context_length:,}` tokens | **KV Cache**: `{kv_cache_type}`",
        "",
        "| Quant | BPW | Weights (GiB) | KV Cache (GiB) | Overhead (GiB) | Total VRAM (GiB) | Fit | Quality Tier |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :--- |",
    ]
    for r in rows:
        status = f"Yes (+{r.headroom_gib:.2f})" if r.fits else f"No ({r.headroom_gib:.2f})"
        lines.append(
            f"| `{r.quant}` | {r.bpw:.2f} | {r.weights_gib:.2f} | {r.kv_cache_gib:.2f} | "
            f"{r.overhead_gib:.2f} | **{r.total_vram_gib:.2f}** | {status} | {r.quality_tier} |"
        )
    best = next((r for r in rows if r.fits), None)
    lines.append("")
    if best:
        lines.append(
            f"**Recommended**: `{best.quant}` (~{best.total_vram_gib:.2f} GiB total, "
            f"{best.headroom_gib:.2f} GiB headroom)."
        )
    else:
        lines.append(
            "**Recommended**: None of the standard tiers fit fully in VRAM at this context length. "
            "Try `--kv-cache q8_0` / `q4_0`, lower context length, or partial CPU offloading (`-ngl`)."
        )
    return "\n".join(lines)
