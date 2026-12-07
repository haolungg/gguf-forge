"""Gradio 5 Interactive UI + Native MCP Server for GGUF-Forge."""

from __future__ import annotations

import json
from dataclasses import asdict

import gradio as gr

from gguf_forge.card import audit_gguf_repo, format_audit_markdown
from gguf_forge.hub import fetch_existing_gguf_derivatives, fetch_model_spec
from gguf_forge.vram import estimate_quant_plan, format_plan_markdown, recommend_for_vram


def plan_gguf_vram(
    model_id: str,
    vram_gb: float = 16.0,
    context_length: int = 8192,
    kv_cache_type: str = "f16",
) -> str:
    """Estimate GGUF weight + GQA KV-cache VRAM footprint and recommend the best quantization.

    Args:
        model_id: Hugging Face model repository ID (e.g. 'allenai/DR-Tulu2-4B').
        vram_gb: Available GPU VRAM or unified memory in GiB.
        context_length: Target inference context window in tokens.
        kv_cache_type: KV cache precision ('f16', 'q8_0', or 'q4_0').

    Returns:
        Markdown table with VRAM breakdown across GGUF quantization levels and recommendation.
    """
    cleaned = model_id.strip()
    if not cleaned:
        return "Please enter a valid Hugging Face model ID (e.g. `allenai/DR-Tulu2-4B`)."
    try:
        spec = fetch_model_spec(cleaned)
        rows = estimate_quant_plan(
            spec=spec,
            vram_gb=float(vram_gb),
            context_length=int(context_length),
            kv_cache_type=kv_cache_type,
        )
        return format_plan_markdown(spec, rows, float(vram_gb), int(context_length), kv_cache_type)
    except Exception as exc:
        return f"**Error fetching `{cleaned}`**: `{exc}`"


def recommend_best_quant_json(
    model_id: str,
    vram_gb: float = 16.0,
    context_length: int = 8192,
    kv_cache_type: str = "f16",
) -> str:
    """Return the highest-quality GGUF quantization that fits a target VRAM budget as JSON.

    Args:
        model_id: Hugging Face model repository ID.
        vram_gb: Target GPU memory in GiB.
        context_length: Desired inference context window in tokens.
        kv_cache_type: KV cache precision ('f16', 'q8_0', or 'q4_0').

    Returns:
        JSON string containing model specs, best quantization fit, and existing HF GGUF repos.
    """
    cleaned = model_id.strip()
    spec = fetch_model_spec(cleaned)
    best = recommend_for_vram(
        spec=spec,
        vram_gb=float(vram_gb),
        context_length=int(context_length),
        kv_cache_type=kv_cache_type,
    )
    existing = fetch_existing_gguf_derivatives(cleaned, limit=10)
    return json.dumps(
        {
            "model_id": spec.repo_id,
            "params_b": spec.params_b,
            "model_type": spec.model_type,
            "license": spec.license_name,
            "is_moe": spec.is_moe,
            "has_vision_encoder": spec.has_vision_encoder,
            "recommended": asdict(best) if best else None,
            "existing_gguf_repos": existing,
        },
        indent=2,
    )


def audit_hf_gguf(repo_id: str) -> str:
    """Audit a Hugging Face GGUF repository for base_model linkage, license, quant coverage, and docs.

    Args:
        repo_id: Hugging Face GGUF repository ID (e.g. 'bartowski/allenai_DR-Tulu2-4B-GGUF').

    Returns:
        Markdown audit report with overall 0-100 score and actionable checks.
    """
    cleaned = repo_id.strip()
    if not cleaned:
        return "Please enter a Hugging Face GGUF repository ID."
    try:
        result = audit_gguf_repo(cleaned)
        return format_audit_markdown(result)
    except Exception as exc:
        return f"**Error auditing `{cleaned}`**: `{exc}`"


with gr.Blocks(title="GGUF-Forge Planner & MCP Server") as demo:
    gr.Markdown(
        """
# GGUF-Forge — VRAM Planner, Quant Recommender & GGUF Repo Auditor

Plan local `llama.cpp` GGUF quantizations for any Hugging Face model and audit GGUF Model Cards.
Native **MCP Server** enabled (`mcp_server=True`) for Claude Code / Claude Desktop integration.
Source: [github.com/haolungg/gguf-forge](https://github.com/haolungg/gguf-forge)
"""
    )

    with gr.Tab("VRAM & Quant Planner"):
        with gr.Row():
            model_in = gr.Textbox(
                label="Hugging Face Model ID",
                value="allenai/DR-Tulu2-4B",
                placeholder="org/model-name",
            )
            vram_in = gr.Slider(4, 192, value=16, step=4, label="Target GPU VRAM (GiB)")
        with gr.Row():
            ctx_in = gr.Dropdown(
                choices=[2048, 4096, 8192, 16384, 32768, 65536, 131072],
                value=8192,
                label="Context Length (tokens)",
            )
            kv_in = gr.Dropdown(
                choices=["f16", "q8_0", "q4_0"],
                value="f16",
                label="KV Cache Precision",
            )
        plan_btn = gr.Button("Estimate VRAM & Recommend Quant", variant="primary")
        plan_out = gr.Markdown()
        plan_btn.click(plan_gguf_vram, inputs=[model_in, vram_in, ctx_in, kv_in], outputs=plan_out)

    with gr.Tab("GGUF Repo Auditor"):
        repo_in = gr.Textbox(
            label="Hugging Face GGUF Repo ID",
            placeholder="user/model-GGUF",
        )
        audit_btn = gr.Button("Audit Repository", variant="primary")
        audit_out = gr.Markdown()
        audit_btn.click(audit_hf_gguf, inputs=[repo_in], outputs=audit_out)

    with gr.Tab("Structured JSON (MCP Tool)"):
        with gr.Row():
            j_model = gr.Textbox(label="Model ID", value="allenai/DR-Tulu2-4B")
            j_vram = gr.Number(label="VRAM (GiB)", value=16)
            j_ctx = gr.Number(label="Context", value=8192)
            j_kv = gr.Dropdown(choices=["f16", "q8_0", "q4_0"], value="f16", label="KV Cache")
        j_btn = gr.Button("Get Recommendation JSON")
        j_out = gr.Code(language="json", label="Structured Result")
        j_btn.click(recommend_best_quant_json, inputs=[j_model, j_vram, j_ctx, j_kv], outputs=j_out)


if __name__ == "__main__":
    demo.launch(mcp_server=True)
