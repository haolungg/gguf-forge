"""gguf-forge: Reproducible imatrix GGUF quantization, VRAM planning, auditing & MCP tools."""

from .card import AuditResult, QuantBenchmark, audit_gguf_repo, generate_model_card
from .hub import HFModelSpec, fetch_model_spec
from .vram import QUANT_SPECS, QuantPlanRow, estimate_quant_plan, recommend_for_vram

__all__ = [
    "__version__",
    "AuditResult",
    "HFModelSpec",
    "QUANT_SPECS",
    "QuantBenchmark",
    "QuantPlanRow",
    "audit_gguf_repo",
    "estimate_quant_plan",
    "fetch_model_spec",
    "generate_model_card",
    "recommend_for_vram",
]

__version__ = "0.1.0"
