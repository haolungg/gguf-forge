"""Zero-dependency Hugging Face Hub REST API client for model metadata inspection."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any

HF_API_BASE = "https://huggingface.co/api"
HF_RAW_BASE = "https://huggingface.co"


@dataclass(frozen=True)
class HFModelSpec:
    """Normalized architectural and metadata snapshot of a Hugging Face model repository."""

    repo_id: str
    params_b: float
    model_type: str = "unknown"
    architectures: list[str] = field(default_factory=list)
    license_name: str | None = None
    pipeline_tag: str | None = None
    num_hidden_layers: int = 32
    hidden_size: int = 4096
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    max_position_embeddings: int = 32768
    is_moe: bool = False
    num_experts: int | None = None
    num_experts_per_tok: int | None = None
    has_vision_encoder: bool = False
    tags: list[str] = field(default_factory=list)
    card_data: dict[str, Any] = field(default_factory=dict)
    siblings: list[str] = field(default_factory=list)
    downloads: int = 0
    likes: int = 0


def _http_get_json(url: str, token: str | None = None, timeout: float = 15.0) -> Any:
    headers = {"User-Agent": "gguf-forge/0.1.0 (+https://github.com/haolungg/gguf-forge)"}
    auth_token = token or os.environ.get("HF_TOKEN")
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_get_text(url: str, token: str | None = None, timeout: float = 15.0) -> str:
    headers = {"User-Agent": "gguf-forge/0.1.0 (+https://github.com/haolungg/gguf-forge)"}
    auth_token = token or os.environ.get("HF_TOKEN")
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _extract_text_config(raw_cfg: dict[str, Any]) -> dict[str, Any]:
    """Unwrap nested text_config present in multimodal VLMs (Qwen-VL, Gemma3, etc.)."""
    if isinstance(raw_cfg.get("text_config"), dict):
        merged = dict(raw_cfg)
        merged.update(raw_cfg["text_config"])
        return merged
    return raw_cfg


def parse_model_spec(
    repo_id: str,
    api_payload: dict[str, Any],
    raw_config: dict[str, Any] | None = None,
) -> HFModelSpec:
    """Build an :class:`HFModelSpec` from Hugging Face API info and optional config.json."""
    tags = list(api_payload.get("tags") or [])
    card_data = dict(api_payload.get("cardData") or {})
    siblings = [
        item["rfilename"]
        for item in (api_payload.get("siblings") or [])
        if isinstance(item, dict) and item.get("rfilename")
    ]

    merged_cfg: dict[str, Any] = {}
    if isinstance(api_payload.get("config"), dict):
        merged_cfg.update(api_payload["config"])
    if isinstance(raw_config, dict):
        merged_cfg.update(raw_config)
    text_cfg = _extract_text_config(merged_cfg)

    safetensors = api_payload.get("safetensors") or {}
    total_params = safetensors.get("total") if isinstance(safetensors, dict) else None
    params_b = round(float(total_params) / 1e9, 3) if total_params else 0.0

    # Fallback parameter estimation from config if safetensors metadata is absent
    num_layers = int(text_cfg.get("num_hidden_layers") or text_cfg.get("n_layer") or 32)
    hidden_size = int(text_cfg.get("hidden_size") or text_cfg.get("n_embd") or 4096)
    num_heads = int(text_cfg.get("num_attention_heads") or text_cfg.get("n_head") or 32)
    num_kv_heads = int(
        text_cfg.get("num_key_value_heads")
        or text_cfg.get("num_kv_heads")
        or num_heads
    )
    head_dim = int(text_cfg.get("head_dim") or max(1, hidden_size // max(1, num_heads)))
    max_pos = int(
        text_cfg.get("max_position_embeddings")
        or text_cfg.get("seq_length")
        or text_cfg.get("n_positions")
        or 32768
    )

    num_experts = (
        text_cfg.get("num_local_experts")
        or text_cfg.get("num_experts")
        or text_cfg.get("n_routed_experts")
    )
    num_experts_per_tok = text_cfg.get("num_experts_per_tok") or text_cfg.get("top_k")
    is_moe = bool(num_experts and int(num_experts) > 1)

    if params_b == 0.0 and raw_config:
        # Rough dense fallback: ~12 * L * d^2 + vocab * d
        vocab = int(text_cfg.get("vocab_size") or 32000)
        est = (12.0 * num_layers * hidden_size * hidden_size + 2.0 * vocab * hidden_size) / 1e9
        params_b = round(est, 2)

    licenses = [t.split("license:", 1)[1] for t in tags if t.startswith("license:")]
    license_name = card_data.get("license") or (licenses[0] if licenses else None)
    if isinstance(license_name, list):
        license_name = license_name[0] if license_name else None

    has_vision = bool(
        merged_cfg.get("vision_config")
        or api_payload.get("pipeline_tag") == "image-text-to-text"
        or any("vision" in str(a).lower() or "vl" in str(a).lower() for a in (merged_cfg.get("architectures") or []))
    )

    return HFModelSpec(
        repo_id=repo_id,
        params_b=params_b,
        model_type=str(merged_cfg.get("model_type") or text_cfg.get("model_type") or "unknown"),
        architectures=list(merged_cfg.get("architectures") or []),
        license_name=str(license_name) if license_name else None,
        pipeline_tag=api_payload.get("pipeline_tag"),
        num_hidden_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        max_position_embeddings=max_pos,
        is_moe=is_moe,
        num_experts=int(num_experts) if num_experts else None,
        num_experts_per_tok=int(num_experts_per_tok) if num_experts_per_tok else None,
        has_vision_encoder=has_vision,
        tags=tags,
        card_data=card_data,
        siblings=siblings,
        downloads=int(api_payload.get("downloads") or 0),
        likes=int(api_payload.get("likes") or 0),
    )


def fetch_model_spec(repo_id: str, token: str | None = None, timeout: float = 15.0) -> HFModelSpec:
    """Fetch live repository metadata and config.json from Hugging Face Hub."""
    encoded = urllib.parse.quote(repo_id, safe="/")
    api_payload = _http_get_json(f"{HF_API_BASE}/models/{encoded}", token=token, timeout=timeout)

    raw_config: dict[str, Any] | None = None
    try:
        raw_config = _http_get_json(
            f"{HF_RAW_BASE}/{encoded}/raw/main/config.json",
            token=token,
            timeout=timeout,
        )
    except (urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError):
        raw_config = None

    return parse_model_spec(repo_id=repo_id, api_payload=api_payload, raw_config=raw_config)


def fetch_readme_text(repo_id: str, token: str | None = None, timeout: float = 15.0) -> str:
    """Fetch raw README.md from a Hugging Face model repository."""
    encoded = urllib.parse.quote(repo_id, safe="/")
    try:
        return _http_get_text(f"{HF_RAW_BASE}/{encoded}/raw/main/README.md", token=token, timeout=timeout)
    except (urllib.error.URLError, urllib.error.HTTPError):
        return ""


def fetch_existing_gguf_derivatives(
    base_model_id: str,
    token: str | None = None,
    limit: int = 20,
    timeout: float = 15.0,
) -> list[str]:
    """List existing GGUF repositories linked to `base_model_id` via HF Model Tree."""
    q = urllib.parse.quote(f"base_model:{base_model_id}", safe="")
    url = f"{HF_API_BASE}/models?filter=gguf&filter={q}&limit={limit}"
    try:
        items = _http_get_json(url, token=token, timeout=timeout)
        return [item["id"] for item in items if isinstance(item, dict) and item.get("id")]
    except (urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError):
        return []
