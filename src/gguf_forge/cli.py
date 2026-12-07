"""Command-line interface for gguf-forge."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from . import __version__
from .card import (
    QuantBenchmark,
    audit_gguf_repo,
    format_audit_markdown,
    generate_model_card,
)
from .hub import fetch_existing_gguf_derivatives, fetch_model_spec
from .pipeline import PipelineConfig, parse_quants_csv, run_quantization_pipeline
from .vram import estimate_quant_plan, format_plan_markdown


def _cmd_plan(args: argparse.Namespace) -> int:
    spec = fetch_model_spec(args.model)
    existing = fetch_existing_gguf_derivatives(args.model) if args.check_existing else []

    if args.json:
        payload = {
            "model": asdict(spec),
            "existing_ggufs": existing,
            "plans": {},
        }
        for vram in args.vram:
            rows = estimate_quant_plan(
                spec=spec,
                vram_gb=vram,
                context_length=args.context,
                kv_cache_type=args.kv_cache,
            )
            payload["plans"][f"{vram:g}GB"] = [asdict(r) for r in rows]
        print(json.dumps(payload, indent=2))
        return 0

    for idx, vram in enumerate(args.vram):
        if idx > 0:
            print()
        rows = estimate_quant_plan(
            spec=spec,
            vram_gb=vram,
            context_length=args.context,
            kv_cache_type=args.kv_cache,
        )
        print(format_plan_markdown(spec, rows, vram, args.context, args.kv_cache))

    if args.check_existing:
        print()
        print(f"Existing GGUF repos linked via HF Model Tree ({len(existing)}):")
        for repo in existing[:10]:
            print(f"  - https://huggingface.co/{repo}")
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    result = audit_gguf_repo(args.repo)
    if args.json:
        print(json.dumps(asdict(result), indent=2))
    else:
        print(format_audit_markdown(result))
    return 0


def _cmd_card(args: argparse.Namespace) -> int:
    raw = json.loads(Path(args.benchmarks_json).read_text(encoding="utf-8"))
    bench_items = [QuantBenchmark(**item) for item in raw.get("benchmarks", [])]
    md = generate_model_card(
        base_model=args.base_model or raw["base_model"],
        target_repo=args.target_repo or raw["target_repo"],
        benchmarks=bench_items,
        license_name=args.license or raw.get("license", "apache-2.0"),
        quantized_by=args.quantized_by,
        pipeline_tag=args.pipeline_tag,
        calibration_dataset=args.calibration,
    )
    if args.output:
        Path(args.output).write_text(md, encoding="utf-8")
        print(f"Wrote Model Card to {args.output}")
    else:
        print(md)
    return 0


def _cmd_quantize(args: argparse.Namespace) -> int:
    cfg = PipelineConfig(
        base_model=args.base_model,
        target_repo=args.target_repo,
        llama_cpp_dir=Path(args.llama_cpp_dir),
        work_dir=Path(args.work_dir),
        quants=parse_quants_csv(args.quants),
        outtype=args.outtype,
        calibration_file=Path(args.calibration) if args.calibration else None,
        imatrix_chunks=args.imatrix_chunks,
        ppl_chunks=args.ppl_chunks,
        gpu_layers=args.gpu_layers,
        quantized_by=args.quantized_by,
        export_mmproj=args.mmproj,
        keep_base_gguf=args.keep_base_gguf,
        push_to_hub=args.push_to_hub,
        dry_run=args.dry_run,
    )
    run_quantization_pipeline(cfg)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gguf-forge",
        description="Automated imatrix GGUF quantization, VRAM planner, Model Card generator & repo auditor.",
    )
    parser.add_argument("--version", action="version", version=f"gguf-forge {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # plan
    p_plan = sub.add_parser("plan", help="Estimate GGUF VRAM & recommend quantization levels for a HF model.")
    p_plan.add_argument("model", help="Hugging Face model ID (e.g. allenai/DR-Tulu2-4B)")
    p_plan.add_argument("--vram", type=float, nargs="+", default=[16.0], help="Target GPU VRAM in GiB (e.g. 8 16 24)")
    p_plan.add_argument("--context", type=int, default=8192, help="Context length in tokens (default: 8192)")
    p_plan.add_argument(
        "--kv-cache",
        default="f16",
        choices=["f16", "bf16", "q8_0", "q4_0"],
        help="KV cache precision (default: f16)",
    )
    p_plan.add_argument("--check-existing", action="store_true", help="Also list existing GGUF derivatives on HF Hub")
    p_plan.add_argument("--json", action="store_true", help="Output structured JSON")
    p_plan.set_defaults(func=_cmd_plan)

    # audit
    p_audit = sub.add_parser("audit", help="Audit a Hugging Face GGUF repo for Model Tree & card best practices.")
    p_audit.add_argument("repo", help="Hugging Face GGUF repo ID")
    p_audit.add_argument("--json", action="store_true", help="Output structured JSON")
    p_audit.set_defaults(func=_cmd_audit)

    # card
    p_card = sub.add_parser("card", help="Generate a Hugging Face GGUF Model Card from a benchmarks.json file.")
    p_card.add_argument("benchmarks_json", help="Path to benchmarks.json")
    p_card.add_argument("--base-model", help="Override base_model repo ID")
    p_card.add_argument("--target-repo", help="Override target GGUF repo ID")
    p_card.add_argument("--license", help="Override license identifier")
    p_card.add_argument("--quantized-by", default="haochenggg", help="Hugging Face username")
    p_card.add_argument("--pipeline-tag", default="text-generation", help="HF pipeline_tag")
    p_card.add_argument("--calibration", default="wikitext-2-raw-v1", help="Calibration dataset name")
    p_card.add_argument("-o", "--output", help="Write README.md to file instead of stdout")
    p_card.set_defaults(func=_cmd_card)

    # quantize
    p_quant = sub.add_parser("quantize", help="Run reproducible llama.cpp imatrix quantization & PPL benchmark.")
    p_quant.add_argument("--base-model", required=True, help="Source Hugging Face model ID")
    p_quant.add_argument("--target-repo", required=True, help="Destination Hugging Face GGUF repo ID")
    p_quant.add_argument("--llama-cpp-dir", required=True, help="Path to compiled llama.cpp directory")
    p_quant.add_argument("--work-dir", default="./work", help="Working directory for downloads and outputs")
    p_quant.add_argument("--quants", default="Q8_0,Q6_K,Q5_K_M,Q4_K_M,IQ4_XS,Q3_K_M", help="Comma-separated quants")
    p_quant.add_argument("--outtype", default="bf16", choices=["bf16", "f16"], help="Base conversion precision")
    p_quant.add_argument("--calibration", help="Path to calibration text file for llama-imatrix & perplexity")
    p_quant.add_argument("--imatrix-chunks", type=int, default=64, help="Chunks for llama-imatrix")
    p_quant.add_argument("--ppl-chunks", type=int, default=32, help="Chunks for llama-perplexity (0 to skip)")
    p_quant.add_argument("--gpu-layers", type=int, default=99, help="GPU offload layers (-ngl)")
    p_quant.add_argument("--quantized-by", default="haochenggg", help="HF username for Model Card")
    p_quant.add_argument("--mmproj", action="store_true", help="Force export multimodal vision mmproj GGUF")
    p_quant.add_argument("--keep-base-gguf", action="store_true", help="Keep unquantized BF16/F16 GGUF")
    p_quant.add_argument("--push-to-hub", action="store_true", help="Upload outputs to Hugging Face Hub")
    p_quant.add_argument("--dry-run", action="store_true", help="Print commands without executing them")
    p_quant.set_defaults(func=_cmd_quantize)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
