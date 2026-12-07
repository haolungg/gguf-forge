"""Reproducible llama.cpp imatrix GGUF quantization, perplexity benchmarking & HF upload pipeline."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from .card import QuantBenchmark, generate_model_card, parse_llama_perplexity_output
from .hub import fetch_model_spec

DEFAULT_QUANTS: tuple[str, ...] = ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "IQ4_XS", "Q3_K_M")

# Quants that directly benefit from --imatrix during llama-quantize
IMATRIX_QUANTS: frozenset[str] = frozenset(
    {
        "Q5_K_M",
        "Q5_K_S",
        "Q4_K_M",
        "Q4_K_S",
        "IQ4_XS",
        "IQ4_NL",
        "Q3_K_L",
        "Q3_K_M",
        "Q3_K_S",
        "IQ3_M",
        "IQ3_XS",
        "IQ3_XXS",
        "Q2_K",
        "IQ2_M",
        "IQ2_S",
        "IQ2_XS",
        "IQ2_XXS",
    }
)


@dataclass
class PipelineConfig:
    """Configuration for a reproducible imatrix GGUF quantization & benchmark run."""

    base_model: str
    target_repo: str
    llama_cpp_dir: Path
    work_dir: Path
    quants: tuple[str, ...] = DEFAULT_QUANTS
    outtype: str = "bf16"
    calibration_file: Path | None = None
    imatrix_chunks: int = 64
    ppl_chunks: int = 32
    gpu_layers: int = 99
    quantized_by: str = "haochenggg"
    export_mmproj: bool = False
    keep_base_gguf: bool = False
    push_to_hub: bool = False
    dry_run: bool = False


def _run_cmd(cmd: list[str], dry_run: bool = False, capture: bool = False) -> subprocess.CompletedProcess[str]:
    printable = " ".join(str(c) for c in cmd)
    print(f"[gguf-forge] $ {printable}", flush=True)
    if dry_run:
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
    return subprocess.run(
        cmd,
        check=True,
        text=True,
        capture_output=capture,
    )


def _resolve_binary(llama_cpp_dir: Path, name: str) -> Path:
    candidates = [
        llama_cpp_dir / "build" / "bin" / name,
        llama_cpp_dir / "build" / name,
        llama_cpp_dir / name,
    ]
    for path in candidates:
        if path.exists():
            return path
    which = shutil.which(name)
    if which:
        return Path(which)
    return candidates[0]


def _file_size_gib(path: Path) -> float:
    if not path.exists():
        return 0.0
    return round(path.stat().st_size / (1024**3), 2)


def run_quantization_pipeline(cfg: PipelineConfig) -> list[QuantBenchmark]:
    """Execute end-to-end download -> convert -> imatrix -> quantize -> PPL -> card -> optional push."""
    spec = fetch_model_spec(cfg.base_model)
    short_name = cfg.base_model.split("/")[-1]
    model_dir = cfg.work_dir / "hf_model" / short_name
    out_dir = cfg.work_dir / "gguf_out" / short_name
    out_dir.mkdir(parents=True, exist_ok=True)

    convert_script = cfg.llama_cpp_dir / "convert_hf_to_gguf.py"
    imatrix_bin = _resolve_binary(cfg.llama_cpp_dir, "llama-imatrix")
    quantize_bin = _resolve_binary(cfg.llama_cpp_dir, "llama-quantize")
    ppl_bin = _resolve_binary(cfg.llama_cpp_dir, "llama-perplexity")

    # 1. Download Hugging Face base model
    if not model_dir.exists() or not any(model_dir.glob("*.safetensors")):
        model_dir.mkdir(parents=True, exist_ok=True)
        _run_cmd(
            [
                "python3",
                "-c",
                (
                    "from huggingface_hub import snapshot_download; "
                    f"snapshot_download({cfg.base_model!r}, local_dir={str(model_dir)!r})"
                ),
            ],
            dry_run=cfg.dry_run,
        )

    # 2. Convert HF weights -> BF16/F16 GGUF (+ optional mmproj for VLMs)
    base_gguf = out_dir / f"{short_name}-{cfg.outtype.upper()}.gguf"
    if not base_gguf.exists():
        _run_cmd(
            [
                "python3",
                str(convert_script),
                str(model_dir),
                "--outfile",
                str(base_gguf),
                "--outtype",
                cfg.outtype,
            ],
            dry_run=cfg.dry_run,
        )

    mmproj_filename: str | None = None
    if cfg.export_mmproj or spec.has_vision_encoder:
        mmproj_path = out_dir / f"mmproj-{short_name}-f16.gguf"
        mmproj_filename = mmproj_path.name
        if not mmproj_path.exists():
            _run_cmd(
                [
                    "python3",
                    str(convert_script),
                    str(model_dir),
                    "--mmproj",
                    "--outfile",
                    str(mmproj_path),
                    "--outtype",
                    "f16",
                ],
                dry_run=cfg.dry_run,
            )

    # 3. Compute importance matrix if calibration text is provided
    imatrix_path = out_dir / f"{short_name}.imatrix.dat"
    has_imatrix = False
    if cfg.calibration_file is not None:
        has_imatrix = True
        if not imatrix_path.exists():
            _run_cmd(
                [
                    str(imatrix_bin),
                    "-m",
                    str(base_gguf),
                    "-f",
                    str(cfg.calibration_file),
                    "-o",
                    str(imatrix_path),
                    "--chunks",
                    str(cfg.imatrix_chunks),
                    "-ngl",
                    str(cfg.gpu_layers),
                ],
                dry_run=cfg.dry_run,
            )

    # 4. Quantize requested tiers & measure perplexity
    benchmarks: list[QuantBenchmark] = []
    for quant in cfg.quants:
        q_upper = quant.upper()
        q_file = out_dir / f"{short_name}-{q_upper}.gguf"
        use_imatrix = has_imatrix and q_upper in IMATRIX_QUANTS

        if not q_file.exists():
            cmd = [str(quantize_bin)]
            if use_imatrix:
                cmd.extend(["--imatrix", str(imatrix_path)])
            cmd.extend([str(base_gguf), str(q_file), q_upper])
            _run_cmd(cmd, dry_run=cfg.dry_run)

        ppl: float | None = None
        ppl_err: float | None = None
        if cfg.calibration_file is not None and cfg.ppl_chunks > 0:
            res = _run_cmd(
                [
                    str(ppl_bin),
                    "-m",
                    str(q_file),
                    "-f",
                    str(cfg.calibration_file),
                    "--chunks",
                    str(cfg.ppl_chunks),
                    "-ngl",
                    str(cfg.gpu_layers),
                ],
                dry_run=cfg.dry_run,
                capture=True,
            )
            ppl, ppl_err = parse_llama_perplexity_output(res.stdout + "\n" + res.stderr)

        benchmarks.append(
            QuantBenchmark(
                filename=q_file.name,
                quant=q_upper,
                size_gib=_file_size_gib(q_file),
                ppl=ppl,
                ppl_stderr=ppl_err,
                used_imatrix=use_imatrix,
            )
        )

    # 5. Write benchmark JSON and Hugging Face Model Card
    bench_json = out_dir / "benchmarks.json"
    if not cfg.dry_run:
        bench_json.write_text(
            json.dumps(
                {
                    "base_model": cfg.base_model,
                    "target_repo": cfg.target_repo,
                    "license": spec.license_name or "apache-2.0",
                    "benchmarks": [asdict(b) for b in benchmarks],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        card_md = generate_model_card(
            base_model=cfg.base_model,
            target_repo=cfg.target_repo,
            benchmarks=benchmarks,
            license_name=spec.license_name or "apache-2.0",
            quantized_by=cfg.quantized_by,
            pipeline_tag=spec.pipeline_tag or "text-generation",
            calibration_dataset=cfg.calibration_file.name if cfg.calibration_file else "none",
            has_mmproj=bool(mmproj_filename),
            mmproj_filename=mmproj_filename,
        )
        (out_dir / "README.md").write_text(card_md, encoding="utf-8")

    # 6. Optionally remove unquantized BF16 intermediate before upload
    if not cfg.keep_base_gguf and not cfg.dry_run and base_gguf.exists():
        base_gguf.unlink()

    # 7. Optionally push folder to Hugging Face Hub
    if cfg.push_to_hub:
        token = os.environ.get("HF_TOKEN")
        if not token and not cfg.dry_run:
            raise RuntimeError("HF_TOKEN environment variable is required when --push-to-hub is set.")
        _run_cmd(
            [
                "python3",
                "-c",
                (
                    "import os; from huggingface_hub import HfApi; "
                    "api = HfApi(token=os.environ.get('HF_TOKEN')); "
                    f"api.create_repo({cfg.target_repo!r}, repo_type='model', exist_ok=True); "
                    f"api.upload_folder(folder_path={str(out_dir)!r}, repo_id={cfg.target_repo!r}, "
                    "repo_type='model', commit_message='Add imatrix GGUF quantizations and benchmarks')"
                ),
            ],
            dry_run=cfg.dry_run,
        )

    return benchmarks


def parse_quants_csv(raw: str | Sequence[str]) -> tuple[str, ...]:
    """Parse comma-separated quantization list into normalized uppercase tuple."""
    if isinstance(raw, str):
        items = [x.strip().upper() for x in raw.split(",") if x.strip()]
    else:
        items = [x.strip().upper() for x in raw if x.strip()]
    if not items:
        return DEFAULT_QUANTS
    return tuple(items)
