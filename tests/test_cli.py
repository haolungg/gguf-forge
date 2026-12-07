"""Unit tests for the gguf-forge CLI subcommands."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from gguf_forge.cli import main
from gguf_forge.pipeline import parse_quants_csv


class TestCLI(unittest.TestCase):
    def test_parse_quants_csv(self) -> None:
        self.assertEqual(parse_quants_csv("q8_0, q4_k_m , iq4_xs"), ("Q8_0", "Q4_K_M", "IQ4_XS"))

    def test_card_subcommand_generates_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bench_path = Path(tmp) / "benchmarks.json"
            out_path = Path(tmp) / "README.md"
            bench_path.write_text(
                json.dumps(
                    {
                        "base_model": "openbmb/MiniCPM5-15B-A2.5B-SFT",
                        "target_repo": "haochenggg/MiniCPM5-15B-A2.5B-SFT-GGUF",
                        "license": "apache-2.0",
                        "benchmarks": [
                            {
                                "filename": "MiniCPM5-15B-A2.5B-SFT-Q4_K_M.gguf",
                                "quant": "Q4_K_M",
                                "size_gib": 8.91,
                                "ppl": 7.12,
                                "used_imatrix": True,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["card", str(bench_path), "-o", str(out_path)])
            self.assertEqual(rc, 0)
            content = out_path.read_text(encoding="utf-8")
            self.assertIn("base_model: openbmb/MiniCPM5-15B-A2.5B-SFT", content)
            self.assertIn("MiniCPM5-15B-A2.5B-SFT-Q4_K_M.gguf", content)


if __name__ == "__main__":
    unittest.main()
