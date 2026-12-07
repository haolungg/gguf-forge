"""Unit tests for Model Card generation, perplexity parsing, and GGUF repo auditing."""

from __future__ import annotations

import unittest

from gguf_forge.card import (
    QuantBenchmark,
    evaluate_gguf_repo_audit,
    format_audit_markdown,
    generate_model_card,
    parse_llama_perplexity_output,
)
from gguf_forge.hub import HFModelSpec


class TestModelCardAndAudit(unittest.TestCase):
    def test_parse_llama_perplexity_output(self) -> None:
        sample = (
            "perplexity: calculating perplexity over 32 chunks\n"
            "[1]6.3120,[2]6.4012\n"
            "Final estimate: PPL = 6.4123 +/- 0.03812\n"
        )
        ppl, stderr = parse_llama_perplexity_output(sample)
        self.assertAlmostEqual(ppl or 0.0, 6.4123, places=4)
        self.assertAlmostEqual(stderr or 0.0, 0.03812, places=5)

    def test_generate_model_card_yaml_and_deltas(self) -> None:
        benches = [
            QuantBenchmark("model-Q8_0.gguf", "Q8_0", 4.82, ppl=6.1000, ppl_stderr=0.03, used_imatrix=False),
            QuantBenchmark("model-Q5_K_M.gguf", "Q5_K_M", 3.31, ppl=6.0500, ppl_stderr=0.03, used_imatrix=True),
            QuantBenchmark("model-Q4_K_M.gguf", "Q4_K_M", 2.74, ppl=6.2220, ppl_stderr=0.03, used_imatrix=True),
        ]
        card = generate_model_card(
            base_model="allenai/DR-Tulu2-4B",
            target_repo="haochenggg/DR-Tulu2-4B-GGUF",
            benchmarks=benches,
            license_name="apache-2.0",
        )
        self.assertTrue(card.startswith("---\nbase_model: allenai/DR-Tulu2-4B\n"))
        self.assertIn("base_model_relation: quantized", card)
        self.assertIn("license: apache-2.0", card)
        self.assertIn("| `model-Q8_0.gguf` | `Q8_0` | 4.82 | No | 6.1000 ± 0.0300 | ref |", card)
        self.assertIn("-0.0500 (-0.82%)", card)
        self.assertNotIn("+-", card)
        self.assertIn("+0.1220 (+2.00%)", card)
        self.assertIn("llama-cli -hf haochenggg/DR-Tulu2-4B-GGUF:model-Q4_K_M.gguf", card)

    def test_audit_high_score_repo(self) -> None:
        spec = HFModelSpec(
            repo_id="haochenggg/DR-Tulu2-4B-GGUF",
            params_b=4.54,
            license_name="apache-2.0",
            tags=["gguf", "base_model:allenai/DR-Tulu2-4B", "license:apache-2.0"],
            card_data={"base_model": "allenai/DR-Tulu2-4B", "license": "apache-2.0"},
            siblings=[
                "README.md",
                "DR-Tulu2-4B-Q8_0.gguf",
                "DR-Tulu2-4B-Q6_K.gguf",
                "DR-Tulu2-4B-Q4_K_M.gguf",
            ],
        )
        readme = (
            "---\nbase_model: allenai/DR-Tulu2-4B\n---\n"
            + ("Detailed documentation for running GGUF models locally. " * 10)
            + "\n| File | Quant |\n| :--- | :--- |\n| a | Q4_K_M |\n"
            + "```bash\nllama-cli -hf haochenggg/DR-Tulu2-4B-GGUF:DR-Tulu2-4B-Q4_K_M.gguf\n```\n"
        )
        res = evaluate_gguf_repo_audit(spec, readme)
        self.assertEqual(res.score, 100)
        md = format_audit_markdown(res)
        self.assertIn("100/100", md)

    def test_audit_flags_missing_base_model(self) -> None:
        spec = HFModelSpec(
            repo_id="someone/bad-gguf",
            params_b=0.0,
            license_name=None,
            tags=["gguf"],
            card_data={},
            siblings=["only-one.gguf"],
        )
        res = evaluate_gguf_repo_audit(spec, "short readme")
        self.assertLess(res.score, 50)
        failed = [c.name for c in res.checks if c.status == "fail"]
        self.assertIn("base_model linkage", failed)
        self.assertIn("License metadata", failed)


if __name__ == "__main__":
    unittest.main()
