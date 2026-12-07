"""Unit tests for GGUF VRAM estimation and GQA KV-cache calculations."""

from __future__ import annotations

import unittest

from gguf_forge.hub import HFModelSpec, parse_model_spec
from gguf_forge.vram import (
    estimate_kv_cache_gib,
    estimate_quant_plan,
    estimate_weights_gib,
    format_plan_markdown,
    recommend_for_vram,
)


class TestVRAMPlanner(unittest.TestCase):
    def setUp(self) -> None:
        self.spec_4b = HFModelSpec(
            repo_id="allenai/DR-Tulu2-4B",
            params_b=4.54,
            model_type="qwen3_5",
            license_name="apache-2.0",
            num_hidden_layers=36,
            hidden_size=2560,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            max_position_embeddings=32768,
        )

    def test_estimate_weights_gib_monotonic(self) -> None:
        q8 = estimate_weights_gib(8.0, 8.50)
        q4 = estimate_weights_gib(8.0, 4.85)
        iq2 = estimate_weights_gib(8.0, 2.06)
        self.assertGreater(q8, q4)
        self.assertGreater(q4, iq2)
        self.assertAlmostEqual(q8, 7.92, delta=0.1)

    def test_gqa_kv_cache_scales_with_precision(self) -> None:
        kv_f16 = estimate_kv_cache_gib(32, 8, 128, 8192, "f16")
        kv_q8 = estimate_kv_cache_gib(32, 8, 128, 8192, "q8_0")
        kv_q4 = estimate_kv_cache_gib(32, 8, 128, 8192, "q4_0")
        # 2 * 32 * 8 * 128 * 8192 * 2 bytes = 1,073,741,824 bytes = 1.0 GiB
        self.assertAlmostEqual(kv_f16, 1.0, places=3)
        self.assertLess(kv_q8, kv_f16)
        self.assertLess(kv_q4, kv_q8)

    def test_invalid_kv_cache_type_raises(self) -> None:
        with self.assertRaises(ValueError):
            estimate_kv_cache_gib(32, 8, 128, 4096, "int3")

    def test_recommend_for_vram_picks_highest_fitting_quant(self) -> None:
        rec_16 = recommend_for_vram(self.spec_4b, vram_gb=16.0, context_length=8192)
        self.assertIsNotNone(rec_16)
        assert rec_16 is not None
        self.assertEqual(rec_16.quant, "Q8_0")

        rec_4 = recommend_for_vram(self.spec_4b, vram_gb=4.0, context_length=4096, kv_cache_type="q8_0")
        self.assertIsNotNone(rec_4)
        assert rec_4 is not None
        self.assertEqual(rec_4.quant, "Q5_K_M")
        self.assertTrue(rec_4.fits)

        rec_3 = recommend_for_vram(self.spec_4b, vram_gb=3.5, context_length=4096, kv_cache_type="q8_0")
        self.assertIsNotNone(rec_3)
        assert rec_3 is not None
        self.assertIn(rec_3.quant, {"Q4_K_M", "IQ4_XS", "Q3_K_M"})
        self.assertTrue(rec_3.fits)

    def test_vlm_text_config_and_moe_parsing(self) -> None:
        payload = {
            "tags": ["license:mit", "transformers"],
            "pipeline_tag": "image-text-to-text",
            "safetensors": {"total": 4_500_000_000},
            "siblings": [{"rfilename": "config.json"}],
        }
        raw_cfg = {
            "model_type": "qwen3_5",
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "vision_config": {"hidden_size": 1152},
            "text_config": {
                "num_hidden_layers": 28,
                "hidden_size": 2048,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "head_dim": 128,
            },
        }
        spec = parse_model_spec("microsoft/Sico-GUI-4B", payload, raw_cfg)
        self.assertTrue(spec.has_vision_encoder)
        self.assertEqual(spec.num_hidden_layers, 28)
        self.assertEqual(spec.num_key_value_heads, 4)
        self.assertEqual(spec.license_name, "mit")

    def test_format_plan_markdown_contains_headers(self) -> None:
        rows = estimate_quant_plan(self.spec_4b, vram_gb=8.0, context_length=8192)
        md = format_plan_markdown(self.spec_4b, rows, 8.0, 8192, "f16")
        self.assertIn("allenai/DR-Tulu2-4B", md)
        self.assertIn("`Q4_K_M`", md)
        self.assertIn("**Recommended**:", md)


if __name__ == "__main__":
    unittest.main()
