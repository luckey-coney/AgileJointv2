"""Exercise the complete v2 run with synthetic vision and tiny real Llama weights."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from test_prellm import pinned_runtime_available


@unittest.skipUnless(pinned_runtime_available(), "requires pinned local Torch/Transformers")
class PipelineTests(unittest.TestCase):
    def build_runtime(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        from joint_pruning.decoder import LayerwiseDecoder
        from joint_pruning.prellm import PreLLMRuntime
        torch.set_num_threads(1)
        torch.manual_seed(1031)
        cfg = LlamaConfig(vocab_size=43, hidden_size=32, intermediate_size=48,
                          num_hidden_layers=2, num_attention_heads=4,
                          num_key_value_heads=2, max_position_embeddings=1024,
                          eos_token_id=None, pad_token_id=0)
        cfg._attn_implementation = "eager"
        model = LlamaForCausalLM(cfg).eval()
        features = torch.randn(1, 576, 32)
        attention = torch.rand(1, 4, 576)
        class Tower:
            config = SimpleNamespace(patch_size=14)
            select_layer = -2
            def __call__(self, pixels):
                return features.clone(), attention.clone()
        model.get_vision_tower = lambda: Tower()
        model.get_model = lambda: model.model
        model.model.mm_projector = torch.nn.Identity()
        runtime = PreLLMRuntime.__new__(PreLLMRuntime)
        runtime.model, runtime.decoder = model, LayerwiseDecoder(model)
        runtime.torch, runtime.device, runtime.dtype = torch, torch.device("cpu"), torch.float32
        runtime.context_length, runtime.image_processor = 1024, None
        runtime.tokenizer = SimpleNamespace(eos_token_id=None, pad_token_id=0, bos_token_id=1,
            decode=lambda ids, **kw: " ".join(str(i) for i in ids))
        runtime._prompt = lambda question, suffix: (question + suffix, [1, -200, 5, 6], [2], 1)
        return runtime, features

    def run_case(self, runtime, config, method):
        import sys
        import torch
        from PIL import Image
        fake_mm = SimpleNamespace(process_images=lambda *a: torch.zeros(1, 3, 336, 336))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"llava.mm_utils": fake_mm}):
            path = Path(tmp) / "image.png"
            Image.new("RGB", (12, 12)).save(path)
            return runtime.run(path, "question?", config, max_new_tokens=3, method=method)

    def test_zero_and_baseline_skip_auxiliary_and_match_tokens(self):
        import torch
        from joint_pruning.global_config import GlobalConfig
        runtime, features = self.build_runtime()
        original = features.clone()
        cfg = GlobalConfig(lambda_q=0, mu=0)
        with patch("joint_pruning.prellm.auxiliary_question_relevance", side_effect=AssertionError("unused auxiliary")):
            baseline = self.run_case(runtime, cfg, "agile64")
            zero = self.run_case(runtime, cfg, "joint")
        for key in ("selected_indices", "generated_token_ids", "prediction"):
            self.assertEqual(baseline[key], zero[key])
        self.assertEqual(zero["timings_ms"]["auxiliary"], 0)
        self.assertEqual(zero["input_audit"]["auxiliary_depth"], 0)
        torch.testing.assert_close(features, original, atol=0, rtol=0)

    def test_full_pipeline_selects_original_tokens_and_discards_auxiliary_state(self):
        import torch
        from joint_pruning.global_config import GlobalConfig
        from joint_pruning.prellm import gather_original_inputs
        runtime, features = self.build_runtime()
        gathered = []
        def capture(inputs, positions, indices):
            result = gather_original_inputs(inputs, positions, indices)
            torch.testing.assert_close(inputs[0, positions], features[0], atol=0, rtol=0)
            gathered.append(result[1])
            return result
        with patch("joint_pruning.prellm.gather_original_inputs", side_effect=capture):
            result = self.run_case(runtime, GlobalConfig(), "joint")
        self.assertEqual(len(gathered), 1)
        self.assertEqual(len(set(result["selected_indices"])), 64)
        audit = result["main_input_audit"]
        self.assertTrue(audit["initial_past_is_none"])
        self.assertFalse(audit["auxiliary_cache_reused"])
        self.assertEqual(audit["auxiliary_depth"], 2)
        self.assertEqual(audit["main_input_tokens"], 67)
        self.assertEqual(audit["prefill_cache_lengths"], [67, 67])
        self.assertEqual(audit["final_cache_lengths"], [69, 69])
        self.assertEqual(result["input_audit"]["question_token_ids"], [5])
        self.assertEqual(audit["compact_position_ids"], list(range(67)))
        from joint_pruning.experiment import _validate_prellm_record, _validate_auxiliary_depth
        result.update(question_id=1, image_sha256='synthetic', references=None)
        _validate_prellm_record(result, 64)
        _validate_auxiliary_depth(result, GlobalConfig(), 'joint')


if __name__ == "__main__":
    unittest.main()
