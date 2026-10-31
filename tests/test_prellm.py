"""Pre-LLM contracts on random tiny weights; no downloads or task-score claims."""
import importlib.metadata
import importlib.util
from types import SimpleNamespace
import unittest


def pinned_runtime_available():
    try:
        return (importlib.util.find_spec("torch") is not None
                and importlib.metadata.version("transformers") == "4.37.2")
    except importlib.metadata.PackageNotFoundError:
        return False


class ImportTests(unittest.TestCase):
    def test_runtime_reuses_original_loader(self):
        from joint_pruning.prellm import PreLLMRuntime
        from joint_pruning.runtime import Runtime
        self.assertTrue(issubclass(PreLLMRuntime, Runtime))
        self.assertIs(PreLLMRuntime.__init__, Runtime.__init__)


@unittest.skipUnless(pinned_runtime_available(), "requires installed torch and transformers==4.37.2")
class PreLLMTests(unittest.TestCase):
    def setUp(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        from joint_pruning.decoder import LayerwiseDecoder
        from joint_pruning.prellm import PreLLMRuntime
        torch.manual_seed(73)
        torch.set_num_threads(1)
        config = LlamaConfig(vocab_size=43, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=4, num_attention_heads=4,
                             num_key_value_heads=2, max_position_embeddings=128,
                             attention_dropout=0.0, eos_token_id=None, pad_token_id=0)
        config._attn_implementation = "eager"
        self.model = LlamaForCausalLM(config).eval()
        self.decoder = LayerwiseDecoder(self.model)
        self.runtime = PreLLMRuntime.__new__(PreLLMRuntime)
        self.runtime.model, self.runtime.decoder = self.model, self.decoder
        self.runtime.torch, self.runtime.device = torch, torch.device("cpu")
        self.runtime.tokenizer = SimpleNamespace(eos_token_id=None, pad_token_id=0, bos_token_id=1)
        self.ids = torch.tensor([[1, 5, 8, 4, 7, 9, 11, 12, 3, 6]])
        self.inputs = self.model.model.embed_tokens(self.ids).detach()
        self.visual, self.question = [2, 3, 4, 5, 6, 7], [8]

    def test_auxiliary_matches_old_capture_and_preserves_original_input(self):
        import torch
        from joint_pruning.prellm import auxiliary_question_relevance
        original = self.inputs.clone()
        with torch.inference_mode():
            for depth in (1, 2, 4):
                actual = auxiliary_question_relevance(
                    self.decoder, self.inputs, self.visual, self.question, depth)
                reference = self.decoder.prefill(self.inputs, self.visual, self.question, depth,
                                                 lambda q: list(range(len(self.visual))))
                torch.testing.assert_close(actual, reference.raw_relevance, atol=2e-7, rtol=2e-5)
        torch.testing.assert_close(self.inputs, original, atol=0, rtol=0)

    def test_final_auxiliary_layer_only_computes_qk(self):
        from joint_pruning.prellm import auxiliary_question_relevance
        seen = []
        final = self.decoder.layers[1]
        handles = [module.register_forward_hook(lambda m, a, o, label=label: seen.append(label))
                   for label, module in (("q", final.self_attn.q_proj), ("k", final.self_attn.k_proj),
                                         ("v", final.self_attn.v_proj), ("o", final.self_attn.o_proj),
                                         ("mlp", final.mlp))]
        try:
            auxiliary_question_relevance(self.decoder, self.inputs, self.visual, self.question, 2)
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(seen, ["q", "k"])

    def test_gather_uses_original_embeddings_and_keeps_all_text(self):
        import torch
        from joint_pruning.prellm import gather_original_inputs
        original = self.inputs.clone()
        compressed, kept = gather_original_inputs(self.inputs, self.visual, [0, 3])
        self.assertEqual(kept, [0, 1, 2, 5, 8, 9])
        torch.testing.assert_close(compressed, original[:, kept], atol=0, rtol=0)
        torch.testing.assert_close(self.inputs, original, atol=0, rtol=0)
        for selected in ([3, 0], [0, 0], [6]):
            with self.assertRaises(ValueError):
                gather_original_inputs(self.inputs, self.visual, selected)

    def test_same_selection_matches_native_logits_ids_and_starts_with_empty_cache(self):
        import torch
        from transformers.generation.utils import GenerationMixin
        from joint_pruning.prellm import auxiliary_question_relevance, gather_original_inputs
        auxiliary_question_relevance(self.decoder, self.inputs, self.visual, self.question, 2)
        compressed, _ = gather_original_inputs(self.inputs, self.visual, [0, 3])
        captured = []
        handle = self.model.register_forward_hook(lambda model, args, output: captured.append(output.logits.detach().clone()))
        try:
            actual = self.runtime._generate_main(compressed, 4)
            actual_logits = list(captured)
            captured.clear()
            with torch.inference_mode():
                reference = GenerationMixin.generate(
                    self.model, inputs_embeds=compressed,
                    attention_mask=torch.ones(compressed.shape[:2], dtype=torch.long),
                    do_sample=False, num_beams=1, max_new_tokens=4, use_cache=True,
                    eos_token_id=None, pad_token_id=0, return_dict_in_generate=True, output_scores=True)
        finally:
            handle.remove()
        self.assertEqual(actual["generated_token_ids"], reference.sequences[0, -len(reference.scores):].tolist())
        self.assertEqual(len(actual_logits), len(captured))
        for left, right in zip(actual_logits, captured):
            torch.testing.assert_close(left, right, atol=0, rtol=0)
        audit = actual["main_input_audit"]
        self.assertTrue(audit["initial_past_is_none"])
        self.assertEqual(audit["compact_position_ids"], list(range(6)))
        self.assertEqual(audit["prefill_cache_lengths"], [6] * 4)
        self.assertEqual(audit["final_cache_lengths"], [9] * 4)
        self.assertEqual(audit["forward_input_lengths"], [6, 1, 1, 1])

    def test_eos_is_counted_and_native_hooks_are_removed(self):
        import torch
        with torch.inference_mode():
            first = int(self.model(inputs_embeds=self.inputs).logits[:, -1].argmax(-1).item())
        self.runtime.tokenizer.eos_token_id = first
        before = (len(self.model._forward_hooks), len(self.model._forward_pre_hooks))
        result = self.runtime._generate_main(self.inputs, 5)
        self.assertEqual(result["generated_token_ids"], [first])
        self.assertEqual(result["main_input_audit"]["prefill_cache_lengths"], [10] * 4)
        self.assertEqual(result["main_input_audit"]["final_cache_lengths"], [10] * 4)
        self.assertEqual(before, (len(self.model._forward_hooks), len(self.model._forward_pre_hooks)))

    def test_native_generation_bypasses_image_wrapper_and_cleans_hooks_on_failure(self):
        def forbidden_wrapper(*args, **kwargs):
            raise AssertionError("The LLaVA image/generate wrapper must not run")
        self.model.generate = forbidden_wrapper
        result = self.runtime._generate_main(self.inputs, 2)
        self.assertEqual(len(result["generated_token_ids"]), 2)

        def fail_forward(model, args, output):
            raise RuntimeError("synthetic forward failure")
        failure_handle = self.model.register_forward_hook(fail_forward)
        before = (len(self.model._forward_hooks), len(self.model._forward_pre_hooks))
        try:
            with self.assertRaisesRegex(RuntimeError, "synthetic forward failure"):
                self.runtime._generate_main(self.inputs, 2)
            self.assertEqual(before, (len(self.model._forward_hooks), len(self.model._forward_pre_hooks)))
        finally:
            failure_handle.remove()


if __name__ == "__main__":
    unittest.main()
