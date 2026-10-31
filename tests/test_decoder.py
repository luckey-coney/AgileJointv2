"""Numerical contract tests; require the pinned runtime, never download weights."""
import importlib.util
import unittest

HAS_RUNTIME = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None
if HAS_RUNTIME:
    import transformers
    HAS_RUNTIME = transformers.__version__ == "4.37.2"


@unittest.skipUnless(HAS_RUNTIME, "requires installed torch and transformers==4.37.2")
class DecoderTests(unittest.TestCase):
    def setUp(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        from joint_pruning.decoder import LayerwiseDecoder
        torch.manual_seed(17)
        torch.set_num_threads(1)
        config = LlamaConfig(vocab_size=43, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=4, num_attention_heads=4,
                             num_key_value_heads=2, max_position_embeddings=128,
                             attention_dropout=0.0)
        config._attn_implementation = "eager"
        self.model = LlamaForCausalLM(config).eval()
        self.runner = LayerwiseDecoder(self.model)
        self.ids = torch.tensor([[1, 5, 8, 4, 7, 9, 11, 12, 3, 6]])
        self.embeds = self.model.model.embed_tokens(self.ids)
        self.visual = [2, 3, 4, 5, 6, 7]
        self.question = [8]

    def test_keep_all_matches_native_prefill_attention_and_multistep_decode(self):
        import torch
        with torch.inference_mode():
            native = self.model(input_ids=self.ids, use_cache=True, output_attentions=True,
                                output_hidden_states=True, return_dict=True)
            result = self.runner.prefill(self.embeds, self.visual, self.question, 2,
                                         lambda relevance: list(range(6)))
            torch.testing.assert_close(result.logits, native.logits[:, -1:], atol=2e-6, rtol=2e-5)
            torch.testing.assert_close(result.hidden_states, native.hidden_states[-1], atol=2e-6, rtol=2e-5)
            expected = native.attentions[1][0, :, self.question, :][:, :, self.visual].mean((0, 1))
            torch.testing.assert_close(result.raw_relevance, expected, atol=2e-7, rtol=2e-5)
            past = native.past_key_values
            for step in range(5):
                token = native.logits[:, -1].argmax(-1, keepdim=True)
                native = self.model(input_ids=token, past_key_values=past, use_cache=True,
                                    position_ids=torch.tensor([[10 + step]]), return_dict=True)
                past = native.past_key_values
                actual = self.runner.decode(token, result.state)
                torch.testing.assert_close(actual, native.logits, atol=3e-6, rtol=3e-5)

    def _explicit_reference(self, ids, selected, prune_layer):
        """Full recomputation reference using native eager layers and sparse IDs.

        The old native RoPE sizes by sequence length. These tiny tests pre-size
        its table and intercept only the requested size, retaining the exact
        native attention/MLP forward as the independent reference.
        """
        import torch
        keep_visual = {self.visual[i] for i in selected}
        keep = [i for i in range(ids.shape[1]) if i not in self.visual or i in keep_visual]
        h = self.model.model.embed_tokens(ids)
        positions = torch.arange(ids.shape[1]).unsqueeze(0)
        if prune_layer == 0:
            h, positions = h[:, keep], positions[:, keep]
        with torch.inference_mode():
            for layer_index, layer in enumerate(self.model.model.layers):
                length = h.shape[1]
                mask = torch.zeros((1, 1, length, length), dtype=h.dtype)
                mask.masked_fill_(torch.triu(torch.ones(length, length, dtype=torch.bool), 1),
                                  torch.finfo(h.dtype).min)
                rotary = layer.self_attn.rotary_emb
                original = rotary.forward
                full_length = ids.shape[1]
                rotary.forward = lambda x, seq_len=None: original(x, seq_len=full_length)
                try:
                    h = layer(h, attention_mask=mask, position_ids=positions, use_cache=False)[0]
                finally:
                    rotary.forward = original
                if layer_index + 1 == prune_layer:
                    h, positions = h[:, keep], positions[:, keep]
            return self.model.lm_head(self.model.model.norm(h[:, -1:])).float()

    def test_sparse_cache_matches_native_recomputation_and_really_shrinks(self):
        import torch
        selected = [0, 4]
        result = self.runner.prefill(self.embeds, self.visual, self.question, 2,
                                     lambda relevance: selected)
        self.assertEqual([c.key.shape[-2] for c in result.state.layers], [10, 10, 6, 6])
        self.assertEqual(result.state.kept_positions, [0, 1, 2, 6, 8, 9])
        ids = self.ids
        expected = self._explicit_reference(ids, selected, 2)
        torch.testing.assert_close(result.logits, expected, atol=3e-6, rtol=3e-5)
        for step in range(4):
            token = expected[:, -1].argmax(-1, keepdim=True)
            ids = torch.cat((ids, token), 1)
            expected = self._explicit_reference(ids, selected, 2)
            actual = self.runner.decode(token, result.state)
            torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-5)
            self.assertEqual([c.key.shape[-2] for c in result.state.layers],
                             [11 + step, 11 + step, 7 + step, 7 + step])
            self.assertEqual(result.state.next_position, 11 + step)

    def test_zero_layer_baseline_uses_sparse_positions_and_no_probe(self):
        import torch
        seen = []
        result = self.runner.prefill(self.embeds, self.visual, self.question, 0,
                                     lambda relevance: seen.append(relevance) or [1, 5])
        self.assertEqual(seen, [None])
        self.assertEqual([c.key.shape[-2] for c in result.state.layers], [6] * 4)
        torch.testing.assert_close(result.logits, self._explicit_reference(self.ids, [1, 5], 0),
                                   atol=3e-6, rtol=3e-5)

    def test_zero_visual_budget_keeps_all_text_and_real_sparse_cache(self):
        import torch
        result = self.runner.prefill(self.embeds, self.visual, self.question, 2, lambda relevance: [])
        self.assertEqual(result.state.selected_indices, [])
        self.assertEqual(result.state.kept_positions, [0, 1, 8, 9])
        self.assertEqual([c.key.shape[-2] for c in result.state.layers], [10, 10, 4, 4])
        torch.testing.assert_close(result.logits, self._explicit_reference(self.ids, [], 2),
                                   atol=3e-6, rtol=3e-5)
        token = result.logits[:, -1].argmax(-1, keepdim=True)
        expected = self._explicit_reference(torch.cat((self.ids, token), 1), [], 2)
        torch.testing.assert_close(self.runner.decode(token, result.state), expected, atol=3e-6, rtol=3e-5)

    def test_rejects_unsorted_selection_and_overlapping_question(self):
        with self.assertRaisesRegex(ValueError, "sorted"):
            self.runner.prefill(self.embeds, self.visual, self.question, 2, lambda q: [3, 1])
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.runner.prefill(self.embeds, self.visual, [2], 2, lambda q: [1, 3])


if __name__ == "__main__":
    unittest.main()
