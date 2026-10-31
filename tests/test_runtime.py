import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

from joint_pruning.runtime import (Runtime, question_token_span, validate_local_paths, validate_loading_info,
                                   checkpoint_fingerprint, validate_model_pair_config, preflight_runtime)


class InputContractTests(unittest.TestCase):
    def test_question_span_excludes_suffix_and_boundary_crossing_token(self):
        self.assertEqual(list(question_token_span([1, 2, 7, 8, 9, 10], [1, 2], [1, 2, 7, 8])), [2, 3])
        # Incomplete final token changes when the suffix is added: discard it.
        self.assertEqual(list(question_token_span([1, 2, 7, 89, 10], [1, 2], [1, 2, 7, 8])), [2])

    def test_prompt_queries_are_original_question_even_when_suffix_is_long(self):
        # Test the actual Runtime prompt/mapping path with deterministic token
        # boundaries; tokenizer numerical behavior is a separate runtime check.
        class Conversation:
            roles = ["USER", "ASSISTANT"]

            def copy(self):
                return Conversation()

            def append_message(self, role, value):
                if value is not None:
                    self.message = value

            def get_prompt(self):
                return "SYSTEM USER: " + self.message + " ASSISTANT:"

        def encode(text, tokenizer, image_index):
            pieces = text.split("<image>")
            tokens = []
            for i, piece in enumerate(pieces):
                if i:
                    tokens.append(image_index)
                tokens.extend(ord(char) for char in piece)
            return tokens

        fake = {"llava.constants": SimpleNamespace(DEFAULT_IMAGE_TOKEN="<image>",
                DEFAULT_IM_START_TOKEN="<im_start>", DEFAULT_IM_END_TOKEN="<im_end>", IMAGE_TOKEN_INDEX=-200),
                "llava.conversation": SimpleNamespace(conv_templates={"llava_v1": Conversation()}),
                "llava.mm_utils": SimpleNamespace(tokenizer_image_token=encode)}
        runtime = Runtime.__new__(Runtime)
        runtime.model = SimpleNamespace(config=SimpleNamespace(mm_use_im_start_end=False))
        runtime.tokenizer = object()
        with patch.dict(sys.modules, fake):
            prompt, ids, positions, slot = runtime._prompt("How many birds?", "Answer in a single word or phrase.")
        self.assertEqual("".join(chr(ids[i]) for i in positions), "How many birds?")
        self.assertIn("Answer in a single word or phrase.", prompt)
        self.assertNotIn(slot, positions)

    def test_preflight_reports_missing_dependencies_without_loading(self):
        with patch("joint_pruning.runtime.importlib.util.find_spec", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "Missing runtime dependencies:.*torch.*protobuf"):
                preflight_runtime()

    def test_loading_missing_weights_are_not_silently_random(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            validate_loading_info({"missing_keys": ["model.layers.0.self_attn.q_proj.weight"]}, "language")
        result = validate_loading_info({"unexpected_keys": ["text_model.embeddings.weight"]},
                                       "vision", ("text_model.",))
        self.assertEqual(result["allowed_unexpected_keys"], ["text_model.embeddings.weight"])

    def test_hub_identifiers_and_absent_local_weights_fail_before_loading(self):
        with self.assertRaises(ValueError):
            validate_local_paths("liuhaotian/llava-v1.5-7b", "openai/clip-vit-large-patch14-336")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "config.json").write_text('{}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "weight"):
                validate_local_paths(path, path)

    def test_weight_index_rejects_missing_shards_and_directory_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "config.json").write_text('{}', encoding="utf-8")
            index = path / "pytorch_model.bin.index.json"
            index.write_text(json.dumps({"weight_map": {"a": "absent.bin"}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "shard"):
                validate_local_paths(path, path)
            index.write_text(json.dumps({"weight_map": {"a": "../outside.bin"}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "outside"):
                validate_local_paths(path, path)

    def test_equal_size_weights_have_distinct_fingerprints(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "config.json").write_text('{}', encoding="utf-8")
            weights = path / "pytorch_model.bin"
            weights.write_bytes(b'first')
            a = checkpoint_fingerprint(path)
            weights.write_bytes(b'other')
            b = checkpoint_fingerprint(path)
            self.assertEqual(a["weight_files"][0]["bytes"], b["weight_files"][0]["bytes"])
            self.assertNotEqual(a["weight_files"][0]["sha256"], b["weight_files"][0]["sha256"])

    def test_fingerprint_matches_loader_safetensors_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "config.json").write_text('{}', encoding="utf-8")
            (path / "model.safetensors").write_bytes(b'actual-loaded-file')
            # Stale indexes must not override the single preferred weight file.
            index = json.dumps({"weight_map": {"a": "absent-shard"}})
            (path / "model.safetensors.index.json").write_text(index, encoding="utf-8")
            (path / "pytorch_model.bin.index.json").write_text(index, encoding="utf-8")
            record = checkpoint_fingerprint(path)
            self.assertEqual([item["name"] for item in record["weight_files"]], ["model.safetensors"])

    def test_structural_clip_pair_mismatch_is_rejected(self):
        config = SimpleNamespace(mm_hidden_size=1024)
        validate_model_pair_config(config, {"hidden_size": 1024, "image_size": 336, "patch_size": 14})
        with self.assertRaisesRegex(ValueError, "hidden_size"):
            validate_model_pair_config(config, {"hidden_size": 768, "image_size": 336, "patch_size": 14})
        with self.assertRaisesRegex(ValueError, "image_size"):
            validate_model_pair_config(config, {"hidden_size": 1024, "image_size": 224, "patch_size": 14})


if __name__ == "__main__":
    unittest.main()
