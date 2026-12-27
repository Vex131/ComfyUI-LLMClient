"""Verifier-only changes must not invalidate document representation identities."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from services.retrieval import native, settings, verification
from services.retrieval.cache import LRUCache
from services.retrieval.embeddings import EmbeddingEngine
from services.retrieval.models import ModelProfile, ModelRegistry
from services.retrieval.runtime import ModelRuntime


class VerifierIndexIdentityTests(unittest.TestCase):
    def test_verifier_config_and_prompt_identity_do_not_change_index_or_vectors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, content in (("config.json", "{}"), ("tokenizer.json", "{}"),
                                  ("model.safetensors", "fixture")):
                (root / name).write_text(content, encoding="utf-8")
            registry = ModelRegistry({})
            registry.register("embed", root, profile=ModelProfile(
                "embed", "embedding", "sentence-transformers", 2, 10))
            engine = EmbeddingEngine(registry, ModelRuntime(max_bytes=10000),
                                     lambda *_: self.fail("model loaded"), LRUCache())
            trusted = settings.validate_settings_document({})
            model = {"base_url": "http://127.0.0.1:9/v1", "model": "fixture"}
            sampling = {"max_output_tokens": 512}
            trusted["verification"]["profiles"] = {"check": {
                "resource_policy": "operator_isolated", "max_context": 8192,
                "model": model, "model_config": sampling}}
            base = {"retrieval": {"retrieval": "semantic"}, "embedding_model_path": str(root),
                    "device": "CPU", "verification": {"profile": "check", "instruction": "first"}}
            changed = {**base, "verification": {"profile": "check", "instruction": "second",
                                               "evidence_policy": "strict", "max_candidates": 16}}
            with patch.object(settings, "load_settings", return_value=trusted), \
                    patch.object(native, "embedding_engine", return_value=engine), \
                    patch.object(engine, "register_local", return_value="embed"):
                before_index = native.index_config_identity(base)
                before_vector = native.document_embedding_identity(native.normalize_config(base))
                before_verifier = verification._identity(model, sampling, "first", {}, 8192)
                with patch.object(verification, "PROMPT_VERSION", "fixture-other-prompt"):
                    self.assertNotEqual(before_verifier,
                                        verification._identity(model, sampling, "first", {}, 8192))
                    self.assertEqual(before_index, native.index_config_identity(base))
                    self.assertEqual(before_vector, native.document_embedding_identity(native.normalize_config(base)))
                    after_index = native.index_config_identity(changed)
                    after_vector = native.document_embedding_identity(native.normalize_config(changed))
                    after_verifier = verification._identity(model, sampling, "second", {}, 8192)
                self.assertNotEqual(before_verifier, after_verifier)
                self.assertEqual(before_index, after_index)
                self.assertEqual(before_vector, after_vector)
                self.assertNotEqual(before_index, native.index_config_identity({**base, "chunk_size": 1000}))


if __name__ == "__main__":
    unittest.main()
