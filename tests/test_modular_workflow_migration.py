"""Explicit conversion preserves input bytes and existing graph contracts."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from tools.migrate_workflow import convert_modular_rag, main


class ModularMigrationTests(unittest.TestCase):
    def fixture(self):
        return {"prompt": {
            "2": {"class_type": "LLMRagConfig", "inputs": {
                "embedding_model": {"embedding_model": "Local path / local model",
                                    "embedding_model_path": "/installed/custom"},
                "device": "CPU", "chunk_size": 800, "chunk_overlap": 150,
                "retrieval": {"retrieval": "hybrid_rerank", "reranking_model": "qwen"},
                "persistence": {"persistence": "automatic"},
                "verification": {"verification": "disabled"}, "top_k": 5}},
            "5": {"class_type": "LLMAgentConfig", "inputs": {"rag_config": ["2", 0]}}
        }}

    def test_conversion_reload_and_idempotence_preserve_every_effective_setting(self):
        original = self.fixture()
        before = copy.deepcopy(original)
        converted, report, changed = convert_modular_rag(original)
        self.assertEqual(original, before)
        self.assertTrue(changed)
        self.assertTrue(report)
        prompt = converted["prompt"]
        self.assertEqual(prompt["5"], before["prompt"]["5"])
        shared = prompt["2"]["inputs"]
        document = prompt[shared["document_rag"][0]]["inputs"]
        for key, value in before["prompt"]["2"]["inputs"].items():
            self.assertEqual(shared[key], value)
        for key in ("embedding_model", "device", "chunk_size", "chunk_overlap"):
            self.assertEqual(document[key], shared[key])
        reloaded = json.loads(json.dumps(converted))
        again, _, changed = convert_modular_rag(reloaded)
        self.assertFalse(changed)
        self.assertEqual(again, converted)

    def test_legacy_media_and_editor_graph_are_explicitly_retained(self):
        source = self.fixture()
        source["prompt"]["2"]["inputs"]["media_sources"] = ["8", 0]
        self.assertFalse(convert_modular_rag(source)[2])
        editor = {"nodes": [{"id": 1, "type": "LLMRagConfig",
                             "widgets_values": ["preset", 5, "CPU", "Download selected embedding model"]}]}
        converted, report, changed = convert_modular_rag(editor)
        self.assertFalse(changed)
        self.assertEqual(converted, editor)
        self.assertIn("unchanged", report[0])

    def test_cli_preserves_original_file_byte_for_byte(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "owner.json"
            original = json.dumps(self.fixture(), ensure_ascii=True).encode("utf-8")
            path.write_bytes(original)
            self.assertEqual(main([str(path), "--modular-rag"]), 0)
            self.assertEqual(path.read_bytes(), original)
            self.assertTrue(path.with_name("owner.migrated.json").is_file())


if __name__ == "__main__":
    unittest.main()
