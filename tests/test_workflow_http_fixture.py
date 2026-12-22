import unittest
from types import SimpleNamespace

from tests.run_workflow_http import EXPECTED_NODES, acceptance_node_mappings


def fake_node(name, node_id):
    return type(name, (), {"define_schema": staticmethod(
        lambda: SimpleNamespace(node_id=node_id))})


class WorkflowHttpFixtureTests(unittest.TestCase):
    def test_public_schema_ids_are_mapped_to_classes(self):
        classes = [fake_node(name, node_id) for node_id, name in EXPECTED_NODES.items()]
        mappings = acceptance_node_mappings(classes)
        self.assertEqual(len(mappings), 16)
        self.assertEqual(mappings["LLMExtractOutput"].__name__, "LLMExtractOutput")
        self.assertEqual(mappings["LLMImageConfig"].__name__, "LLMImageConfig")
        self.assertEqual(mappings["LLMTypedPatternExtract"].__name__, "LLMTypedPatternExtract")
        self.assertEqual(mappings["LLMLoadDocuments"].__name__, "LoadDocuments")
        self.assertEqual(mappings["LLMFreeComfyModels"].__name__, "ComfyFreeModels")
        self.assertNotIn("LoadDocuments", mappings)
        self.assertNotIn("ComfyFreeModels", mappings)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            acceptance_node_mappings(classes + [classes[0]])
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            acceptance_node_mappings(classes[:-1])


if __name__ == "__main__":
    unittest.main()
