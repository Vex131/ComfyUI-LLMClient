"""Every public node field must carry a useful hover explanation."""
import ast
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class NodeTooltipTests(unittest.TestCase):
    def test_pattern_output_describes_configured_order_not_physical_lines(self):
        from services.extract import parse_patterns
        self.assertEqual(parse_patterns("# Comment\n\nfirst = result.first\nsecond = result.second"),
                         [("first", "result.first"), ("second", "result.second")])
        tree = ast.parse((ROOT / "nodes" / "extract.py").read_text(encoding="utf-8"))
        node = next(item for item in tree.body if isinstance(item, ast.ClassDef)
                    and item.name == "LLMPatternExtract")
        call = next(item for item in ast.walk(node) if isinstance(item, ast.Call)
                    and isinstance(item.func, ast.Attribute) and item.func.attr == "Output")
        tooltip = next(item.value for item in call.keywords if item.arg == "tooltip")
        text = tooltip.func.value.value.format(1)
        self.assertIn("configured pattern 1", text)
        self.assertIn("Blank lines and comments do not count", text)
        self.assertNotIn("pattern line 1", text)

    def test_all_public_inputs_and_outputs_have_tooltips(self):
        registry = ast.parse((ROOT / "nodes" / "registry.py").read_text(encoding="utf-8"))
        catalog = next(node.value for node in registry.body
                       if isinstance(node, ast.Assign)
                       and any(isinstance(target, ast.Name) and target.id == "NODE_CLASSES"
                               for target in node.targets))
        public = {item.id for item in catalog.elts}
        checked = set()
        fields = 0
        for path in sorted((ROOT / "nodes").glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in tree.body:
                if not isinstance(node, ast.ClassDef) or node.name not in public:
                    continue
                checked.add(node.name)
                schema = next(item for item in node.body
                              if isinstance(item, ast.FunctionDef) and item.name == "define_schema")
                for call in ast.walk(schema):
                    if not isinstance(call, ast.Call):
                        continue
                    constructor = call.func
                    field = (isinstance(constructor, ast.Attribute) and constructor.attr in ("Input", "Output")
                             or isinstance(constructor, ast.Name) and constructor.id == "output")
                    if not field:
                        continue
                    fields += 1
                    with self.subTest(node=node.name, path=path.name, line=call.lineno):
                        tooltip = next((item.value for item in call.keywords if item.arg == "tooltip"), None)
                        self.assertIsNotNone(tooltip, "Public input/output is missing its tooltip")
                        # Generated output labels use a constant string with .format().
                        text = tooltip
                        if isinstance(text, ast.Call) and isinstance(text.func, ast.Attribute) and text.func.attr == "format":
                            text = text.func.value
                        self.assertIsInstance(text, ast.Constant, "Keep tooltip text directly readable in the schema")
                        self.assertIsInstance(text.value, str)
                        self.assertGreater(len(text.value.strip()), 20, "Explain the field, not just its name")
        self.assertEqual(checked, public, "Coverage must include every registered node")
        self.assertGreater(fields, 100, "Coverage must include sockets and nested dynamic fields")
