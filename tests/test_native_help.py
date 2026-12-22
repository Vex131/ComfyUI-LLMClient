"""Native help coverage follows the actual registered IDs and shipping files."""
import ast
import io
from pathlib import Path
import re
import subprocess
import unittest
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def public_schemas():
    registry = ast.parse((ROOT / "nodes/registry.py").read_text(encoding="utf-8"))
    catalog = next(item.value for item in registry.body if isinstance(item, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "NODE_CLASSES"
                           for target in item.targets))
    registered = {item.id for item in catalog.elts}
    schemas = {}
    for path in (ROOT / "nodes").glob("*.py"):
        for cls in ast.parse(path.read_text(encoding="utf-8")).body:
            if not isinstance(cls, ast.ClassDef) or cls.name not in registered:
                continue
            method = next(item for item in cls.body if isinstance(item, ast.FunctionDef)
                          and item.name == "define_schema")
            schema = next(call for call in ast.walk(method) if isinstance(call, ast.Call)
                          and isinstance(call.func, ast.Attribute) and call.func.attr == "Schema")
            keywords = {keyword.arg: keyword.value for keyword in schema.keywords}
            if isinstance(keywords.get("is_dev_only"), ast.Constant) and keywords["is_dev_only"].value:
                continue
            identifier = ast.literal_eval(keywords["node_id"])
            fields = set()
            for call in ast.walk(method):
                if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
                    continue
                if call.func.attr not in ("Input", "Output"):
                    continue
                name = call.args[0] if call.args else next(
                    (item.value for item in call.keywords if item.arg == "display_name"), None)
                if isinstance(name, ast.Constant) and isinstance(name.value, str):
                    # fields is an execution-only bundle, not a user-facing socket.
                    if name.value != "fields":
                        fields.add(name.value)
            schemas[identifier] = fields
    return schemas


class NativeHelpTests(unittest.TestCase):
    def test_native_help_uses_web_directory_and_registered_ids(self):
        source = ast.parse((ROOT / "__init__.py").read_text(encoding="utf-8"))
        web_directory = next(ast.literal_eval(item.value) for item in source.body
                             if isinstance(item, ast.Assign)
                             and any(isinstance(target, ast.Name) and target.id == "WEB_DIRECTORY"
                                     for target in item.targets))
        self.assertEqual(web_directory, "web")
        schemas = public_schemas()
        self.assertEqual(len(schemas), 15)
        self.assertIn("LLMLoadDocuments", schemas)
        self.assertIn("LLMFreeComfyModels", schemas)
        self.assertNotIn("LLMExtractOutput", schemas)
        self.assertEqual({path.stem for path in (ROOT / web_directory / "docs").glob("*.md")},
                         set(schemas))

    def test_every_page_explains_parameters_outputs_examples_and_pitfalls(self):
        for identifier, fields in public_schemas().items():
            with self.subTest(node=identifier):
                text = (ROOT / "web/docs" / (identifier + ".md")).read_text(encoding="utf-8")
                self.assertRegex(text, r"(?m)^# [^\n]+")
                for section in ("Inputs", "Outputs", "Example", "Limitations", "Common mistakes"):
                    self.assertRegex(text.lower(), r"(?m)^## [^\n]*" + section.lower())
                self.assertRegex(text, r"(?m)^\|[^\n]+\|\n\|[ \-:|]+\|")
                self.assertGreaterEqual(text.count("```"), 2)
                self.assertEqual(text.count("```") % 2, 0, "Code fences must be paired")
                for field in fields:
                    self.assertIn("`" + field + "`", text, "Explain the actual schema field: " + field)
                self.assertNotIn("? Field syntax", text)
                self.assertNotRegex(text, r"<script\b|javascript:|window\.alert")
                self.assertGreater(len(text.split()), 100)

    def test_native_help_ships_with_repository_distribution(self):
        # Match the read-only tracked + nonignored-untracked selection used by
        # generate-repo-zip.bat without running its overwrite/ignore-file actions.
        result = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=ROOT, capture_output=True, check=True)
        shipping = set(result.stdout.decode("utf-8").split("\0"))
        expected = {"web/docs/" + identifier + ".md" for identifier in public_schemas()}
        self.assertTrue(expected.issubset(shipping), sorted(expected - shipping))
        # Focused in-memory distribution smoke: package and read back the actual
        # help pages and browser entry without making an export of private files.
        contents = io.BytesIO()
        with zipfile.ZipFile(contents, "w") as archive:
            for name in sorted(expected | {"__init__.py", "web/llmclient.js"}):
                archive.write(ROOT / name, name)
        with zipfile.ZipFile(contents) as archive:
            self.assertIsNone(archive.testzip())
            for name in expected:
                self.assertEqual(archive.read(name), (ROOT / name).read_bytes())

    def test_frontend_does_not_recreate_help_widgets_or_dialogs(self):
        for name in ("web/modules/misc.mjs", "web/llmclient.js"):
            with self.subTest(path=name):
                text = (ROOT / name).read_text(encoding="utf-8")
                self.assertNotIn("addPatternHelp", text)
                self.assertNotIn("pattern_help", text)
                self.assertNotIn("? Field syntax", text)
                self.assertNotIn("Could not load node help", text)


if __name__ == "__main__":
    unittest.main()
