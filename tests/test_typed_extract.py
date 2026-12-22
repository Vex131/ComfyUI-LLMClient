import unittest
from types import SimpleNamespace
from unittest.mock import patch

from services import extract
from tests.test_extract_node import load_node_module, ExecutionBlocker


PATTERNS = """\
name : STRING = items[0].name
steps : INT = generation.steps
cfg : FLOAT = generation.cfg
enabled : BOOLEAN = enabled"""
JSON = '{"items":[{"name":"cat"}],"generation":{"steps":20,"cfg":7.5},"enabled":false}'


class TypedExtractTests(unittest.TestCase):
    def extract(self, text=JSON, patterns=PATTERNS, mode="json"):
        return extract.extract_typed(text, mode, extract.parse_typed_patterns(patterns))

    def test_fixed_order_real_types_and_nested_array(self):
        values = self.extract()
        self.assertEqual(values[:4], ["cat", 20, 7.5, False])
        self.assertEqual([type(value) for value in values[:4]], [str, int, float, bool])
        self.assertTrue(all(value is extract.TYPED_UNUSED for value in values[4:]))
        node = load_node_module().LLMTypedPatternExtract
        outputs = node.execute("ignored", "json", PATTERNS, text_input=JSON)
        self.assertEqual(outputs[:4], tuple(values[:4]))
        self.assertTrue(all(isinstance(value, ExecutionBlocker) for value in outputs[4:-1]))
        self.assertIsInstance(outputs[-1], extract.ExtractedFields)
        with self.assertRaisesRegex(ValueError, "valid complete JSON"):
            node.execute(JSON, "json", PATTERNS, text_input="")

    def test_missing_null_and_wrong_type_never_default(self):
        for text, message in [
            (JSON.replace('"steps":20', '"other":20'), "Missing"),
            (JSON.replace('"steps":20', '"steps":null'), "Null"),
            (JSON.replace('"steps":20', '"steps":true'), "INT"),
            (JSON.replace('"steps":20', '"steps":"20"'), "INT"),
            (JSON.replace('"cfg":7.5', '"cfg":true'), "FLOAT"),
            (JSON.replace('"enabled":false', '"enabled":0'), "BOOLEAN"),
            (JSON.replace('"name":"cat"', '"name":12'), "STRING"),
            (JSON.replace('"cfg":7.5', '"cfg":1e999'), "magnitude"),
            (JSON.replace('"cfg":7.5', '"cfg":9007199254740992'), "FLOAT"),
        ]:
            with self.subTest(text=text), self.assertRaisesRegex(extract.ExtractError, message):
                self.extract(text)

    def test_empty_string_and_zero_are_valid(self):
        self.assertEqual(self.extract('{"items":[{"name":""}],"generation":{"steps":0,"cfg":0},"enabled":false}')[:4],
                         ["", 0, 0.0, False])

    def test_paths_and_declarations_are_bounded(self):
        for path in ["items[-1]", "items[1000001]", "items[0].", ".items", "a" * 513,
                     ".".join(["a"] * 33), "items..name", "items[0]name"]:
            with self.subTest(path=path), self.assertRaises(extract.ExtractError):
                self.extract(patterns=PATTERNS.replace("items[0].name", path))
        for patterns in ["",
                         PATTERNS.replace("STRING", "UNKNOWN")]:
            with self.subTest(patterns=patterns), self.assertRaises(extract.ExtractError):
                extract.parse_typed_patterns(patterns)

    def test_duplicate_names_rejected(self):
        with self.assertRaisesRegex(extract.ExtractError, "Duplicate"):
            extract.parse_typed_patterns(PATTERNS.replace("steps : INT", "name : INT"))

    def test_eighty_outputs_of_each_type_have_no_count_cap(self):
        import json
        for kind, value in [("STRING", "cat"), ("INT", 18446744073709551615),
                            ("FLOAT", 7.5), ("BOOLEAN", False)]:
            data = {"v{}".format(i): value for i in range(80)}
            patterns = "\n".join("{} : {} =".format(key, kind) for key in data)
            with self.subTest(kind=kind):
                values = self.extract(json.dumps(data), patterns)
                self.assertEqual(len(values), 320)
                node = load_node_module().LLMTypedPatternExtract
                routed = load_node_module().LLMExtractOutput
                bundle = node.execute(json.dumps(data), "json", patterns)[-1]
                for i in (0, 4, 12, 32, 79):
                    index = i * 4 + extract.TYPED_TYPES.index(kind)
                    self.assertEqual(values[index], value)
                    self.assertIs(type(values[index]), type(value))
                    self.assertEqual(routed.execute(bundle, index)[index % 4], value)

    def test_input_and_patterns_have_utf8_byte_limits(self):
        for patterns in [PATTERNS + "\n#" + "x" * 8192, PATTERNS + "\n#" + "é" * 4096]:
            with self.subTest(patterns=patterns[-8:]), self.assertRaisesRegex(extract.ExtractError, "8192"):
                extract.parse_typed_patterns(patterns)
        for text in ['{"padding":"' + "x" * 1048576 + '"}',
                     '{"padding":"' + "é" * 524288 + '"}', "\ud800"]:
            with self.subTest(length=len(text)), self.assertRaises(extract.ExtractError):
                self.extract(text)
        with self.assertRaisesRegex(extract.ExtractError, "valid UTF-8"):
            extract.parse_typed_patterns(PATTERNS + "\n#\ud800")

    def test_only_complete_strict_json_and_no_regex(self):
        for text in ["prefix " + JSON, "```json\n" + JSON + "\n```",
                     JSON + " suffix", JSON.replace("7.5", "NaN"),
                     '{"nest":' + "[" * 2000 + "0" + "]" * 2000 + "}"]:
            with self.subTest(text=text[:30]), self.assertRaises(extract.ExtractError):
                self.extract(text)
        with self.assertRaisesRegex(extract.ExtractError, "JSON only"):
            self.extract("a" * 100000, PATTERNS.replace("items[0].name", "(a+)+$"), "regex")

    def test_duplicate_keys_and_unpaired_surrogates_rejected_anywhere(self):
        cases = [
            (JSON.replace('"steps":20', '"steps":20,"steps":21'), "Duplicate"),
            (JSON.replace('"enabled":false', '"enabled":false,"enabled":true'), "Duplicate"),
            (JSON.replace('"name":"cat"', '"name":"\\ud800"'), "Unicode"),
            (JSON.replace('"name":"cat"', '"name":"cat","\\udfff":1'), "Unicode"),
            (JSON.replace('"enabled":false', '"enabled":false,"unused":["\\ud800"]'), "Unicode"),
        ]
        node = load_node_module().LLMTypedPatternExtract
        for text, message in cases:
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, message):
                node.execute(text, "json", PATTERNS)
        self.assertEqual(self.extract(JSON.replace("cat", "\\ud83d\\ude00"))[0], "\U0001f600")

    def test_optional_repeated_slots_and_integral_decimal_policy(self):
        values = self.extract('{"a":30.0,"b":-2e1,"c":9007199254740991.0}',
                              "first : INT = a\nsecond : INT = b\nthird : INT = c")
        self.assertEqual([values[i] for i in (1, 5, 9)], [30, -20, 9007199254740991])
        self.assertTrue(all(value is extract.TYPED_UNUSED for i, value in enumerate(values)
                            if i not in (1, 5, 9)))
        for token in ("30.1", '"30"', "true", "null", "1e999",
                      "9007199254740990.999999999999999999"):
            with self.subTest(token=token), self.assertRaises(extract.ExtractError):
                self.extract('{"a":' + token + '}', "a : INT = a")

    def test_large_integers_are_exact_including_full_unsigned_seed(self):
        for token, expected in [
            ("9007199254740992", 9007199254740992),
            ("18446744073709551615", (1 << 64) - 1),
            ("18446744073709551615.0", (1 << 64) - 1),
            ("-18446744073709551615", -((1 << 64) - 1)),
            ("123456789012345678901234567890", 123456789012345678901234567890),
        ]:
            with self.subTest(token=token):
                value = self.extract('{"seed":' + token + '}', "seed : INT =")[1]
                self.assertIs(type(value), int)
                self.assertEqual(value, expected)

    def test_sampler_defaults_and_appended_slots_preserve_existing_indices(self):
        node = load_node_module().LLMTypedPatternExtract
        io = node.define_schema.__globals__["io"]
        def field(name, **kwargs):
            return SimpleNamespace(name=name, **kwargs)
        kind = SimpleNamespace(Input=field, Output=field)
        with patch.dict(io.__dict__, Schema=lambda **kwargs: SimpleNamespace(**kwargs),
                        String=kind, Int=kind, Float=kind, Boolean=kind, Combo=kind):
            schema = node.define_schema()
            # Both classes from this loaded module share the same mocked IO.
            normal_schema = node.define_schema.__globals__["LLMPatternExtract"].define_schema()
        patterns = next(item.default for item in schema.inputs if item.name == "patterns")
        self.assertEqual(patterns, "positive : STRING =\nnegative : STRING =\nseed : INT =\n"
                         "steps : INT =\nwidth : INT =\nheight : INT =\ncfg : FLOAT =\n"
                         "sampler : STRING =\nscheduler : STRING =\ndenoise : FLOAT =")
        self.assertEqual([output.name for output in schema.outputs],
                         ["string", "int", "float", "boolean",
                          "string_2", "int_2", "float_2", "boolean_2",
                          "string_3", "int_3", "float_3", "boolean_3",
                          "string_4", "int_4", "float_4", "boolean_4", "fields"])
        missing = next(item for item in schema.inputs if item.name == "on_missing")
        self.assertEqual(missing.default, "block")
        self.assertEqual(missing.options, ["block", "continue"])
        self.assertIn("seed : INT =", schema.description)
        self.assertIn("stages[1].steps", schema.description)
        self.assertIn("positive =", normal_schema.description)
        self.assertTrue(all(getattr(item, "tooltip", "") for item in schema.inputs))
        self.assertTrue(all(getattr(item, "tooltip", "") for item in normal_schema.inputs))
        values = node.execute(
            '{"positive":"cat","negative":"","seed":18446744073709551615,"steps":20,'
            '"width":1024,"height":768,"cfg":7.5,"sampler":"euler",'
            '"scheduler":"normal","denoise":1.0}', "json", patterns)
        expected = {0: "cat", 4: "", 1: (1 << 64) - 1, 5: 20, 9: 1024, 13: 768,
                    2: 7.5, 8: "euler", 12: "normal", 6: 1.0}
        self.assertEqual(len(values), 17)
        for index, value in enumerate(values[:-1]):
            if index in expected:
                self.assertEqual(value, expected[index])
                self.assertIs(type(value), type(expected[index]))
            else:
                self.assertIsInstance(value, ExecutionBlocker)

    def test_typed_missing_policy_never_fabricates_settings(self):
        module = load_node_module()
        node, router = module.LLMTypedPatternExtract, module.LLMExtractOutput
        patterns = "\n".join("v{} : INT =".format(i) for i in range(6))
        text = '{"v0":42,"v2":20,"v3":1024,"v4":768}'
        for policy in ("continue", "block"):
            with self.subTest(policy=policy):
                result = node.execute(text, "json", patterns, on_missing=policy)
                if policy == "continue":
                    self.assertEqual(result[1], 42)
                    self.assertIsInstance(result[5], ExecutionBlocker)
                    self.assertEqual(router.execute(result[-1], 17)[1], 768)
                    self.assertIsInstance(router.execute(result[-1], 21)[1], ExecutionBlocker)
                else:
                    self.assertTrue(all(isinstance(value, ExecutionBlocker) for value in result[:-1]))
                    self.assertTrue(all(isinstance(value, ExecutionBlocker)
                                        for value in router.execute(result[-1], 17)))
        for bad in ('{"v0":null}', '{"v0":"42"}', '{"v0":true}', "invalid"):
            for policy in ("continue", "block"):
                with self.subTest(bad=bad, policy=policy), self.assertRaises(ValueError):
                    node.execute(bad, "json", patterns, on_missing=policy)

    def test_internal_router_rejects_invalid_inputs_and_blocks_unused_types(self):
        router = load_node_module().LLMExtractOutput
        with self.assertRaises(ValueError):
            router.execute("not a bundle", 0)
        for index in (-1, True, 1.0):
            with self.subTest(index=index), self.assertRaises(ValueError):
                router.execute(extract.ExtractedFields(("cat",)), index)
        result = router.execute(extract.ExtractedFields(("cat",)), 0)
        self.assertEqual(result[0], "cat")
        self.assertTrue(all(isinstance(value, ExecutionBlocker) for value in result[1:]))

    def test_missing_policy_does_not_suppress_invalid_intermediate_path_values(self):
        node = load_node_module().LLMTypedPatternExtract
        for text, path in [
            ('{"a":null}', "a.b"), ('{"a":12}', "a.b"), ('{"a":true}', "a.b"),
            ('{"a":[]}', "a.b"), ('{"a":{}}', "a[0]"), ('{"a":"text"}', "a[0]"),
            ('{"a":[null]}', "a[0].b"),
        ]:
            for policy in ("continue", "block"):
                with self.subTest(text=text, path=path, policy=policy), self.assertRaisesRegex(
                        ValueError, "Null|Incompatible"):
                    node.execute(text, "json", "v : INT = " + path, on_missing=policy)
        for text, path in [('{"a":{}}', "a.b"), ('{"a":[]}', "a[0]")]:
            result = node.execute(text, "json", "v : INT = " + path, on_missing="continue")
            self.assertTrue(all(isinstance(value, ExecutionBlocker) for value in result[:-1]))

    def test_whole_document_strictness_including_unselected_nested_values(self):
        for extra in ('1e999', 'NaN', 'Infinity', '{"a":1,"a":2}', '"\\ud800"',
                      '[' * 21 + '0' + ']' * 21):
            for location in ('{"a":%s}', '{"a":1,"unused":%s}', '{"a":1,"unused":{"nested":%s}}'):
                with self.subTest(extra=extra, location=location), self.assertRaises(extract.ExtractError):
                    self.extract(location % extra, "a : INT = a")


if __name__ == "__main__":
    unittest.main()
