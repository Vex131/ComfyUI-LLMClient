import unittest

from providers import extract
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
        self.assertTrue(all(isinstance(value, ExecutionBlocker) for value in outputs[4:]))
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
            (JSON.replace('"steps":20', '"steps":9007199254740992'), "INT"),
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
        for patterns in ["", "x : INT = x\ny : INT = y\nz : INT = z\nw : INT = w",
                         PATTERNS.replace("STRING", "UNKNOWN")]:
            with self.subTest(patterns=patterns), self.assertRaises(extract.ExtractError):
                extract.parse_typed_patterns(patterns)

    def test_duplicate_names_and_slot_overflow_rejected(self):
        for patterns in [PATTERNS.replace("steps : INT", "name : INT"),
                          PATTERNS + "\na : STRING = a\nb : STRING = b\nc : STRING = c"]:
            with self.subTest(patterns=patterns), self.assertRaises(extract.ExtractError):
                extract.parse_typed_patterns(patterns)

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
        for token in ("30.1", '"30"', "true", "null", "1e999", "9007199254740992.0",
                      "9007199254740990.999999999999999999"):
            with self.subTest(token=token), self.assertRaises(extract.ExtractError):
                self.extract('{"a":' + token + '}', "a : INT = a")

    def test_whole_document_strictness_including_unselected_nested_values(self):
        for extra in ('1e999', 'NaN', 'Infinity', '{"a":1,"a":2}', '"\\ud800"',
                      '[' * 21 + '0' + ']' * 21):
            for location in ('{"a":%s}', '{"a":1,"unused":%s}', '{"a":1,"unused":{"nested":%s}}'):
                with self.subTest(extra=extra, location=location), self.assertRaises(extract.ExtractError):
                    self.extract(location % extra, "a : INT = a")


if __name__ == "__main__":
    unittest.main()
