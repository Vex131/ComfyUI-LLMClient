"""Bounded JSON Schema validation for model output.

The accepted dialect is a deliberately restricted Draft 2020-12 subset:
references, regular expressions and combinators are not accepted.
"""
import json
import math
from decimal import Decimal, InvalidOperation
from fractions import Fraction

from jsonschema import Draft202012Validator, validators
from jsonschema.exceptions import SchemaError, ValidationError

MAX_SCHEMA_BYTES = 32768
MAX_OUTPUT_BYTES = 1048576
MAX_DEPTH = 20
MAX_NODES = 2048
MAX_NUMBER_DIGITS = 1024
MAX_NUMBER_EXPONENT = 308
_KEYWORDS = {
    "type", "properties", "required", "additionalProperties", "items",
    "enum", "const", "description", "title", "minimum", "maximum",
    "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "minLength",
    "maxLength", "minItems", "maxItems", "minProperties", "maxProperties",
}


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _constant(value):
    raise ValueError("Non-finite JSON number")


def _number(text):
    try:
        value = Decimal(text)
    except InvalidOperation:
        raise ValueError("JSON number exceeds safe magnitude or precision limits") from None
    parts = value.as_tuple()
    if (len(parts.digits) > MAX_NUMBER_DIGITS
            or abs(parts.exponent) > MAX_NUMBER_EXPONENT
            or abs(value.adjusted()) > MAX_NUMBER_EXPONENT
            or value.copy_abs() > Decimal("1.7976931348623157e308")):
        raise ValueError("JSON number exceeds safe magnitude or precision limits")
    return value


def _multiple_of(validator, divisor, instance, schema):
    if validator.is_type(instance, "number"):
        # Fractions avoid both binary float error and Decimal context rounding.
        if (Fraction(instance) / Fraction(divisor)).denominator != 1:
            yield ValidationError("Number is not an exact multiple")


_EXACT_VALIDATOR = validators.extend(
    Draft202012Validator, {"multipleOf": _multiple_of},
    type_checker=Draft202012Validator.TYPE_CHECKER.redefine(
        "integer", lambda checker, value: type(value) is int or (
            isinstance(value, Decimal) and value == value.to_integral_value())))


def _bounded(value, depth=0, counter=None):
    if counter is None:
        counter = [0]
    counter[0] += 1
    if counter[0] > MAX_NODES or depth > MAX_DEPTH:
        raise ValueError("JSON exceeds complexity limits")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-finite JSON number")
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError("JSON contains invalid Unicode") from None
    if isinstance(value, dict):
        for key, item in value.items():
            _bounded(key, depth + 1, counter)
            _bounded(item, depth + 1, counter)
    elif isinstance(value, list):
        for item in value:
            _bounded(item, depth + 1, counter)


def strict_json(text, limit=MAX_OUTPUT_BYTES, *, exact=False):
    if not isinstance(text, str):
        raise ValueError("JSON must be text")
    try:
        size = len(text.encode("utf-8"))
    except UnicodeEncodeError:
        raise ValueError("JSON contains invalid Unicode") from None
    if size > limit:
        raise ValueError("JSON exceeds size limit")
    try:
        value = json.loads(
            text, object_pairs_hook=_pairs, parse_constant=_constant,
            parse_int=lambda token: int(_number(token)),
            parse_float=lambda token: _number(token) if exact else float(_number(token)))
        _bounded(value)
        return value
    except (RecursionError, OverflowError) as exc:
        raise ValueError("JSON exceeds complexity limits") from exc


def final_json_text(text, schema=None):
    """Validate the complete protocol document before unwrapping a final envelope.

    Keep the final value's original numeric lexemes; never repair, scan for a
    plausible object, or round-trip it through binary floats.
    """
    value = strict_json(text, exact=True)
    if not isinstance(value, dict) or "final" not in value:
        return text
    decoder = json.JSONDecoder(parse_float=Decimal)
    pos = text.index("{") + 1
    while True:
        pos = _whitespace(text, pos)
        key, pos = decoder.raw_decode(text, pos)
        pos = _whitespace(text, pos) + 1  # colon (document already validated)
        start = _whitespace(text, pos)
        item, end = decoder.raw_decode(text, start)
        if key == "final":
            if isinstance(item, str) and schema is not None and schema.validator is not None:
                # Historical protocol envelopes contain JSON-encoded text.
                # A schema-matching JSON string is also a legitimate final value.
                try:
                    schema.validate(item)
                    return item
                except ValueError:
                    pass
            return text[start:end]
        pos = _whitespace(text, end) + 1  # comma


def _whitespace(text, pos):
    while pos < len(text) and text[pos] in " \t\r\n":
        pos += 1
    return pos


def _canonical(value):
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, dict):
        return "{" + ",".join(json.dumps(key, ensure_ascii=False) + ":" + _canonical(value[key])
                              for key in sorted(value)) + "}"
    if isinstance(value, list):
        return "[" + ",".join(_canonical(item) for item in value) + "]"
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _schema_subset(schema):
    if not isinstance(schema, dict):
        raise ValueError("Schema must be an object")
    unsupported = set(schema) - _KEYWORDS
    if unsupported:
        raise ValueError("Unsupported schema keyword")
    # The dependency's meta-schema checker recognizes Python ints, not integral
    # Decimals. These keywords are integers in JSON Schema (1.0 is also integral).
    for keyword in ("minLength", "maxLength", "minItems", "maxItems", "minProperties", "maxProperties"):
        value = schema.get(keyword)
        if isinstance(value, Decimal) and value == value.to_integral_value():
            schema[keyword] = int(value)
    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        raise ValueError("Schema properties must be an object")
    for child in properties.values():
        _schema_subset(child)
    if "items" in schema:
        _schema_subset(schema["items"])
    additional = schema.get("additionalProperties")
    if isinstance(additional, dict):
        _schema_subset(additional)


class StructuredOutput:
    def __init__(self, schema_text=""):
        if not isinstance(schema_text, str):
            raise ValueError("JSON Schema must be text.")
        if not schema_text.strip():
            self.validator = None
            self.schema = None
            self.schema_text = ""
            self.native_numbers_exact = True
            return
        exact_schema = strict_json(schema_text, MAX_SCHEMA_BYTES, exact=True)
        _schema_subset(exact_schema)
        try:
            _EXACT_VALIDATOR.check_schema(exact_schema)
        except SchemaError as exc:
            raise ValueError("Invalid JSON Schema (keyword {}).".format(str(exc.validator)[:64])) from None
        self.validator = _EXACT_VALIDATOR(exact_schema)
        # Public provider payloads remain standard JSON-serializable objects.
        self.schema = strict_json(schema_text, MAX_SCHEMA_BYTES)
        self.schema_text = _canonical(exact_schema)
        # Internal serialization can expand numeric/Unicode spelling; the
        # original provider-supplied schema has already passed its input limit.
        self.native_numbers_exact = exact_schema == strict_json(
            json.dumps(self.schema, ensure_ascii=False, separators=(",", ":")), exact=True)

    def validate(self, text):
        value = strict_json(text, exact=True)
        if self.validator is None:
            return value
        try:
            self.validator.validate(value)
        except ValidationError as exc:
            path = "/".join(str(part)[:40] if isinstance(part, int) else "*" for part in list(exc.absolute_path)[:20])
            raise ValueError("JSON does not satisfy schema (keyword {}, path /{}).".format(
                str(exc.validator)[:64], path)) from None
        except (OverflowError, RecursionError):
            raise ValueError("JSON validation exceeded safe complexity limits.") from None
        return value

    def guidance(self):
        if self.validator is None:
            return "Return only a single valid JSON value."
        return "Return only JSON matching this JSON Schema:\n" + self.schema_text

def settings(output_format, schema_text, enforcement, retries):
    if output_format not in ("text", "json"):
        raise ValueError("Invalid output format.")
    if output_format == "text":
        return None
    if enforcement not in ("auto", "native", "local"):
        raise ValueError("Invalid JSON enforcement.")
    if isinstance(retries, bool) or not isinstance(retries, int) or not 0 <= retries <= 3:
        raise ValueError("JSON retries must be from 0 to 3.")
    return StructuredOutput(schema_text)
