# Structured output

Chat and Agent expose the same four controls directly on their configuration.
`output_format` is `text` (default) or `json`. In JSON mode, a nonempty
`json_schema` is parsed and enforced; an empty schema means strict JSON parsing
without schema validation.

## Configure

The three JSON controls appear directly below `output_format` when JSON output
is selected and are hidden for `text`; their values are passed through from the
selected configuration rather than overridden by the UI.

| Setting | Values/default | Behavior |
| --- | --- | --- |
| `output_format` | `text` (default), `json` | Text ignores all JSON settings. JSON requires one complete JSON value. |
| `json_schema` | Optional multiline text; empty | Nonempty schema is mandatory input to parsing and local validation; empty means strict JSON parsing only. |
| `json_enforcement` | `auto` (default), `native`, `local` | Selects native transport policy when applicable; local always validates parsed output. |
| `json_retries` | 1 (range 0–3) | Optional tools-off validation repairs; excludes mandatory native finalization. |

For schema-free JSON, all JSON values are valid under local enforcement.
`auto` uses native JSON-object formatting for recognized OpenAI models at
`api.openai.com`; this mechanism requires a top-level object. Choose `local` for
scalar or array JSON. Values are never silently wrapped. A nonempty schema is
always parsed and validated; malformed schemas fail. `text` ignores the schema,
enforcement, and retry settings.

For schema-bearing JSON, `auto` conservatively uses the native schema mechanism
only for recognized OpenAI models at `api.openai.com` when the schema is
compatible. For schema-free JSON it uses native JSON-object formatting on that
recognized target. Unknown models, local OpenAI-compatible endpoints, and other
hosts use local enforcement. Explicit `native` attempts the relevant mechanism
even on an unknown compatible endpoint; unsupported requests fail. Sending
Both schema-free and schema-bearing native requests serialize the format via
`response_format`: schema-free JSON uses `json_object`, while JSON with a
supplied schema uses the `json_schema` format and serializes that schema. This
identifies the request mechanism, not proof of constrained decoding by the
server. An `auto` fallback is bounded to explicit unsupported format/schema
rejection. Authentication, rate-limit, context, server, timeout, transport, or
cancellation failures do not trigger fallback.

## Supported schema subset and bounds

Schemas use a restricted Draft 2020-12 subset: `type`, `properties`, `required`,
`additionalProperties`, `items`, `enum`, `const`, `description`, `title`,
`minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `multipleOf`,
`minLength`, `maxLength`, `minItems`, `maxItems`, `minProperties`, and
`maxProperties`. Nested object properties, array items, and schema-valued
`additionalProperties` are checked recursively.

Unsupported keywords are rejected, including `$schema`, `$ref`, regex
constraints, combinators such as `oneOf`/`allOf`, and remote or local references.
This is intentionally not a general-purpose JSON Schema implementation.

Input schema text is limited to 32 KiB. Parsed JSON is bounded to depth 20 and
2,048 nodes. Model output is limited to 1 MiB UTF-8. Duplicate keys,
non-finite numbers, invalid/unpaired Unicode, excessive complexity, and
non-object root schemas are rejected where applicable. Output must be one
complete JSON value satisfying the schema: Markdown fences, surrounding prose,
and implicit value coercion are not accepted. Validation errors expose a
bounded keyword/path diagnostic, not the rejected response value.

Numeric constraints use exact decimal parsing and rational `multipleOf`
arithmetic, without tolerance. Bounds, numeric `enum` and `const` likewise
compare exact values, keeping booleans distinct. Numeric tokens are limited to
1,024 coefficient digits, exponent and adjusted-exponent magnitude 308, and
absolute value at most `1.7976931348623157e308`. Extreme representations outside
these limits are rejected, not silently rounded.

The native schema mechanism uses a narrower compatibility subset than local
validation. Exact schema-number meaning is guarded: unsafe lossy serialization
uses local enforcement in `auto` and fails explicitly in `native`.

## Agent behavior and response contract

For Agent native enforcement, a successful result must come from a tools-off
request that actually carried the native response format and then passed local
validation. Tool-capable iterations omit that format, so a preliminary answer
requires mandatory native finalization even if it is already valid. This
mandatory request runs with `json_retries=0`; optional retries are additional
repairs after an invalid finalization. In local mode, a valid preliminary answer
returns immediately; an invalid one consumes the first optional retry.

Finalization and repair are counted in `max_iterations` and request statistics,
including unsupported-native attempts and fallback requests. Insufficient
iteration/context budget fails explicitly rather than returning an unconstrained
answer as native success. Finalization and repairs never dispatch tools or rerun
completed tools. Their temporary instructions and rejected answers are not
saved as conversation turns. Tool iterations do not receive final-format
constraints, and the tool protocol remains independent of output formatting.

The Agent JSON tool protocol accepts `{"final": <JSON value>}`. For example,
`{"final":"true"}` unwraps to the JSON string `"true"`, not boolean `true`.
Legacy JSON-encoded-string envelope behavior is retained only when a formal
schema is supplied and matches the encoded JSON. The envelope is strictly parsed
before unwrapping, including unselected properties.

For a successful schema-validated response, Chat/Agent `output` remains a
STRING containing the provider's JSON text, not a re-serialization of the
parsed value. Property order, whitespace, Unicode escapes, and floating-point
lexical forms are retained. The root schema must be an object; it may validate
values such as `null` or nested arrays where allowed by the implementation.

## Typed extraction and examples

Use [LLM Typed Pattern Extract](typed-extraction.md) after a validated response
when downstream nodes require actual `STRING`, `INT`, `FLOAT`, and `BOOLEAN`
socket values. The legacy pattern extractor remains string-only.

The [multiple-image structured API workflow](../examples/multiple-images-structured-api.json)
demonstrates schema validation, multiple images, and typed extraction without
loading diffusion models. Replace its provider/model settings with a compatible
server and use suitable image inputs for your environment.
