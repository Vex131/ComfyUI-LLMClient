# Typed Pattern Extract

Use **LLM Typed Pattern Extract** (`LLMTypedPatternExtract`) to connect validated
JSON to genuine ComfyUI `STRING`, `INT`, `FLOAT`, and `BOOLEAN` inputs.

The installed ComfyUI V3 API declares backend output types per node class, not
per value of a pattern widget. Frontend-only type labels cannot change the
executor's `RETURN_TYPES` validation. This companion has twelve **fixed backend
sockets** (three per type), while the original **LLM Pattern Extract**
retains its twelve STRING outputs and existing dynamic labels/links.

## Declarations

Provide only the declarations needed, up to three of each type:

```text
positive : STRING = prompt.positive
steps : INT = generation.steps
cfg : FLOAT = generation.cfg
enabled : BOOLEAN = enabled
```

The grammar is `label : TYPE = path`. Type names are uppercase. Labels must be
unique. An empty path uses the label; blank lines and lines starting with `#`
are ignored. Each type's declarations fill its slots in line order:

| Declaration occurrence | STRING | INT | FLOAT | BOOLEAN |
| --- | --- | --- | --- | --- |
| First | 0: `string` | 1: `int` | 2: `float` | 3: `boolean` |
| Second | 4: `string_2` | 5: `int_2` | 6: `float_2` | 7: `boolean_2` |
| Third | 8: `string_3` | 9: `int_3` | 10: `float_3` | 11: `boolean_3` |

Indices are zero-based. Original indices 0–3 and their saved links do not move.
For example, `steps : INT = steps` and `seed : INT = seed` use slots 1 and 5;
no STRING, FLOAT or BOOLEAN declarations are required. Reordering declarations
of the same type intentionally changes which value fills that type's slots.

Unconfigured slots return `ExecutionBlocker(None)`, not fabricated values.
The installed executor skips consumers connected to those slots, while other
configured slots execute normally. Unlinked unused slots have no consumers.
All slots remain visible; the frontend does not fake or dynamically change
backend types. Old four-output workflows gain the appended slots on restoration.

Example input:

```json
{
  "prompt": {"positive": "A lighthouse in a storm", "negative": ""},
  "generation": {"steps": 30, "cfg": 4.5},
  "enabled": true
}
```

Paths support dotted object keys and nonnegative array indexes:
`items[0].name`. They are not Python expressions, JSONPath queries, or code.
Literal property names containing path punctuation cannot be addressed with
this grammar. Paths are limited to 512 characters, 32 segments, and array index
1,000,000; actual list bounds are also checked.

## Strict values

| Output | Accepted JSON value |
| --- | --- |
| STRING | A JSON string only |
| INT | An exactly integral JSON number within ±9,007,199,254,740,991, including `30.0` or `3e1` |
| FLOAT | A finite JSON number; integer inputs must also be within the safe INT range |
| BOOLEAN | A JSON boolean only |

There is no implicit conversion from `"30"` to INT or `"false"` to BOOLEAN.
Booleans are not numbers. Decimal parsing precedes conversion, so fractional
values are never rounded or truncated into INT. FLOAT returns a Python `float` and
uses normal finite binary floating-point representation.

Missing values, null, incompatible types, overflow, invalid JSON, duplicate
keys, invalid Unicode, and non-finite numbers fail explicitly. There is no
implicit zero/false/empty default and no `on_missing` policy on the companion.
These failures prevent invalid typed values from reaching downstream nodes.

The companion accepts one complete top-level JSON object, without Markdown
fences or surrounding prose. The shared strict parser checks the entire document,
including unselected properties, for duplicate keys, invalid Unicode and unsafe
numbers. Input is limited to 1 MiB UTF-8, depth 20 and 2,048 nodes; declarations
to 8 KiB UTF-8. Numeric bounds match [structured output](structured-output.md).
Typed regex extraction is deliberately unsupported: unrestricted
backtracking regexes cannot provide the required bounded-execution guarantee.
Use the legacy node for existing string-only regex workflows.

## Legacy compatibility

The original `LLMPatternExtract` still accepts `label = pattern`, uses dotted
JSON paths or its existing regex extraction, and stringifies values as before.
Its `continue`/`block` missing-value behavior, lenient legacy JSON parsing,
dynamic labels, and saved connections remain unchanged. Do not add typed
declarations to that legacy grammar and expect typed sockets.

Changing a pattern cannot change the companion's output types or reconnect
an incompatible wire to another slot. The executor validates compatible
connections against the real fixed V3 output schema.

See [structured output](structured-output.md) for upstream validation and
[the API example](../examples/api/multiple-images-structured-api.json) for multiple
images, schema validation, and all four typed outputs without diffusion loading.

The editor displays configured typed outputs using their declaration labels. It retains a linked unused output to avoid deleting workflow connections. The backend still uses its original fixed typed indices; editor prompt serialization maps compact socket positions to the canonical backend names. API prompts sent directly to the server retain the fixed indices described above. A connected patterns input has unknown runtime declarations, so its full output set is available.
