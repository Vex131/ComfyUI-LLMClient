# Typed Pattern Extract

Use **LLM Typed Pattern Extract** (`LLMTypedPatternExtract`) to connect validated
JSON to genuine ComfyUI `STRING`, `INT`, `FLOAT`, and `BOOLEAN` inputs.

Both extraction nodes grow their visible outputs with the declarations.
There is no fixed field-count or per-type cap. The typed node retains its first
sixteen direct backend sockets for compatibility; additional outputs are routed
through internal typed adapters when the editor builds the execution prompt.
ComfyUI's real connection-type validation remains enabled.

Hover over an input for a short explanation. ComfyUI's native **Node Help**
shows the node's Markdown usage instructions and examples, without adding
widget rows or opening browser alerts.

## Declarations

New nodes default to generation settings, without repeating each JSON key:

```text
positive : STRING =
negative : STRING =
seed : INT =
steps : INT =
width : INT =
height : INT =
cfg : FLOAT =
sampler : STRING =
scheduler : STRING =
denoise : FLOAT =
```

Provide only the declarations needed. Add more for additional models, hires fix,
or image-to-image stages. Existing saved declarations are unchanged.
Use an explicit path when it differs from the label:

```text
positive : STRING = prompt.positive
steps : INT = generation.steps
cfg : FLOAT = generation.cfg
enabled : BOOLEAN = enabled
```

The grammar is `label : TYPE = path`. Type names are uppercase. Labels must be
unique. An empty path uses the label; blank lines and lines starting with `#`
are ignored. Each type's declarations fill its slots in line order. The first
four occurrences retain these direct API indices:

| Declaration occurrence | STRING | INT | FLOAT | BOOLEAN |
| --- | --- | --- | --- | --- |
| First | 0: `string` | 1: `int` | 2: `float` | 3: `boolean` |
| Second | 4: `string_2` | 5: `int_2` | 6: `float_2` | 7: `boolean_2` |
| Third | 8: `string_3` | 9: `int_3` | 10: `float_3` | 11: `boolean_3` |
| Fourth | 12: `string_4` | 13: `int_4` | 14: `float_4` | 15: `boolean_4` |

Indices are zero-based; the first sixteen backend indices and their saved
links never move. Editor sockets appear in declaration order, and a wire
follows its socket when lines are reordered.
For example, `steps : INT = steps` and `seed : INT = seed` use slots 1 and 5;
no STRING, FLOAT or BOOLEAN declarations are required. Reordering declarations
of the same type intentionally changes which value fills that type's slots.

Unconfigured slots return `ExecutionBlocker(None)`, not fabricated values.
The installed executor skips consumers connected to those slots, while other
configured slots execute normally. Unlinked unused slots have no consumers.
The editor displays configured outputs and any still-linked unused output.
It preserves saved socket identities when restoring workflows and re-sorts
sockets into declaration order with their wires; it does not change a
socket's type or silently delete its wires.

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
| INT | An exactly integral JSON number, including full unsigned 64-bit seeds, `30.0` or `3e1`, within the shared parser's numeric bounds |
| FLOAT | A finite JSON number; integer inputs must be within ±9,007,199,254,740,991 |
| BOOLEAN | A JSON boolean only |

There is no implicit conversion from `"30"` to INT or `"false"` to BOOLEAN.
Booleans are not numbers. Decimal parsing precedes conversion, so fractional
values are never rounded or truncated into INT. FLOAT returns a Python `float` and
uses normal finite binary floating-point representation.
INT values remain exact Python integers without a JavaScript-safe-integer cap;
downstream nodes may impose their own ranges. Keep large seeds in the connected
JSON text rather than converting them to JavaScript numeric widget values.

## Missing fields

`on_missing` is available on both extraction nodes. On the typed node:

- **block** (default): if a declared key or array element is missing, skip every
  output branch, including extended outputs.
- **continue**: skip only branches for missing fields; valid fields still run.

Neither option invents zero, false or empty-string values. An actual empty
STRING, zero, or false is valid. Null, incompatible types, overflow, invalid
JSON, duplicate keys, invalid Unicode and non-finite numbers still raise errors
under either policy, even if another field is missing.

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
dynamic labels, and saved connections remain unchanged. More than twelve
declarations are supported through the same internal adapter mechanism.
Its **continue** returns empty strings for missing or empty values; **block**
skips all output branches if any field is missing or empty.
Do not add typed
declarations to that legacy grammar and expect typed sockets.

Changing a pattern cannot change the companion's output types or reconnect
an incompatible wire to another slot. The executor validates compatible
connections against the real fixed V3 output schema.

See [structured output](structured-output.md) for upstream validation and
[the API example](../examples/api/multiple-images-structured-api.json) for multiple
images, schema validation, and all four typed outputs without diffusion loading.

## Execution prompts and API callers

Editor prompt serialization maps compact socket positions to stable backend
indices. The fifth and later occurrence of a type uses an internal
`LLMExtractOutput` adapter. It reads the already-parsed values from the extraction
node's `fields` bundle and exposes genuine STRING/INT/FLOAT/BOOLEAN outputs.
The parser runs once, not once per output. Adapters are execution-only and do
not add visible nodes to the saved editor workflow.

Exported API prompts include the adapters and can be submitted unchanged.
Direct API callers use the first sixteen typed indices in the table above.
For later fields, link `LLMExtractOutput.fields` to `[extract_node_id, 16]`
and set its `index` to `(occurrence - 1) * 4 + type_offset`, where STRING/INT/
FLOAT/BOOLEAN offsets are 0/1/2/3. Read the adapter output at that type offset.
For example, the fifth INT uses `index: 17` and adapter output 1.
The normal node keeps direct text indices 0–11; later fields use its bundle
at index 12 and an adapter `index` equal to the zero-based declaration number,
reading adapter output 0.

A connected `patterns` input has unknown runtime declarations. Its compatibility
sockets and any saved extended sockets remain available; the editor cannot
infer new socket names from text that exists only during execution.
Declaration-driven growth requires the current frontend prompt-mapping hooks;
direct API workflows can use explicit adapters instead.
