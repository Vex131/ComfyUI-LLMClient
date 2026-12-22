# LLM Typed Pattern Extract

Read one complete JSON object into genuine STRING, INT, FLOAT, and BOOLEAN outputs. Connect Generate `output` to `text_input`, or paste JSON into `text`; connected input always takes precedence.

## Inputs

| Input ID | Default / choices | Description |
| --- | --- | --- |
| `text` | Empty multiline | JSON source when `text_input` is disconnected. |
| `text_input` | Optional STRING socket | Connected JSON text. |
| `mode` | `json` only | Regex is not supported. |
| `patterns` | Common generation fields (below) | One `label : TYPE = path` declaration per line. |
| `on_missing` | `block` (`block` / `continue`) | Missing key blocks all output branches, or only that field's branch with continue. |

Default declarations:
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

## Outputs

| Output ID | Type | Description |
| --- | --- | --- |
| `string`, `string_2`… | STRING | STRING declarations in order. |
| `int`, `int_2`… | INT | INT declarations in order. |
| `float`, `float_2`… | FLOAT | FLOAT declarations in order. |
| `boolean`, `boolean_2`… | BOOLEAN | BOOLEAN declarations in order. |
| `fields` | `LLM_EXTRACTED_FIELDS` | Internal bundle for extended fields. |

## Example

```json
{"prompt":{"positive":"A lighthouse"},"generation":{"steps":30,"cfg":4.5},"seed":18446744073709551615}
```

Use `positive : STRING = prompt.positive`, `steps : INT = generation.steps`, `cfg : FLOAT = generation.cfg`, and `seed : INT = seed`. An empty path uses the label. Paths support dotted keys and nonnegative array indexes such as `stages[1].steps`; blank lines and `#` comments are ignored. Labels must be unique and types uppercase.

## Limitations and common mistakes

STRING requires a JSON string; INT requires an exactly integral number; FLOAT requires a finite number; BOOLEAN requires true/false. There is no coercion from `"30"` to INT or `"false"` to BOOLEAN. Large integer seeds remain exact in JSON text. `block` is the default; `continue` skips only missing fields and keeps valid fields. Neither invents defaults. Null, wrong types, invalid JSON, duplicate keys, and unsafe numbers still fail under either policy.

Output sockets appear top to bottom in declaration order, and wires follow their sockets when lines move. Each type's sockets carry that type's declarations in line order. The first sixteen direct backend sockets remain stable; further fields are routed through execution-only adapters. There is no declared field-count cap, but declarations are limited to 8 KiB and input parsing is bounded. Keep declaration order stable when saved connections matter.
