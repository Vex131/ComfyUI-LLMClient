# LLM Pattern Extract

Extract STRING values from JSON or ordinary text. Connect Generate `output` to `text_input`, or use the `text` editor. A connected `text_input` overrides the editor, including when empty.

## Inputs

| Input ID | Default / choices | Description |
| --- | --- | --- |
| `text` | Empty multiline | Source text when no `text_input` is connected. |
| `text_input` | Optional STRING socket | Connected source text. |
| `mode` | `json` (`json` / `regex`) | Read JSON keys or search plain text. |
| `patterns` | `positive_prompt =` and `negative_prompt =` | One `label = pattern` declaration per line. |
| `on_missing` | `continue` (`continue` / `block`) | Continue returns empty strings for missing/empty values; block skips every connected output branch if any field is missing/empty. |

## Outputs

| Output ID | Type | Description |
| --- | --- | --- |
| `field_1`…`field_12` | STRING | Direct extracted outputs. |
| `fields` | `LLM_EXTRACTED_FIELDS` | Internal bundle used for extended output routing. |

## Example

```text
positive =
steps = generation.steps
```

Use JSON such as `{"positive":"A lighthouse","generation":{"steps":30}}`.
The outputs are `A lighthouse` and the text `30`. Replace the default declarations
when your JSON uses different keys.

JSON declarations use a key/path: `positive =` reads key `positive`; `positive = prompts.positive` reads a nested key and labels the output `positive`. Regex example: `steps = Steps:\s*(\d+)` extracts `30` from `Steps: 30`. A named group `value` wins, otherwise group 1 or the whole match is returned. Add `(?s)` when a regex must match across lines. Blank lines and `#` comments are ignored.

## Limitations and common mistakes

Outputs are all STRING. The first twelve direct fields use `field_1`…`field_12` (socket labels follow declarations); additional fields are dynamically routed by the editor, without a fixed field-count cap. Values are not typed numbers. JSON mode accepts a top-level object, including fenced JSON or an object after surrounding prose; missing values and null become empty text. Objects and lists become JSON text. Paths use dotted object keys, not array-index syntax. Invalid JSON follows `on_missing`; invalid regex raises an error. For strict typed JSON fields and array-index paths use **LLM Typed Pattern Extract**.
