# LLM Text Preview

Display text for reading/copying while preserving the full value downstream.

## Inputs

| Input ID | Type | Description |
| --- | --- | --- |
| `text` | Required STRING | Text to display. |

## Outputs

| Output ID | Type | Description |
| --- | --- | --- |
| `text` | STRING | Complete input unchanged. |

## Example

```text
LLM Generate.output → LLM Text Preview.text
```

## Limitations and common mistakes

The visible preview is bounded to 1 MiB of UTF-8 data and may be shortened for very large text. The output remains complete. This is an output/inspection node and does not submit text to an LLM provider.
