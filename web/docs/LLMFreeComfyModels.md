# Free ComfyUI Models

Release ComfyUI-managed model resources and pass an upstream value through unchanged.

## Inputs
| Input ID | Default / choices | Description |
| --- | --- | --- |
| `anything` | Required, matched type | Value to pass through; also establishes execution order. |
| `mode` | `free_vram` (`free_vram` / `free_vram_and_ram`) | Unload ComfyUI models from VRAM; the second option also runs garbage collection for unused Python objects. |

## Outputs

| Output ID | Type | Description |
| --- | --- | --- |
| `anything` | Matched input type | Unchanged passthrough. |
| `status` | STRING | Cleanup result. |

## Example

```text
Upstream result → Free ComfyUI Models.anything
Free ComfyUI Models.anything → downstream input
```

## Limitations and common mistakes
This manages local ComfyUI models only, not an external LLM server. Active references may keep weights in system RAM; RAM cleanup is not guaranteed to remove objects still in use.
The passthrough must lead to an active output branch for cleanup to execute.
Use **LLM Unload**, with appropriate server authorization, for provider resources.
