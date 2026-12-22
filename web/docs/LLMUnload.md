# LLM Unload

Ask the connected LLM server to release or offload model resources. This does not unload ComfyUI diffusion models.

## Inputs
| Input ID | Default / choices | Description |
| --- | --- | --- |
| `model` | Required `LLM_PROVIDER` | Provider/server and selected model. |
| `mode` | `release_all` (`release_all` / `offload_vram_to_ram`) | Release resources, or request VRAM-to-RAM offload where supported (vLLM operation). |
| `text` | Optional STRING socket | Text to pass through. |

## Outputs

| Output ID | Type | Description |
| --- | --- | --- |
| `status`, `text` | STRING | Operation result and input passthrough. |

## Example

```text
LLM Provider.model → LLM Unload.model
LLM Generate.output → LLM Unload.text
LLM Unload.text → LLM Text Preview.text
```

The text connection makes unloading happen after generation; the final preview
keeps the branch executable. Alternatively connect `status` to a text consumer.

## Limitations and common mistakes
Operations depend on server profile and configuration; unsupported operations fail. The server is revalidated before an administrative request, which has an internal 120-second deadline. This node may affect a remote or local provider, so ensure the selected server is one you administer.

VRAM-to-RAM offload is available only for supported vLLM setups. A released
llama.cpp server requires router mode; llama.cpp and Strata reload on subsequent
inference. After vLLM sleep, resume or restart the provider before requesting
inference. Do not run independent vLLM sleep controls concurrently.
