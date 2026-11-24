# Model management

### LLM Unload

`offload_vram_to_ram` / `release_all` / `wake_up`. Support depends on the
server (matrix below); unsupported servers fail with a clear error. Each
provider request for an unload operation has a 30-second timeout.

Connect LLM Chat's `output` to the optional `text` input, then use LLM
Unload's `text` output downstream to ensure generation finishes before
unloading and downstream processing waits for the unload command. Text is
passed through unchanged; `status` remains the first output. Leave `text`
unconnected for standalone commands such as `wake_up`.

## Unload support

| Server | What works | Requirements |
|--------|-----------|--------------|
| vLLM | sleep level 1 (weights to RAM), level 2 (discard), wake | `--enable-sleep-mode` and `VLLM_SERVER_DEV_MODE=1` |
| llama.cpp | `/models/load`, `/models/unload` | router mode (`--models-dir`) |
| Strata | `release_all` unloads; `wake_up` loads ahead of a request | A Strata version with `/unload` and `/load`; the next request also loads automatically. `offload_vram_to_ram` is not supported. |

### Free ComfyUI Models

Use this node after image or video generation to request unloading all
ComfyUI-managed models and clear unused device cache before starting an LLM.
Connect any data to `anything` and route the `anything` output to the next operation; the
value and its type are preserved. The `status` output is a string available
after cleanup. Connect an output to the LLM stage to enforce ordering.

`free_vram` unloads managed models from devices and clears unused device cache.
`free_vram_and_ram` additionally runs Python garbage collection
for unreferenced objects. It does not clear workflow caches or guarantee that
referenced model weights are released from RAM or reloaded from disk.

This does not unload external providers such as Strata, or guarantee release
of memory held outside ComfyUI's model manager. ComfyUI may reload models
when a later node needs them.
