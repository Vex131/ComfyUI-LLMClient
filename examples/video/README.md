# Sampled-video workflows

Import these **frontend workflow JSON** files by opening or dragging them into
ComfyUI. They are not API prompt illustrations. Nothing executes on import.

Before queueing:

1. Select your own already running image-capable provider and model in Provider.
   The loopback address and `SELECT_LOCAL_VISION_MODEL` are placeholders, not
   a provider certification or automatic server launcher.
2. Upload/select a video in Load Video, and an image where used.
3. Review every node and prompt. These workflows contain no diffusion models.
4. For custom sampling, choose `uniform` or `fixed_fps` in Video Config and set
   an interval within your input's duration. The illustrated 0–5 second interval
   must be adjusted for shorter videos.

| Workflow | Purpose |
| --- | --- |
| `basic.json` | Default video understanding, final answer and ordinary stats |
| `custom-sampling.json` | Video Config through shared Model Config; compare uniform/timestamp ON with fixed-FPS/timestamp OFF after changing settings |
| `reference-structured.json` | Reference IMAGE + VIDEO, schema-validated review; configurable existing JSON enforcement |
| `review-refine.json` | A writes prompt → B reviews owned input fixture with A's session → C refines using B's session |
| `persistent.json` | Memory-enabled video turn and inherited text follow-up; no preset persistent identity |
| `agent.json` | Read-only workflow inspection tool, no assets/web tools, sampled analysis |

For `review-refine.json`, Load Video intentionally replaces an expensive video
generator. To use your own generator later, replace that source with its VIDEO
output; keep the independent session links. Create Video can likewise produce
VIDEO from an IMAGE batch, without running a diffusion model.

The persistent workflow creates an isolated new identity when first run.
Downstream identity inherits through `session`. Save/select your own history to
reopen it without the source. Never paste signed runtime session strings into a
workflow.

Only selected PNG frames and related text are sent. Audio and native provider
video transport are not implemented. Do not infer events between samples.
See the [video guide](../../docs/video-support.md) for limits and privacy, and
the [testing guide](../../docs/development/testing.md#video-support-qualification-status)
for qualification boundaries. Fixture demonstrations are not real-model
understanding or native-video certification.
