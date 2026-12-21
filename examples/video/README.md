# Sampled-video workflows

Import these **frontend workflow JSON** files by opening or dragging them into
ComfyUI. They are not API prompt illustrations. Nothing executes on import.

Before queueing:

1. Select your own already running image-capable provider and model in Provider.
   The loopback address and `SELECT_LOCAL_VISION_MODEL` are placeholders, not
   a provider certification or automatic server launcher.
2. Upload/select a video in Load Video, and an image where used.
3. Review every node and prompt. These workflows contain no diffusion models.
4. Video Config defaults to fixed temporal sampling (`fixed_fps`). Set the segment to fit your
   source and review the active strategy controls. Video context planning
   requires reliable serving capacity or an explicit Context Management target.

| Workflow | Purpose |
| --- | --- |
| `basic.json` | Default video understanding, final answer and ordinary stats |
| `custom-sampling.json` | Fixed FPS video sampling with a shared Model Config and context-aware frame fitting |
| `reference-structured.json` | Reference IMAGE + VIDEO, schema-validated review; configurable existing JSON enforcement |
| `review-refine.json` | A writes prompt → B reviews owned input fixture with A's session → C refines using B's session |
| `persistent.json` | Memory-enabled video turn and inherited text follow-up; no preset persistent identity |
| `agent.json` | Read-only workflow inspection tool, no assets/web tools, sampled analysis |

## V2 importable recipes

Import any workflow under [`v2/`](v2/) into ComfyUI. Each is a complete,
credential-free frontend graph derived from the custom-sampling workflow. The
local provider URL and model are placeholders; select a real image-capable
provider/model before queueing. These workflows demonstrate settings, not
provider acceptance or model quality.

| Workflow | Video Config choice |
| --- | --- |
| `v2/all-frames.json` | Every eligible frame; original dimensions (`max_megapixels=0`) |
| `v2/sparse-interval.json` | Fixed temporal sampling in seconds-between-frames units |
| `v2/fixed-fps.json` | Requested FPS with fail-on-overflow policy |
| `v2/uniform-count.json` | Requested frame quantity across the logical segment |
| `v2/resolution-reduction.json` | Reduce frame resolution to fit context |
| `v2/balanced-overflow.json` | Balance modest resolution and frame-count reductions |

Regenerate these six graphs, maintained video examples and the public template after changing their
shared graph structure with:

```text
python examples/video/build_v2_examples.py
```

Scene Detection, Adaptive Motion and Smart Adaptive are removed; their baseline
evidence did not establish sufficient repeatable equal-budget advantages.
There is no automatic conversion of obsolete workflows.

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
