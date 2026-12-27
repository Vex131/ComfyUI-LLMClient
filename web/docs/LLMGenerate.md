# LLM Generate

Send a prompt to the selected model. Connect **LLM Provider** to required `model`; optionally connect the configuration nodes below.

## Inputs

| Input ID | Default / choices | Purpose |
| --- | --- | --- |
| `model` | Required `LLM_PROVIDER` | Provider URL and model. |
| `model_config` | Optional | Sampling, output limit, timeout, image/video settings. |
| `agent_config` | Optional | Enables configured tools and Agent loop; absent means direct generation. |
| `context_management` | Optional | Context target, workflow context, compaction. |
| `system_prompt` | Empty | Multiline instructions. A connected `system_prompt_input` overrides it, even when empty. |
| `prompt` | Empty | Multiline request. A connected `prompt_input` overrides it, even when empty. |
| `image` | Optional IMAGE | Image/batch for joint analysis; vision capability is required. |
| `files` | Optional `LLM_DOCUMENTS` | Full extracted text by default; Agent RAG can retrieve passages instead. |
| `system_prompt_input`, `prompt_input` | Optional socket inputs | Connected STRING values override the corresponding editor. |
| `session` | Optional STRING socket | Inherit another Generate's conversation snapshot. Not prompt text or a provider cache handle. |
| `reasoning_effort` | `default` | Provider-specific reasoning request; custom values may be entered. |
| `seed` | -1; -1–2,147,483,647 | -1 omits seed; fixed seeds request repeatability, not a guarantee. |
| `output_format` | `text` / `json` (default text) | JSON mode parses and validates one JSON value. |
| `json_schema` | Empty | Optional schema text used only in JSON mode. |
| `json_enforcement` | `auto` / `native` / `local` (default auto) | Enforcement strategy; results are locally validated. |
| `json_retries` | 1; 0–3 | Extra repair requests after invalid JSON. |
| `memory` | false | Save successful turns persistently when on. When off, each successful run starts fresh and retains only its turn in temporary state for a later memory-ON promotion. |
| `sessions` | Empty; advanced | Selected saved conversation, managed by the session control when memory is enabled. |
| `session_owner` | Empty; optional advanced API input | Stable node identity for temporary promotion and attachment reuse. Managed by the editor. |
| `live_stats` | true; optional, no socket | Show runtime monitoring. Turning it off does not remove final `stats`. |
| `debug` | Optional `LLM_DEBUG_CONFIG` | Console diagnostics and monitoring update interval. |
| `video` | Optional VIDEO | Sampled visual frames; audio is not sent. Video Config connects through Model Config. |
| `audio` | Optional AUDIO | Native waveform for configured audio retrieval only. Current provider adapters do not transport audio; without Audio RAG configuration, the request fails. |

## Outputs

| Output ID | Type | Description |
| --- | --- | --- |
| `output` | STRING | Answer or JSON text. |
| `reasoning` | STRING | Separately returned reasoning, if available. |
| `session` | STRING | Updated canonical session snapshot. |
| `stats` | STRING | Available usage/timing/media summary. |

## Example

```text
LLM Provider.model → LLM Generate.model
LLM Generate.output → LLM Text Preview.text
```

Enter a question in `prompt`; connect `output` to a text consumer. For image questions, connect an IMAGE batch; for JSON, choose `json` and optionally supply a schema.

For a generation-settings response, set `output_format=json`, ask for an object
with `positive` and `steps`, and use this `json_schema`:

```json
{
  "type": "object",
  "properties": {
    "positive": {"type": "string"},
    "steps": {"type": "integer", "minimum": 1}
  },
  "required": ["positive", "steps"],
  "additionalProperties": false
}
```

Connect `output` to Typed Pattern Extract and configure only the corresponding
declarations. This node returns JSON **text**, not separate typed outputs.

## Limitations and common mistakes

Without Agent Config, no tool loop runs. A connected session transfers conversation state; memory independently controls persistence. JSON output is not automatically converted to typed values—use **LLM Typed Pattern Extract** when downstream nodes need typed sockets. Model capabilities, limits, and output support depend on the provider.

- `auto` enforcement prefers provider JSON support and can fall back locally.
  `native` requires provider support; `local` uses instructions and validation.
  Every strategy validates locally; repairs can make extra billable requests.
- The supported schema subset excludes references, regex patterns and combinators.
  Do not paste JSON data into `json_schema`; it describes the expected data.
- Selecting the same saved session with memory ON shares its history; each
  memory-OFF run starts fresh and is not inherited by another memory-OFF run. A
  connected session with an empty system instruction inherits the prior one; a
  nonempty instruction replaces it. Session snapshots are not ordinary chat text.
- Provider cache reuse is best-effort, not guaranteed by a fixed seed. Requests
  still run on each execution; session state is not bypassed by output caching.
- Image, video and document attachments can consume context and disclose their
  contents to the selected provider. Video submits sampled images; audio is not
  provider generation transport. Audio RAG uses local retrieval adapters and
  remains subject to installed-model and media limits.
