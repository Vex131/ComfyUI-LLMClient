# Migration guide

This guide covers upgrading saved workflows and installations between
ComfyUI-LLMClient versions. Each version migration is a section below. The
node itself never converts graphs on load; a migration is done with the
converter script or by following the written procedure.

## Migrating from 0.1.0 to 1.0.0

Version 0.1.0 shipped four nodes: LLM Provider, LLM Model Config, LLM Chat
and LLM Unload. Version 1.0.0 replaces LLM Chat with the unified **LLM
Generate** node and extends the rest of the pack.

### What changes

| 0.1.0 | 1.0.0 | Notes |
| --- | --- | --- |
| LLM Chat node | Removed; use **LLM Generate** | Inputs and outputs map as described below. |
| LLM Provider node | Kept | The `api_key` input and the `info` output are gone. API keys now live outside the workflow (Manage API Keys button) and are matched to the provider URL at run time. |
| LLM Model Config node | Kept | Sampling widgets were restructured (explicit provider-default switches, penalty controls, timeout). `reasoning_effort` moved to LLM Generate. |
| LLM Unload node | Kept | The `wake_up` mode was removed; `release_all` is the default. A text passthrough input/output was added. |
| (none) | LLM Context Management, LLM Agent Config, Load Files, LLM RAG Config, LLM Pattern Extract, LLM Typed Pattern Extract, LLM Text Preview, LLM Debug Config, LLM Image Config, LLM Video Config, Free ComfyUI Models | New in 1.0.0. |

## RAG configuration compatibility

New workflows use `LLMRagConfigV3`, displayed as **LLM RAG Config**, connected
to one or more typed modality configuration nodes. The original
`LLMRagConfig` is deprecated but remains registered with its exact historical
schema and execute behavior, including explicit native verification, legacy
embedding settings, and the `media_sources` socket. `LLMMediaSources` is also
deprecated and retains its ID, type, paths, and annotations. Existing editor
graphs and API prompts are not rewritten automatically, preserving legacy
verification behavior. V2 and the separate image/video RAG nodes are also
retained as deprecated compatibility nodes. Do not use those deprecated IDs in
new examples.

`python tools/migrate_workflow.py WORKFLOW.json --visual-rag` creates a separate
`.migrated.json` acceptance copy for recognized V2 API prompts and classic
editor graphs with validated node, widget and link layouts. It maps the
registered CLIP and SigLIP visual presets to their current selector labels,
retains legacy config nodes and shared settings, and reports conflicting models,
devices or profiles rather than discarding them. Unknown custom profile IDs,
connected visual widgets and other ambiguous layouts are retained unchanged:
keep V2 or manually configure the approved model in the new node. No custom
profile ID is assumed to be a local path. The old audio node is not rewritten.
`--check` reports without writing, `--in-place` is not allowed, and an existing
acceptance copy is not overwritten. Check the converted graph and installed
model before running it.

Version 0.1.0 had no session feature, so workflows installed from the
registry carry no session files to migrate. Users who installed from a git
checkout before 1.0.0 may have session files under
`ComfyUI/user/llmclient/sessions`; they are **not** imported into the new
session store automatically. Back them up before updating if they matter.

### LLM Chat to LLM Generate

| 0.1.0 LLM Chat | 1.0.0 LLM Generate |
| --- | --- |
| `model` input | `model` input (same connection) |
| `model_config` input | `model_config` input (same connection) |
| `image` input | `image` input (same connection) |
| `system_prompt` widget | `system_prompt` widget |
| `prompt` widget | `prompt` widget |
| `seed` widget | `seed` widget |
| `vision` widget | Removed. Vision capability is detected automatically; image sizing and labels are controlled by LLM Image Config. |
| `output` output | `output` output (same slot) |
| `reasoning` output | `reasoning` output (same slot) |

LLM Generate adds optional connections (`agent_config`, `context_management`,
`files`, `session`, `debug`, `video`) and widgets (reasoning effort, JSON
output, memory/sessions) that did not exist in 0.1.0; defaults are fine for a
straight chat replacement.

### Recommended procedure

1. **Back up.** Copy every saved workflow file you want to keep, and any
   `ComfyUI/user/llmclient/sessions` contents from a git-checkout install.
2. **Update the node.** Through ComfyUI Manager, or `git pull` plus
   `python -m pip install -r requirements.txt` in the ComfyUI Python
   environment for a manual install. Restart ComfyUI.
3. **Convert saved workflows** with the script below, or by hand.
4. **Open each converted workflow** in ComfyUI and queue a test run. The
   first run re-probes the provider, so run Test Connection on LLM Provider
   if the model list looks stale.
5. **Re-add API keys** with the Manage API Keys button on LLM Provider for
   every provider that used the old `api_key` input.
6. **Re-save** the workflows after verifying them.

An unconverted workflow loads with LLM Chat shown as a missing node; the
rest of the graph stays connected, so manual replacement is additive.

### Converter script

`tools/migrate_workflow.py` rewrites saved workflow JSON files. It is
standalone (standard library only) and can be run from the installed node
folder with any Python 3:

```text
python tools/migrate_workflow.py WORKFLOW.json [more.json ...] [--in-place] [--check]
```

- Default: writes `WORKFLOW.migrated.json` next to each input and prints a
  per-node report.
- `--in-place`: overwrites each file after saving a `WORKFLOW.json.bak`
  backup.
- `--check`: prints the report without writing anything.
- Exit code 2 means a file could not be read or parsed.

The script accepts the classic editor format (top-level `nodes`) and the API
prompt format (top-level `prompt`, or a bare mapping of node id to
`class_type`). It converts LLM Chat nodes to LLM Generate with the widget
and link mapping above, normalizes LLM Provider and LLM Unload records, and
reports anything a human should check: API keys that must be re-added, links
into the removed `info` output, a `wake_up` unload mode, a legacy
`reasoning_effort` value, and dropped `vision` overrides.

LLM Model Config sampling widgets are left untouched on purpose: the current
frontend migrates the legacy layout when the node loads, and the runtime
still honors the old negative sentinels for API-format inputs.

**Limitations.** Only the exact 0.1.0 layouts are converted. Graphs saved
from intermediate git checkouts (for example an LLM Chat with extra widgets,
or an LLM Agent node) are reported and left untouched; convert those by hand.
Nodes inside ComfyUI subgraphs are not rewritten. Re-running the script on an
already converted file is a no-op.

### Manual replacement

Without the script, for each workflow:

1. Add an **LLM Generate** node.
2. Connect the old LLM Chat's `model`, `model_config` and `image` inputs to
   the matching Generate inputs.
3. Copy the `system_prompt`, `prompt` and `seed` widget values across. Drop
   any `vision` override.
4. Reconnect whatever consumed the `output` and `reasoning` outputs; the
   names and slots are unchanged.
5. Delete the missing LLM Chat node.
6. Check LLM Provider for a previously entered API key (re-add via Manage
   API Keys), and LLM Unload for `wake_up` (choose the intended mode).

### Related reading

- [Node reference](../nodes.md) — the current public node set.
- [Context and memory](../context-and-memory.md) — sessions and continuation.
- [Security and privacy](../security.md) — how API keys are stored.
