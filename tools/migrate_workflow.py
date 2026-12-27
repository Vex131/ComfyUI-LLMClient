#!/usr/bin/env python3
"""Migrate saved ComfyUI workflows from ComfyUI-LLMClient 0.1.0 to 1.0.0.

Standalone tool: standard library only, no ComfyUI import required. Accepts
saved workflow JSON in the classic editor format (top-level ``nodes``) or the
API prompt format (top-level ``prompt``, or a bare mapping of node id to
``class_type``/``inputs``).

What is migrated automatically:

- ``LLMChat`` becomes ``LLMGenerate``. The model, model config and image
  links and the system_prompt, prompt, seed and seed-control widgets carry
  over; the removed ``vision`` widget is dropped and reported.
- ``LLMProvider`` is normalized to the current widget layout. An API key
  stored in the workflow cannot carry over (keys now live outside workflows);
  it is reported so it can be re-added with Manage API Keys. Links to the
  removed ``info`` output are dropped and reported.
- ``LLMUnload`` mode ``wake_up`` becomes ``release_all`` and is reported.
- ``LLMModelConfig`` sampling widgets are left untouched: the frontend
  migrates the legacy layout on load and the runtime still honors the old
  negative sentinels. A non-empty legacy ``reasoning_effort`` is reported
  because that control now lives on LLM Generate.

Nothing else is rewritten. Nodes whose saved layout does not match the
0.1.0 shape (for example intermediate git-checkout Chat/Agent graphs) are
reported and left untouched.

Usage:

    python tools/migrate_workflow.py WORKFLOW.json [more.json ...]
        [--in-place] [--check]

Writes ``<name>.migrated.json`` next to each input by default, ``--in-place``
overwrites after saving a ``<name>.json.bak`` copy, and ``--check`` only
prints the report. Exit code 2 means a file could not be read or parsed.
"""

import argparse
import json
import sys
from pathlib import Path

# 0.1.0 LLMChat: inputs array order and positional widget order.
OLD_CHAT_INPUT_ORDER = ["model", "system_prompt", "prompt", "model_config", "image", "vision", "seed"]
OLD_CHAT_WIDGET_ORDER = ["system_prompt", "prompt", "vision", "seed", "control_after_generate"]

# 1.0.0 LLMGenerate saved shape, mirrored from a current editor save:
# socket inputs first (schema order), then widget inputs.
GENERATE_SOCKETS = [
    ("model", "LLM_PROVIDER", False),
    ("model_config", "LLM_MODEL_CONFIG", True),
    ("agent_config", "LLM_AGENT_CONFIG", True),
    ("context_management", "LLM_CONTEXT_MANAGEMENT", True),
    ("image", "IMAGE", True),
    ("files", "LLM_DOCUMENTS", True),
    ("system_prompt_input", "STRING", True),
    ("prompt_input", "STRING", True),
    ("session", "STRING", True),
    ("debug", "LLM_DEBUG_CONFIG", True),
    ("video", "VIDEO", True),
]
GENERATE_SOCKET_LOCALIZED = {"system_prompt_input": "system_prompt", "prompt_input": "prompt"}
GENERATE_WIDGETS = [
    ("system_prompt", "STRING", False),
    ("prompt", "STRING", False),
    ("reasoning_effort", "STRING", False),
    ("seed", "INT", False),
    ("output_format", "COMBO", False),
    ("json_schema", "STRING", False),
    ("json_enforcement", "COMBO", False),
    ("json_retries", "INT", False),
    ("memory", "BOOLEAN", False),
    ("sessions", "STRING", False),
    ("live_stats", "BOOLEAN", True),
]
GENERATE_OUTPUTS = ["output", "reasoning", "session", "stats"]
GENERATE_DEFAULTS = {
    "system_prompt": "",
    "prompt": "",
    "reasoning_effort": "default",
    "seed": -1,
    "control_after_generate": "randomize",
    "output_format": "text",
    "json_schema": "",
    "json_enforcement": "auto",
    "json_retries": 1,
    "memory": False,
    "sessions": "",
    "live_stats": True,
}
# Serialized widgets_values order: widget order with the seed control value
# inserted directly after the seed, matching a current editor save.
GENERATE_WIDGET_VALUE_ORDER = [
    "system_prompt", "prompt", "reasoning_effort", "seed", "control_after_generate",
    "output_format", "json_schema", "json_enforcement", "json_retries",
    "memory", "sessions", "live_stats",
]
GENERATE_API_INPUTS = {
    "model", "model_config", "agent_config", "context_management", "system_prompt",
    "prompt", "image", "files", "system_prompt_input", "prompt_input", "session",
    "reasoning_effort", "seed", "output_format", "json_schema", "json_enforcement",
    "json_retries", "memory", "sessions", "session_owner", "live_stats", "debug", "video",
}

MIGRATION_DOC = "docs/migrations/migration-guide.md"


def _input_names(node):
    return [entry.get("name") for entry in node.get("inputs") or [] if isinstance(entry, dict)]


def _link_by_name(node):
    result = {}
    for entry in node.get("inputs") or []:
        if isinstance(entry, dict):
            result[entry.get("name")] = entry.get("link")
    return result


def _link_ids(links, node_id, slot):
    return [link[0] for link in links if isinstance(link, list) and len(link) >= 3
            and link[1] == node_id and link[2] == slot]


def _socket_entry(name, type_, optional, link):
    entry = {"localized_name": GENERATE_SOCKET_LOCALIZED.get(name, name), "name": name}
    if optional:
        entry["shape"] = 7
    entry["type"] = type_
    entry["link"] = link
    return entry


def _widget_entry(name, type_, optional, link=None):
    entry = {"localized_name": name, "name": name}
    if optional:
        entry["shape"] = 7
    entry["type"] = type_
    entry["widget"] = {"name": name}
    entry["link"] = link
    return entry


def _current_generate_names():
    return [name for name, _, _ in GENERATE_SOCKETS] + [name for name, _, _ in GENERATE_WIDGETS]


def _convert_chat(node, links, report):
    names = _input_names(node)
    named = node.get("widgets_values_named")
    values = node.get("widgets_values")
    if names == _current_generate_names():
        return False  # already an LLM Generate node
    if names != OLD_CHAT_INPUT_ORDER:
        report.append('  node {}: LLM Chat layout differs from 0.1.0 ({} inputs); '
                      'left untouched - convert it to LLM Generate manually '
                      '(see {}).'.format(node.get("id"), len(names), MIGRATION_DOC))
        return False
    if isinstance(named, dict) and any(key in named for key in ("system_prompt", "prompt")):
        old = {key: named.get(key) for key in OLD_CHAT_WIDGET_ORDER}
    elif isinstance(values, list) and len(values) in (4, 5):
        old = dict(zip(OLD_CHAT_WIDGET_ORDER, values))
    else:
        report.append('  node {}: LLM Chat widget values are not a recognizable 0.1.0 record; '
                      'left untouched - convert it manually (see {}).'.format(node.get("id"), MIGRATION_DOC))
        return False

    carried = {"model", "model_config", "image"}
    link_by_name = _link_by_name(node)
    for name, link in link_by_name.items():
        if link is not None and name not in carried:
            report.append('  node {}: dropped link on removed input {!r}.'.format(node.get("id"), name))

    vision = old.get("vision")
    if vision not in (None, "auto"):
        report.append('  node {}: dropped vision override {!r}; the current node detects '
                      'vision capability automatically and LLM Image Config controls '
                      'image sizing.'.format(node.get("id"), vision))

    seed = old.get("seed")
    control = old.get("control_after_generate")
    widget_values = {
        "system_prompt": old.get("system_prompt") or "",
        "prompt": old.get("prompt") or "",
        "reasoning_effort": "default",
        "seed": seed if isinstance(seed, int) else -1,
        "control_after_generate": control if control in ("randomize", "fixed") else "randomize",
        "output_format": "text",
        "json_schema": "",
        "json_enforcement": "auto",
        "json_retries": 1,
        "memory": False,
        "sessions": "",
        "live_stats": True,
    }

    node["type"] = "LLMGenerate"
    node["inputs"] = [_socket_entry(name, type_, optional, link_by_name.get(name) if name in carried else None)
                      for name, type_, optional in GENERATE_SOCKETS]
    node["inputs"] += [_widget_entry(name, type_, optional) for name, type_, optional in GENERATE_WIDGETS]
    node["outputs"] = [
        {"localized_name": name, "name": name, "type": "STRING",
         "links": _link_ids(links, node.get("id"), slot) or None}
        for slot, name in enumerate(GENERATE_OUTPUTS)
    ]
    node["widgets_values"] = [widget_values[key] for key in GENERATE_WIDGET_VALUE_ORDER]
    node["widgets_values_named"] = dict(widget_values)
    report.append('  node {}: LLM Chat -> LLM Generate (system_prompt, prompt and seed carried; '
                  'output/reasoning links preserved).'.format(node.get("id")))
    return True


def _convert_provider(node, links, removed_links, report):
    names = _input_names(node)
    if names == ["base_url", "model"]:
        return False  # already current
    if names != ["base_url", "api_key", "model"]:
        report.append('  node {}: LLM Provider layout differs from 0.1.0; left untouched '
                      '(see {}).'.format(node.get("id"), MIGRATION_DOC))
        return False
    named = node.get("widgets_values_named")
    values = node.get("widgets_values")
    test_label = "Test Connection"
    if isinstance(named, dict):
        base_url = named.get("base_url", "")
        api_key = named.get("api_key", "")
        model = named.get("model", "")
        if isinstance(named.get("test_connection"), str) and named["test_connection"]:
            test_label = named["test_connection"]
    elif isinstance(values, list) and len(values) >= 3:
        base_url, api_key, model = values[0], values[1], values[2]
        if len(values) > 3 and isinstance(values[3], str) and values[3]:
            test_label = values[3]
    else:
        report.append('  node {}: LLM Provider widget values are not a recognizable 0.1.0 record; '
                      'left untouched (see {}).'.format(node.get("id"), MIGRATION_DOC))
        return False

    if api_key:
        report.append('  node {}: API key stored in this workflow does not carry over. Re-add it '
                      'with the Manage API Keys button after updating.'.format(node.get("id")))

    link_by_name = _link_by_name(node)
    node["inputs"] = [
        _widget_entry("base_url", "STRING", False, link_by_name.get("base_url")),
        _widget_entry("model", "COMBO", False, link_by_name.get("model")),
    ]
    node["widgets_values"] = [base_url, model, test_label, "Manage API Keys"]
    node["widgets_values_named"] = {
        "base_url": base_url, "model": model,
        "test_connection": test_label, "api_keys": "Manage API Keys",
    }
    info_ids = _link_ids(links, node.get("id"), 1)
    removed_links.update(info_ids)
    node["outputs"] = [
        {"localized_name": "model", "name": "model", "type": "LLM_PROVIDER",
         "links": _link_ids(links, node.get("id"), 0) or None},
    ]
    if info_ids:
        report.append('  node {}: removed {} link(s) from the removed "info" output.'.format(
            node.get("id"), len(info_ids)))
    return True


def _convert_unload(node, report):
    names = _input_names(node)
    if names == ["model", "text", "mode"]:
        return False  # already current
    if names != ["model", "mode"]:
        report.append('  node {}: LLM Unload layout differs from 0.1.0; left untouched '
                      '(see {}).'.format(node.get("id"), MIGRATION_DOC))
        return False
    named = node.get("widgets_values_named")
    values = node.get("widgets_values")
    if isinstance(named, dict) and "mode" in named:
        mode = named.get("mode")
    elif isinstance(values, list) and values:
        mode = values[0]
    else:
        mode = "release_all"
    if mode == "wake_up":
        mode = "release_all"
        report.append('  node {}: LLM Unload mode "wake_up" was removed; set to "release_all". '
                      'Confirm the intended mode.'.format(node.get("id")))
    link = _link_by_name(node).get("model")
    node["inputs"] = [
        _socket_entry("model", "LLM_PROVIDER", False, link),
        _socket_entry("text", "STRING", True, None),
        _widget_entry("mode", "COMBO", False),
    ]
    node["widgets_values"] = [mode]
    node["widgets_values_named"] = {"mode": mode}
    node["outputs"] = [
        {"localized_name": "status", "name": "status", "type": "STRING",
         "links": _link_ids_from_node(node, 0)},
        {"localized_name": "text", "name": "text", "type": "STRING", "links": None},
    ]
    return True


def _link_ids_from_node(node, slot):
    # Unload output links are preserved from the original record; the caller
    # rewrites node["outputs"] last, so read the previous links first.
    previous = node.get("outputs") or []
    if slot < len(previous) and isinstance(previous[slot], dict):
        return previous[slot].get("links")
    return None


def _note_model_config(node, report):
    named = node.get("widgets_values_named")
    values = node.get("widgets_values")
    effort = None
    if isinstance(named, dict) and "reasoning_effort" in named:
        effort = named["reasoning_effort"]
    elif isinstance(values, list) and len(values) == 5:
        effort = values[4]
    if effort:
        report.append('  node {}: LLM Model Config "reasoning_effort" ({!r}) moved to LLM '
                      'Generate; set the Generate node\'s reasoning_effort widget. Sampling '
                      'widgets migrate automatically on load.'.format(node.get("id"), effort))


def migrate_ui_workflow(data):
    report = []
    nodes = [node for node in data.get("nodes") or [] if isinstance(node, dict)]
    by_id = {node.get("id"): node for node in nodes}
    links = [link for link in data.get("links") or [] if isinstance(link, list)]
    removed_links = set()
    changed = False

    for node in nodes:
        node_type = node.get("type")
        if node_type == "LLMChat":
            changed = _convert_chat(node, links, report) or changed
        elif node_type == "LLMProvider":
            changed = _convert_provider(node, links, removed_links, report) or changed
        elif node_type == "LLMUnload":
            changed = _convert_unload(node, report) or changed
        elif node_type == "LLMModelConfig":
            _note_model_config(node, report)
        elif node_type in ("LLMAgent", "LLMChatLegacy"):
            report.append('  node {}: legacy node {!r} is not a 0.1.0 shape; convert it to '
                          'LLM Generate manually (see {}).'.format(node.get("id"), node_type, MIGRATION_DOC))

    if removed_links:
        for link in links:
            if link[0] in removed_links:
                target = by_id.get(link[3]) if len(link) >= 4 else None
                for entry in (target or {}).get("inputs") or []:
                    if isinstance(entry, dict) and entry.get("link") == link[0]:
                        entry["link"] = None
        data["links"] = [link for link in links if link[0] not in removed_links]

    return data, report, changed


def migrate_api_workflow(data):
    report = []
    changed = False
    prompt = data.get("prompt") if isinstance(data.get("prompt"), dict) else None
    if prompt is None and data and all(isinstance(value, dict) and "class_type" in value
                                       for value in data.values()):
        prompt = data
    if prompt is None:
        raise ValueError("API workflow has no 'prompt' mapping of nodes.")

    provider_ids = {key for key, value in prompt.items()
                    if isinstance(value, dict) and value.get("class_type") == "LLMProvider"}

    for node_id, node in prompt.items():
        if not isinstance(node, dict):
            continue
        class_type = node.get("class_type")
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        if class_type == "LLMChat":
            node["class_type"] = "LLMGenerate"
            if "vision" in inputs:
                if inputs["vision"] != "auto":
                    report.append('  node {}: dropped vision override {!r}; the current node '
                                  'detects vision capability automatically.'.format(node_id, inputs["vision"]))
                del inputs["vision"]
            unknown = sorted(key for key in inputs if key not in GENERATE_API_INPUTS)
            if unknown:
                report.append('  node {}: LLM Chat inputs {} are not LLM Generate inputs; '
                              'kept as-is, verify after loading.'.format(node_id, unknown))
            changed = True
        elif class_type == "LLMProvider":
            api_key = inputs.pop("api_key", None)
            if api_key:
                report.append('  node {}: API key stored in this workflow does not carry over. '
                              'Re-add it with the Manage API Keys button.'.format(node_id))
            changed = True
        elif class_type == "LLMUnload":
            if inputs.get("mode") == "wake_up":
                inputs["mode"] = "release_all"
                report.append('  node {}: LLM Unload mode "wake_up" was removed; set to '
                              '"release_all". Confirm the intended mode.'.format(node_id))
                changed = True
        elif class_type == "LLMModelConfig":
            if inputs.get("reasoning_effort"):
                report.append('  node {}: "reasoning_effort" moved to LLM Generate; set it '
                              'on the Generate node.'.format(node_id))

    # Drop references to the removed provider "info" output wherever they occur.
    for node_id, node in prompt.items():
        if not isinstance(node, dict):
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for key, value in list(inputs.items()):
            if (isinstance(value, list) and len(value) == 2
                    and value[0] in provider_ids and value[1] == 1):
                del inputs[key]
                report.append('  node {}: input {!r} referenced the removed provider '
                              '"info" output; removed it.'.format(node_id, key))

    return data, report, changed


def convert(data):
    if isinstance(data, dict) and isinstance(data.get("nodes"), list):
        return migrate_ui_workflow(data)
    return migrate_api_workflow(data)


def convert_modular_rag(data):
    """Explicit API-prompt conversion; ambiguous editor arrays remain untouched.

    This operation only moves document settings. Existing coordinator settings,
    source connections and node IDs stay intact. It never edits its input object.
    """
    from copy import deepcopy
    result = deepcopy(data)
    report = []
    if isinstance(result, dict) and isinstance(result.get("nodes"), list):
        return result, [
            "  Editor graph retained unchanged: load/save with compatibility widgets, "
            "export API format, then use --modular-rag on that disposable export."
        ], False
    prompt = result.get("prompt", result) if isinstance(result, dict) else None
    if not isinstance(prompt, dict) or not all(
            isinstance(node, dict) and "class_type" in node for node in prompt.values()):
        raise ValueError("Expected an API prompt mapping.")
    changed = False
    next_id = max((int(key) for key in prompt if str(key).isdigit()), default=0) + 1
    for identifier, node in list(prompt.items()):
        if node.get("class_type") != "LLMRagConfig":
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict) or "document_rag" in inputs:
            continue
        if "media_sources" in inputs:
            report.append("  node {}: legacy Media Sources retained; modular conversion skipped "
                          "to preserve its enabled modalities and annotations.".format(identifier))
            continue
        model = inputs.get("embedding_model")
        if model is None:
            report.append("  node {}: no explicit embedding selector; retained unchanged.".format(identifier))
            continue
        document = {"embedding_model": deepcopy(model)}
        for key in ("device", "embedding_config", "chunk_size", "chunk_overlap"):
            if key in inputs:
                document[key] = deepcopy(inputs[key])
        new_id = str(next_id)
        while new_id in prompt:
            next_id += 1
            new_id = str(next_id)
        next_id += 1
        prompt[new_id] = {"class_type": "LLMDocumentRagConfig", "inputs": document}
        # Leave legacy values present so existing linked inputs are not removed.
        # The connected document node overrides exactly these same settings.
        inputs["document_rag"] = [new_id, 0]
        report.append("  node {}: document configuration copied to node {}; "
                      "legacy values and all source/shared controls retained.".format(identifier, new_id))
        changed = True
    return result, report, changed


VISUAL_PRESETS = {
    "openai/clip-vit-base-patch32": "CLIP ViT-B/32 | ~151M params | ~605 MB download",
    "openai/clip-vit-large-patch14": "CLIP ViT-L/14 | ~428M params | ~1.7 GB download",
    "google/siglip-base-patch16-224": "SigLIP Base | ~203M params | ~816 MB download",
    "google/siglip-so400m-patch14-384": "SigLIP So400m | ~878M params | ~3.5 GB download",
}
DEFAULT_VISUAL_MODEL = "openai/clip-vit-base-patch32"
VISUAL_SOURCES = (("image_rag", "LLMImageRagConfig"), ("video_rag", "LLMVideoRagConfig"))


def _visual_selection(settings):
    """Recognize historical raw model settings without assuming custom IDs are paths."""
    models = [value.get("visual_model", DEFAULT_VISUAL_MODEL) for value in settings]
    if len(models) == 2 and models[0] != models[1]:
        return None, "image/video visual model conflict; align the model IDs before migration"
    for key in ("device", "execution_profile", "visual_execution", "native_media_models"):
        if len(settings) == 2 and settings[0].get(key) != settings[1].get(key):
            return None, "image/video {} conflict; align settings before migration".format(key)
    if any(set(value) - {"visual_model"} for value in settings):
        return None, "unsupported visual device/profile settings; retain V2 or migrate manually"
    model = models[0]
    if not isinstance(model, str) or model not in VISUAL_PRESETS:
        return None, ("custom or unknown visual profile cannot be mapped safely; retain V2 "
                      "or configure an approved local model manually")
    return VISUAL_PRESETS[model], None


def _editor_visual_rag(result):
    """Convert only fully validated classic link-array graphs, leaving legacy nodes."""
    nodes = result.get("nodes")
    links = result.get("links")
    report = []
    if (not isinstance(links, list) or
            any(not isinstance(node, dict) or type(node.get("id")) is not int for node in nodes) or
            any(not isinstance(link, list) or len(link) != 6 or
                any(type(link[index]) is not int for index in range(5)) for link in links) or
            any(type(result.get(key, 0)) is not int for key in ("last_node_id", "last_link_id"))):
        return result, ["  Editor graph has an unsupported node/link shape; retained unchanged."], False
    by_id = {node["id"]: node for node in nodes}
    by_link = {link[0]: link for link in links}
    if len(by_id) != len(nodes) or len(by_link) != len(links):
        return result, ["  Editor graph has duplicate node/link IDs; retained unchanged."], False
    changed = False
    for node in list(nodes):
        if node.get("type") != "LLMRagConfigV2":
            continue
        identifier = node["id"]
        inputs = node.get("inputs")
        position = node.get("pos", [0, 0])
        if (not isinstance(inputs, list) or any(not isinstance(entry, dict) for entry in inputs) or
                not isinstance(position, list) or len(position) != 2 or
                any(type(value) not in (int, float) for value in position)):
            report.append("  node {}: unsupported coordinator inputs; retained unchanged.".format(identifier))
            continue
        names = [entry.get("name") for entry in inputs]
        if (any(not isinstance(name, str) for name in names) or len(set(names)) != len(names) or
                "visual_rag" in names or names[:4] !=
                ["document_rag", "image_rag", "video_rag", "audio_rag"]):
            report.append("  node {}: unsupported coordinator socket layout; retained unchanged.".format(identifier))
            continue
        # Every incident link must agree with both saved endpoint records.
        error = None
        for slot, entry in enumerate(inputs):
            link_id = entry.get("link")
            matches = [link for link in links if link[3] == identifier and link[4] == slot]
            if link_id is None:
                if matches:
                    error = "inconsistent input links"
                    break
            elif (len(matches) != 1 or matches[0][0] != link_id or
                  by_link.get(link_id) is not matches[0]):
                error = "inconsistent input links"
                break
        if any(link[3] == identifier and not 0 <= link[4] < len(inputs) for link in links):
            error = "invalid target slot"
        visual_links, settings = [], []
        if not error:
            for name, expected in VISUAL_SOURCES:
                slot = names.index(name)
                link_id = inputs[slot].get("link")
                if link_id is None:
                    continue
                edge = by_link[link_id]
                source = by_id.get(edge[1])
                outputs = source.get("outputs") if isinstance(source, dict) else None
                source_inputs = source.get("inputs") if isinstance(source, dict) else None
                values = source.get("widgets_values") if isinstance(source, dict) else None
                named = source.get("widgets_values_named") if isinstance(source, dict) else None
                if (not source or source.get("type") != expected or edge[2] != 0 or
                        edge[5] != ("LLM_IMAGE_RAG_CONFIG" if name == "image_rag" else "LLM_VIDEO_RAG_CONFIG") or
                        not isinstance(outputs, list) or len(outputs) != 1 or
                        not isinstance(outputs[0], dict) or
                        outputs[0].get("type") != edge[5] or
                        not isinstance(outputs[0].get("links"), list) or
                        outputs[0]["links"].count(link_id) != 1 or
                        not isinstance(source_inputs, list) or
                        _input_names(source) != ["visual_model"] or
                        source_inputs[0].get("link") is not None or
                        not isinstance(values, list) or len(values) != 1 or
                        (named is not None and (not isinstance(named, dict) or
                         set(named) != {"visual_model"} or named["visual_model"] != values[0]))):
                    error = "unsupported or connected visual widget layout"
                    break
                visual_links.append((name, edge, source))
                settings.append({"visual_model": values[0]})
        if error or not visual_links:
            if error:
                report.append("  node {}: {}; retained unchanged.".format(identifier, error))
            continue
        selection, error = _visual_selection(settings)
        if error:
            report.append("  node {}: {}; retained unchanged.".format(identifier, error))
            continue
        device = "GPU"
        doc_link = inputs[0].get("link")
        if doc_link is not None:
            edge = by_link[doc_link]
            document = by_id.get(edge[1])
            named = document.get("widgets_values_named") if isinstance(document, dict) else None
            doc_inputs = document.get("inputs") if isinstance(document, dict) else None
            doc_device = next((entry for entry in doc_inputs or []
                               if isinstance(entry, dict) and entry.get("name") == "device"), None)
            if (not document or document.get("type") != "LLMDocumentRagConfig" or edge[2] != 0 or
                    not isinstance(named, dict) or named.get("device") not in ("CPU", "GPU") or
                    not doc_device or doc_device.get("link") is not None):
                report.append("  node {}: document device cannot be determined; retained unchanged.".format(identifier))
                continue
            device = named["device"]
        new_id = max(result.get("last_node_id", 0), max(by_id, default=0)) + 1
        new_link_id = max(result.get("last_link_id", 0), max(by_link, default=0)) + 1
        flags = {name for name, _, _ in visual_links}
        values = [selection, device, "image_rag" in flags, "video_rag" in flags, ""]
        visual_node = {
            "id": new_id, "type": "LLMVisualRagConfig",
            "pos": [position[0] - 400, position[1]],
            "size": [340, 180], "flags": {}, "order": node.get("order", 0), "mode": 0,
            "inputs": [_widget_entry(name, kind, name == "execution_profile") for name, kind in (
                ("embedding_model", "COMFY_DYNAMICCOMBO_V3"), ("device", "COMBO"),
                ("index_images", "BOOLEAN"), ("index_videos", "BOOLEAN"),
                ("execution_profile", "STRING"))],
            "outputs": [{"localized_name": "visual_rag", "name": "visual_rag",
                         "type": "LLM_VISUAL_RAG_CONFIG", "links": [new_link_id]}],
            "properties": {"Node name for S&R": "LLMVisualRagConfig"},
            "widgets_values": values,
            "widgets_values_named": dict(zip(
                ("embedding_model", "device", "index_images", "index_videos", "execution_profile"), values)),
        }
        for _, edge, source in visual_links:
            source["outputs"][0]["links"].remove(edge[0])
            if not source["outputs"][0]["links"]:
                source["outputs"][0]["links"] = None
            links.remove(edge)
            del by_link[edge[0]]
        for edge in links:
            if edge[3] == identifier and edge[4] >= 3:
                edge[4] -= 1
        visual_socket = _socket_entry("visual_rag", "LLM_VISUAL_RAG_CONFIG", True, new_link_id)
        node["inputs"] = inputs[:1] + [visual_socket] + inputs[3:]
        node["type"] = "LLMRagConfigV3"
        if isinstance(node.get("properties"), dict):
            node["properties"]["Node name for S&R"] = "LLMRagConfigV3"
        edge = [new_link_id, new_id, 0, identifier, 1, "LLM_VISUAL_RAG_CONFIG"]
        links.append(edge)
        nodes.append(visual_node)
        by_id[new_id] = visual_node
        by_link[new_link_id] = edge
        result["last_node_id"] = max(result.get("last_node_id", 0), new_id)
        result["last_link_id"] = max(result.get("last_link_id", 0), new_link_id)
        report.append("  node {}: visual settings copied to node {}; legacy nodes retained.".format(identifier, new_id))
        changed = True
    return result, report, changed


def convert_visual_rag(data):
    """Consolidate recognized V2 graphs without mutating the original."""
    from copy import deepcopy
    result = deepcopy(data)
    report = []
    if isinstance(result, dict) and isinstance(result.get("nodes"), list):
        return _editor_visual_rag(result)
    prompt = result.get("prompt", result) if isinstance(result, dict) else None
    if not isinstance(prompt, dict) or not all(
            isinstance(node, dict) and "class_type" in node for node in prompt.values()):
        raise ValueError("Expected an API prompt mapping.")
    changed = False
    next_id = max((int(key) for key in prompt if str(key).isdigit()), default=0) + 1
    for identifier, node in list(prompt.items()):
        if node.get("class_type") != "LLMRagConfigV2":
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        if "visual_rag" in inputs:
            report.append("  node {}: existing visual_rag input conflicts; retained unchanged.".format(identifier))
            continue
        sources = {}
        source_settings = []
        error = None
        for name, expected in (("image_rag", "LLMImageRagConfig"),
                               ("video_rag", "LLMVideoRagConfig")):
            if name not in inputs:
                continue
            link = inputs[name]
            source = prompt.get(link[0]) if isinstance(link, list) and len(link) == 2 and link[1] == 0 and isinstance(link[0], str) else None
            if not isinstance(source, dict) or source.get("class_type") != expected:
                error = "unrecognized visual connection"
                break
            settings = source.get("inputs")
            if not isinstance(settings, dict):
                error = "unrecognized visual settings; retain V2 or migrate manually"
                break
            sources[name] = True
            source_settings.append(settings)
        if not sources:
            if error:
                report.append("  node {}: {}; retained unchanged.".format(identifier, error))
            continue
        selection, selection_error = _visual_selection(source_settings)
        if error or selection_error:
            report.append("  node {}: {}; retained unchanged.".format(
                identifier, error or selection_error))
            continue
        # V2 inherits its device from a connected document config, if present.
        device = "GPU"
        if "document_rag" in inputs:
            link = inputs["document_rag"]
            document = prompt.get(link[0]) if isinstance(link, list) and len(link) == 2 and link[1] == 0 and isinstance(link[0], str) else None
            settings = document.get("inputs") if isinstance(document, dict) and document.get("class_type") == "LLMDocumentRagConfig" else None
            if not isinstance(settings, dict) or settings.get("device", "GPU") not in ("GPU", "CPU"):
                report.append("  node {}: document device cannot be determined; retained unchanged.".format(identifier))
                continue
            device = settings.get("device", "GPU")
        new_id = str(next_id)
        while new_id in prompt:
            next_id += 1
            new_id = str(next_id)
        next_id += 1
        prompt[new_id] = {"class_type": "LLMVisualRagConfig", "inputs": {
            "embedding_model": selection,
            "device": device, "index_images": "image_rag" in sources,
            "index_videos": "video_rag" in sources, "execution_profile": ""}}
        inputs.pop("image_rag", None)
        inputs.pop("video_rag", None)
        inputs["visual_rag"] = [new_id, 0]
        node["class_type"] = "LLMRagConfigV3"
        report.append("  node {}: visual settings copied to node {}; legacy nodes retained.".format(identifier, new_id))
        changed = True
    return result, report, changed


def _target_path(path):
    return path.with_name(path.stem + ".migrated" + path.suffix)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Migrate saved ComfyUI workflows from ComfyUI-LLMClient 0.1.0 to 1.0.0.")
    parser.add_argument("workflows", nargs="+", help="workflow JSON file(s)")
    parser.add_argument("--in-place", action="store_true",
                        help="overwrite each file after saving a .json.bak copy")
    parser.add_argument("--check", action="store_true", help="print the report without writing")
    parser.add_argument("--modular-rag", action="store_true",
                        help="explicitly split document configuration in an API prompt; editor graphs stay unchanged")
    parser.add_argument("--visual-rag", action="store_true",
                        help="explicitly consolidate recognized V2 visual configuration into a separate copy")
    args = parser.parse_args(argv)
    if args.in_place and args.check:
        parser.error("--in-place and --check cannot be combined.")
    if args.in_place and args.modular_rag:
        parser.error("--modular-rag writes a separate acceptance copy; --in-place is not permitted.")
    if args.in_place and args.visual_rag:
        parser.error("--visual-rag writes a separate acceptance copy; --in-place is not permitted.")
    if args.modular_rag and args.visual_rag:
        parser.error("Select only one explicit migration at a time.")

    failed = False
    for raw in args.workflows:
        path = Path(raw)
        print(path)
        try:
            original = path.read_text(encoding="utf-8")
            data = json.loads(original)
            new, report, changed = (convert_visual_rag(data) if args.visual_rag else
                                    convert_modular_rag(data) if args.modular_rag else convert(data))
        except (OSError, ValueError) as exc:
            print("  error: {}".format(exc))
            failed = True
            continue
        for line in report:
            print(line)
        if not report and not changed:
            print("  nothing to migrate.")
            continue
        if args.check:
            print("  check only - no file written.")
            continue
        dumped = json.dumps(new, indent=2, ensure_ascii=False) + "\n"
        if args.in_place:
            backup = path.with_name(path.name + ".bak")
            backup.write_text(original, encoding="utf-8")
            path.write_text(dumped, encoding="utf-8")
            print("  wrote {} (backup: {})".format(path, backup))
        else:
            target = _target_path(path)
            try:
                if args.visual_rag:
                    with target.open("x", encoding="utf-8") as output:
                        output.write(dumped)
                else:
                    target.write_text(dumped, encoding="utf-8")
            except OSError as exc:
                print("  error writing {}: {}".format(target, exc))
                failed = True
                continue
            print("  wrote {}".format(target))
    return 2 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
