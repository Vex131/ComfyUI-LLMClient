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


def _target_path(path):
    return path.with_name(path.stem + ".migrated" + path.suffix)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Migrate saved ComfyUI workflows from ComfyUI-LLMClient 0.1.0 to 1.0.0.")
    parser.add_argument("workflows", nargs="+", help="workflow JSON file(s)")
    parser.add_argument("--in-place", action="store_true",
                        help="overwrite each file after saving a .json.bak copy")
    parser.add_argument("--check", action="store_true", help="print the report without writing")
    args = parser.parse_args(argv)
    if args.in_place and args.check:
        parser.error("--in-place and --check cannot be combined.")

    failed = False
    for raw in args.workflows:
        path = Path(raw)
        print(path)
        try:
            original = path.read_text(encoding="utf-8")
            data = json.loads(original)
            new, report, changed = convert(data)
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
            target.write_text(dumped, encoding="utf-8")
            print("  wrote {}".format(target))
    return 2 if failed else 0


if __name__ == "__main__":
    sys.exit(main())