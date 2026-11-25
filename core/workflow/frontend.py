"""Strict, disposable projection of serialized frontend workflow metadata."""
import re
from .workflow import (MAX_EDGES, MAX_NODES, MODEL_NODES, SETTING_KEYS,
                       DIMENSION_KEYS, EDGE_KEYS, INPUT_TYPES, KNOWN_OUTPUTS,
                       SAFE_CLASS, _id, _type, _schema)

# Ordinary widget order in the built-in Comfy node definitions. Seed widgets
# serialize an additional frontend-only control-after-generate value.
WIDGETS = {
    "CheckpointLoaderSimple": ("ckpt_name",),
    "UNETLoader": ("unet_name", "weight_dtype"),
    "VAELoader": ("vae_name",),
    "CLIPLoader": ("clip_name", "type", "device"),
    "DualCLIPLoader": ("clip_name1", "clip_name2", "type", "device"),
    "LoraLoader": ("lora_name", "strength_model", "strength_clip"),
    "LoraLoaderModelOnly": ("lora_name", "strength_model"),
    "KSampler": ("seed", "@seed_control", "steps", "cfg", "sampler_name", "scheduler", "denoise"),
    "KSamplerAdvanced": ("add_noise", "noise_seed", "@seed_control", "steps", "cfg",
                         "sampler_name", "scheduler", "start_at_step", "end_at_step",
                         "return_with_leftover_noise"),
    "EmptyLatentImage": ("width", "height", "batch_size"),
}
SAFE_FIELDS = SETTING_KEYS | DIMENSION_KEYS | frozenset(
    key for fields in MODEL_NODES.values() for key in fields)
KNOWN_INPUTS = {
    "LLMPatternExtract": frozenset(("text_input",)),
    "CLIPTextEncode": frozenset(("text", "clip")),
    "KSampler": frozenset(("model", "positive", "negative", "latent_image")),
    "KSamplerAdvanced": frozenset(("model", "positive", "negative", "latent_image")),
    "LoraLoader": frozenset(("model", "clip")),
    "LoraLoaderModelOnly": frozenset(("model",)),
}


def _frontend_id(value):
    if not isinstance(value, (str, int)) or isinstance(value, bool):
        return None
    if isinstance(value, int) and not -10**80 < value < 10**80:
        return None
    if isinstance(value, str) and len(value) > 80:
        return None
    return _id(value)


def has_subgraphs(workflow, schemas):
    if not isinstance(workflow, dict):
        return False
    if workflow.get("definitions"):
        return True
    nodes = workflow.get("nodes")
    if not isinstance(nodes, list):
        return False
    return any(isinstance(n, dict) and isinstance(n.get("type"), str)
               and re.fullmatch(r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", n["type"])
               and n["type"] not in schemas for n in nodes[:MAX_NODES])


def project_frontend(workflow, schemas, node_id):
    if not isinstance(workflow, dict):
        return None, {}, "unavailable"
    nodes, links = workflow.get("nodes"), workflow.get("links")
    if not isinstance(nodes, list) or not isinstance(links, list):
        return None, {}, "partial"
    partial = len(nodes) > MAX_NODES or len(links) > MAX_EDGES or has_subgraphs(workflow, schemas)
    if len(nodes) > MAX_NODES or len(links) > MAX_EDGES:
        return None, {}, "partial"
    projected, modes, raw_nodes = {}, {}, {}
    node_ids = [_frontend_id(n.get("id")) for n in nodes if isinstance(n, dict)]
    duplicate_nodes = {nid for nid in node_ids if node_ids.count(nid) > 1}
    link_ids = [_frontend_id(link[0]) for link in links if isinstance(link, (list, tuple)) and len(link) == 6]
    duplicate_links = {lid for lid in link_ids if link_ids.count(lid) > 1}
    destinations = [(_frontend_id(link[3]), link[4]) for link in links
                    if isinstance(link, (list, tuple)) and len(link) == 6 and type(link[4]) is int]
    duplicate_destinations = {dest for dest in destinations if destinations.count(dest) > 1}
    for raw in nodes:
        if not isinstance(raw, dict):
            partial = True
            continue
        nid, cls = _frontend_id(raw.get("id")), raw.get("type")
        if (not nid or nid in duplicate_nodes or not isinstance(cls, str)
                or not SAFE_CLASS.fullmatch(cls)):
            partial = True
            continue
        raw_nodes[nid] = raw
        mode = raw.get("mode", 0)
        modes[nid] = {0: "normal", 2: "muted", 4: "bypassed"}.get(mode, "unknown") if type(mode) is int else "unknown"
        if modes[nid] == "unknown":
            partial = True
        values = raw.get("widgets_values_named", raw.get("widgets_values", {}))
        inputs = {}
        raw_inputs = raw.get("inputs", [])
        if not isinstance(raw_inputs, list) or len(raw_inputs) > 256:
            partial = True
            raw_inputs = []
        converted_names = {i.get("name") for i in raw_inputs
                           if isinstance(i, dict) and isinstance(i.get("name"), str)
                           and isinstance(i.get("widget"), dict)}
        input_names = [i.get("name") for i in raw_inputs if isinstance(i, dict)
                       and isinstance(i.get("name"), str)]
        if len(set(input_names)) != len(input_names):
            partial = True
        if isinstance(values, dict) and len(values) <= 256:
            inputs.update((k, v) for k, v in values.items() if k in SAFE_FIELDS and k not in converted_names)
            if converted_names & SAFE_FIELDS:
                partial = True
        elif isinstance(values, list) and cls in WIDGETS:
            # Converted inputs make positional serialization ambiguous; never
            # shift a model or setting into another widget's slot.
            converted = not isinstance(raw.get("inputs", []), list) or any(
                isinstance(i, dict) and isinstance(i.get("widget"), dict) for i in raw_inputs)
            order = WIDGETS[cls]
            if not converted and len(values) == len(order):
                inputs.update((k, v) for k, v in zip(order, values) if k in SAFE_FIELDS)
            elif values:
                partial = True
        elif values:
            partial = True
        projected[nid] = {"class_type": cls, "inputs": inputs}
    seen_links = set()
    for link in links:
        if not isinstance(link, (list, tuple)) or len(link) != 6:
            partial = True
            continue
        lid, src, slot, dst, target_slot, typ = link
        lid, src, dst = _frontend_id(lid), _frontend_id(src), _frontend_id(dst)
        if (not lid or lid in duplicate_links or lid in seen_links or src not in raw_nodes or dst not in raw_nodes
                or type(slot) is not int or type(target_slot) is not int or not 0 <= slot < 128
                or not 0 <= target_slot < 128 or (dst, target_slot) in duplicate_destinations):
            partial = True
            continue
        seen_links.add(lid)
        outputs, inputs = raw_nodes[src].get("outputs"), raw_nodes[dst].get("inputs")
        if (not isinstance(outputs, list) or len(outputs) > 128 or slot >= len(outputs) or not isinstance(outputs[slot], dict)
                or not isinstance(inputs, list) or len(inputs) > 256 or target_slot >= len(inputs) or not isinstance(inputs[target_slot], dict)):
            partial = True
            continue
        output, target = outputs[slot], inputs[target_slot]
        name = target.get("name")
        output_links = output.get("links")
        t, ot, it = _type(typ), _type(output.get("type")), _type(target.get("type"))
        if (not isinstance(name, str) or not SAFE_CLASS.fullmatch(name)
                or sum(isinstance(i, dict) and i.get("name") == name for i in inputs) != 1
                or (name not in EDGE_KEYS and it not in ("STRING", "CONDITIONING", "MODEL", "CLIP", "GUIDER"))
                or _frontend_id(target.get("link")) != lid or not isinstance(output_links, list) or len(output_links) > MAX_EDGES
                or sum(_frontend_id(x) == lid for x in output_links) != 1
                or not t or not ot or not it or t != ot or t != it
                or (name in INPUT_TYPES and INPUT_TYPES[name] != t)):
            partial = True
            continue
        known = KNOWN_OUTPUTS.get(projected[src]["class_type"])
        _, schema_outputs, _ = _schema(schemas.get(projected[src]["class_type"]))
        known = known or schema_outputs
        if not known and not (src == node_id and slot == 0 and t == "STRING"):
            partial = True
            continue
        if known and (slot >= len(known) or known[slot] != t):
            partial = True
            continue
        dest_inputs, _, _ = _schema(schemas.get(projected[dst]["class_type"]))
        known_inputs = KNOWN_INPUTS.get(projected[dst]["class_type"])
        if known_inputs is not None and name not in known_inputs and name not in dest_inputs:
            partial = True
            continue
        if name in dest_inputs and dest_inputs[name] != t:
            partial = True
            continue
        if name in projected[dst]["inputs"]:
            partial = True
        projected[dst]["inputs"][name] = [src, slot]
    return projected, modes, "partial" if partial else "available"
