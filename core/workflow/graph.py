"""Bounded execution graph sanitization."""
from dataclasses import dataclass, field
import itertools
import math
from .schemas import (
    MAX_NODES, MAX_EDGES, SAFE_CLASS, MODEL_KEYS, EDGE_KEYS,
    FLOW_TYPES, MODEL_TYPES, MODEL_NODES, KNOWN_OUTPUTS, INPUT_TYPES,
    DIMENSION_KEYS, DIMENSION_NODES, SETTINGS_BY_NODE, _id, _filename,
    _schema, _link, _value,
)


@dataclass
class GraphSnapshot:
    nodes: dict = field(default_factory=dict)
    edges: list = field(default_factory=list)
    truncated: bool = False
    available: bool = False


def sanitize_graph(prompt, dynprompt, schemas):
    """Build an execution-local graph; raw prompts and host objects are not retained."""
    snapshot = GraphSnapshot()
    if dynprompt is not None:
        try:
            ids = list(itertools.islice(dynprompt.all_node_ids(), MAX_NODES + 1))
            getter = dynprompt.get_node
        except (AttributeError, TypeError):
            ids, getter = [], lambda _: None
    elif isinstance(prompt, dict):
        ids = list(itertools.islice(prompt, MAX_NODES + 1))
        getter = prompt.get
    else:
        return snapshot
    snapshot.available = True
    snapshot.truncated = len(ids) > MAX_NODES
    pending = []
    for raw_id in ids[:MAX_NODES]:
        nid = _id(raw_id)
        if not nid:
            continue
        try:
            raw = getter(raw_id)
        except (KeyError, TypeError):
            continue
        if not isinstance(raw, dict):
            continue
        cls = raw.get("class_type")
        if not isinstance(cls, str) or not SAFE_CLASS.fullmatch(cls):
            continue
        ins, outs, combos = _schema(schemas.get(cls))
        data = {"class_type": cls, "inputs": {}, "outputs": outs or list(KNOWN_OUTPUTS.get(cls, ()))}
        model_fields = set(MODEL_NODES.get(cls, ()))
        if cls not in MODEL_NODES and "MODEL" in data["outputs"]:
            model_fields.update(set(combos) & MODEL_KEYS)
        raw_inputs = raw.get("inputs", {})
        if not isinstance(raw_inputs, dict):
            raw_inputs = {}
        if len(raw_inputs) > 256:
            snapshot.truncated = True
        for key, value in itertools.islice(raw_inputs.items(), 256):
            if not isinstance(key, str):
                continue
            link = _link(value)
            typ = ins.get(key)
            if link and typ != "LITERAL_ARRAY" and (key in EDGE_KEYS or typ in FLOW_TYPES | MODEL_TYPES):
                pending.append((link[0], nid, key, link[1], typ or INPUT_TYPES.get(key)))
            elif key in model_fields:
                name = _filename(value)
                if (cls not in MODEL_NODES and
                        (value not in combos[key] or not name or
                         not name.lower().endswith((".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf")))):
                    continue
                if name:
                    data["inputs"][key] = name
                elif value is not None:
                    data["inputs"][key] = "unresolved"
            elif key in SETTINGS_BY_NODE.get(cls, ()):
                safe = _value(key, value)
                if safe is not None:
                    data["inputs"][key] = safe
                elif link:
                    data["inputs"][key] = "unresolved"
            elif key in DIMENSION_KEYS and cls in DIMENSION_NODES:
                if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and 0 < value <= 1000000:
                    data["inputs"][key] = value
                elif link:
                    data["inputs"][key] = "unresolved"
        snapshot.nodes[nid] = data
    for src, dst, key, slot, typ in pending:
        if src in snapshot.nodes and dst in snapshot.nodes:
            outputs = snapshot.nodes[src]["outputs"]
            if outputs and (slot >= len(outputs) or
                            (typ and outputs[slot] and typ != outputs[slot] and typ != "*")):
                continue
            if not outputs and slot != 0:
                continue
            if typ in ("LIST", "ARRAY") and not outputs:
                continue
            if len(snapshot.edges) >= MAX_EDGES:
                snapshot.truncated = True
                break
            snapshot.edges.append((src, dst, key, slot, typ))
    snapshot.edges.sort()
    return snapshot
