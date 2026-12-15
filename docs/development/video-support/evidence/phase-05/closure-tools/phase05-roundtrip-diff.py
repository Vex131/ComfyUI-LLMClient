import json
from pathlib import Path

root = Path.cwd()
saved = json.loads((root / ".playwright-mcp/phase05-closure-owned-compat-20261215.json").read_text())
after = json.loads((root / "docs/development/video-support/evidence/phase-05/closure-save-reload.json").read_text())["after"]
for a, b in zip(saved["nodes"], after["nodes"]):
    values = a.get("widgets_values_named", a.get("widgets_values"))
    if values != b["values"]:
        print(a["id"], a["type"], "values", values, b["values"])
    for kind in ("inputs", "outputs"):
        keys = ("name", "type", "link") if kind == "inputs" else ("name", "type", "links")
        expected = [{k: i[k] for k in keys if k in i} for i in a.get(kind, [])]
        if expected != b.get(kind, []):
            print(a["id"], a["type"], kind, json.dumps(expected), json.dumps(b.get(kind)))
print("links_match", saved["links"] == after["links"])
differences = []
for a, b in zip(saved["nodes"], after["nodes"]):
    added = [i for i in b.get("inputs", []) if i["name"] not in {j["name"] for j in a.get("inputs", [])}]
    if any(i.get("link") is not None for i in added):
        raise ValueError("Unexpected added connected input")
    differences.append({"node": a["id"], "type": a["type"],
                        "regenerated_unconnected_widget_inputs": [i["name"] for i in added]})
    if a.get("widgets_values_named", a.get("widgets_values")) != b["values"]:
        raise ValueError("Widget value changed")
    if a["id"] != b["id"] or a["type"] != b["type"]:
        raise ValueError("Node identity changed")
    for old in a.get("inputs", []):
        new = next(i for i in b.get("inputs", []) if i["name"] == old["name"])
        if old.get("link") != new.get("link") or old["type"] != new["type"]:
            raise ValueError("Input contract changed")
    old_outputs = [{k: i[k] for k in ("name", "type", "links") if k in i} for i in a.get("outputs", [])]
    if old_outputs != b.get("outputs", []):
        raise ValueError("Output contract changed")
if len(saved["nodes"]) != len(after["nodes"]) or saved["links"] != after["links"]:
    raise ValueError("Graph topology changed")
record = {
    "actual_save_and_file_import": True, "raw_descriptor_equality": False,
    "explanation": "Saved workflow omits unconnected widget-input descriptors; installed host regenerates them on import. No saved values, existing input contracts, links or outputs changed.",
    "node_count": len(after["nodes"]), "all_widget_values_equal": True,
    "all_saved_input_contracts_equal": True, "all_outputs_equal": True, "exact_links_equal": True,
    "differences": differences, "queued": False,
}
(root / "docs/development/video-support/evidence/phase-05/closure-save-reload-comparison.json").write_text(json.dumps(record, indent=2) + "\n")
