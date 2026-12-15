import hashlib
import json
import os
from pathlib import Path
import sys
from urllib.request import urlopen, Request

ROOT = Path.cwd()
HOST = Path.home() / "ComfyUI"
E = ROOT / "docs/development/video-support/evidence/phase-05"
BASE = "http://100.84.76.75:8189"
CASES = [
    ("8afa92c6-3af9-4495-8352-990d2ead06be", "2", "persistent"),
    ("4041ebd2-2ec2-4a10-8efe-39099afc75da", "4", "promotion"),
]
ALLOWED = {"LLMProvider", "LLMGenerate", "LLMTextPreview", "LoadVideo"}

def sha(data):
    return hashlib.sha256(data).hexdigest()

def validated():
    result = []
    for prompt, node_id, label in CASES:
        h = json.load(urlopen(BASE + "/history/" + prompt))[prompt]
        graph = h["prompt"][2]
        if not h["status"]["completed"] or h["status"]["status_str"] != "success":
            raise ValueError("Incomplete qualification history")
        if any(n["class_type"] not in ALLOWED for n in graph.values()):
            raise ValueError("Unexpected graph classes")
        n = graph[node_id]
        if n["class_type"] != "LLMGenerate" or n["inputs"]["memory"] is not True:
            raise ValueError("Not a persistent qualification node")
        if not all(n["inputs"]["prompt"].startswith("Phase05 closure owned ") for n in graph.values()
                   if n["class_type"] == "LLMGenerate"):
            raise ValueError("Unowned qualification prompt")
        identity = n["inputs"]["sessions"]
        parts = identity.split(":")
        if len(parts) != 2 or any(len(p) != 32 or any(c not in "0123456789abcdef" for c in p) for p in parts):
            raise ValueError("Invalid exact session identity")
        result.append((prompt, label, identity, graph))
    return result

items = validated()
if len(sys.argv) > 1 and sys.argv[1] == "cleanup":
    audited = json.loads((E / "closure-session-audit.json").read_text())
    # Validate all exact identities against the earlier durable audit before any deletion.
    for prompt, label, identity, graph in items:
        if audited["sessions"][label]["identity_sha256"] != sha(identity.encode()):
            raise ValueError("Earlier audited identity mismatch")
        if audited["sessions"][label]["prompt_id"] != prompt:
            raise ValueError("Earlier audited prompt mismatch")
    results = []
    for prompt, label, identity, graph in items:
        body = json.dumps({"kind": "generate", "session": identity, "target": identity}).encode()
        response = urlopen(Request(BASE + "/llmclient/sessions/delete", data=body,
                                   headers={"Content-Type": "application/json"}))
        owner, session = identity.split(":")
        path = HOST / "user/llmclient/sessions/generate" / owner / (session + ".json")
        results.append({"label": label, "http": response.status, "identity_sha256": sha(identity.encode()),
                        "json_absent": not path.exists(), "normal_tombstone_present": path.with_suffix(".deleted").exists()})
    (E / "closure-session-cleanup.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
else:
    report = {"sessions": {}, "installed_repository_same_directory": os.path.samefile(
        ROOT, HOST / "custom_nodes/ComfyUI-LLMClient")}
    for prompt, label, identity, graph in items:
        owner, session = identity.split(":")
        path = HOST / "user/llmclient/sessions/generate" / owner / (session + ".json")
        raw = path.read_bytes()
        entry = json.loads(raw)
        messages = entry["messages"]
        images = [part for message in messages for part in message.get("content", [])
                  if isinstance(part, dict) and part.get("type") == "image_url"]
        report["sessions"][label] = {
            "prompt_id": prompt, "identity_sha256": sha(identity.encode()),
            "file_sha256": sha(raw), "file_bytes": len(raw), "messages": len(messages),
            "inline_images": len(images), "message_sha256": sha(json.dumps(messages, sort_keys=True).encode()),
            "user_prompts": [m["content"] for m in messages if m["role"] == "user" and isinstance(m["content"], str)],
        }
    target = E / "closure-session-audit.json"
    if target.exists():
        raise ValueError("Refusing to replace earlier ownership audit")
    target.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
