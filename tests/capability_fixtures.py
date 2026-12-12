"""Synthetic installed-host fixtures; never load diffusion weights or credentials."""

import json

ANSWER = {"positive": "A lighthouse", "steps": 30, "cfg": 4.5, "enabled": True}
SCHEMA = json.dumps({
    "type": "object", "properties": {
        "positive": {"type": "string", "minLength": 1},
        "steps": {"type": "integer", "minimum": 1, "maximum": 100},
        "cfg": {"type": "number", "minimum": 0, "maximum": 20},
        "enabled": {"type": "boolean"}},
    "required": ["positive", "steps", "cfg", "enabled"], "additionalProperties": False})


def register(nodes):
    import torch
    from comfy_api.latest import io

    class CapabilityImages(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(node_id="CapabilityImages",
                             inputs=[io.Int.Input("count", default=3, min=1, max=8)],
                             outputs=[io.Image.Output("images")])

        @classmethod
        def execute(cls, count):
            return io.NodeOutput(torch.stack([torch.full((20, 40, 3), i / max(1, count - 1))
                                              for i in range(count)]))

    class CapabilitySink(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(node_id="CapabilitySink", is_output_node=True,
                             inputs=[io.String.Input("text"), io.Int.Input("steps"),
                                     io.Float.Input("cfg"), io.Boolean.Input("enabled")],
                             outputs=[io.String.Output("result")])

        @classmethod
        def execute(cls, text, steps, cfg, enabled):
            assert type(text) is str and text == ANSWER["positive"]
            assert type(steps) is int and steps == ANSWER["steps"]
            assert type(cfg) is float and cfg == ANSWER["cfg"]
            assert type(enabled) is bool and enabled is ANSWER["enabled"]
            return io.NodeOutput(ui={"text": [json.dumps(ANSWER)]})

    class CapabilitySchema(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(node_id="CapabilitySchema", inputs=[],
                             outputs=[io.String.Output("schema")])

        @classmethod
        def execute(cls):
            return io.NodeOutput(SCHEMA)

    class GenerateRuntimeString(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(node_id="GenerateRuntimeString",
                             inputs=[io.Combo.Input("kind", options=["system", "prompt", "schema"],
                                                    default="prompt"),
                                     io.Int.Input("seed", default=1, min=0, max=2147483647)],
                             outputs=[io.String.Output("value")])

        @classmethod
        def execute(cls, kind, seed):
            sentinel = "GENERATE_RUNTIME_{}_{}".format(kind.upper(), seed)
            if kind == "schema":
                return io.NodeOutput(json.dumps({"type": "object", "description": sentinel}))
            if kind == "prompt":
                sentinel += " GENERATE_DRAFT_LARGE"
            return io.NodeOutput(sentinel)

    class CapabilityLegacySink(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(node_id="CapabilityLegacySink", is_output_node=True,
                             inputs=[io.String.Input("text")], outputs=[io.String.Output("result")])

        @classmethod
        def execute(cls, text):
            assert text == ANSWER["positive"]
            return io.NodeOutput(ui={"text": [text]})

    class SessionFixtureImage(io.ComfyNode):
        """Prompt-dependent deterministic pixels; not diffusion or a real dragon."""
        @classmethod
        def define_schema(cls):
            return io.Schema(node_id="SessionFixtureImage",
                             inputs=[io.String.Input("positive"), io.String.Input("negative")],
                             outputs=[io.Image.Output("image")])

        @classmethod
        def execute(cls, positive, negative):
            assert "dragon" in positive.lower() and negative
            image = torch.full((1, 64, 96, 3), 0.125)
            image[:, 16:48, 24:72, 1] = 0.75
            image[:, 8:24, 56:80, 0] = 0.875
            return io.NodeOutput(image)

    CapabilityImages.RELATIVE_PYTHON_MODULE = "tests.capability_fixtures"
    CapabilitySink.RELATIVE_PYTHON_MODULE = "tests.capability_fixtures"
    CapabilitySchema.RELATIVE_PYTHON_MODULE = "tests.capability_fixtures"
    GenerateRuntimeString.RELATIVE_PYTHON_MODULE = "tests.capability_fixtures"
    CapabilityLegacySink.RELATIVE_PYTHON_MODULE = "tests.capability_fixtures"
    SessionFixtureImage.RELATIVE_PYTHON_MODULE = "tests.capability_fixtures"
    nodes.NODE_CLASS_MAPPINGS.update(CapabilityImages=CapabilityImages, CapabilitySink=CapabilitySink,
                                     CapabilitySchema=CapabilitySchema, CapabilityLegacySink=CapabilityLegacySink,
                                     GenerateRuntimeString=GenerateRuntimeString,
                                     SessionFixtureImage=SessionFixtureImage)


def delta(body):
    """Return a fixture SSE delta only for explicit synthetic feature prompts."""
    messages = body["messages"]
    if "CAPABILITY_BATCH" not in json.dumps(messages):
        return None
    result_seen = any(m.get("role") == "tool" or str(m.get("content", "")).startswith("TOOL_RESULT(")
                      for m in messages)
    react = "Native tool-calling is not available" in str(messages[0].get("content", ""))
    if (body.get("tools") or react) and not result_seen and not body.get("response_format"):
        discovery = any(t["function"]["name"] == "execute_tool" for t in body.get("tools", []))
        # JSON protocol advertises schemas in its system guidance.
        discovery |= react and '"name":"execute_tool"' in str(messages[0].get("content", ""))
        name = "execute_tool" if discovery else "inspect_workflow"
        args = {"name": "inspect_workflow", "arguments": {}} if discovery else {}
        if react:
            return {"content": json.dumps({"tool": name, "args": args})}
        return {"tool_calls": [{"index": 0, "id": "capability-tool", "type": "function",
                                "function": {"name": name, "arguments": json.dumps(args)}}]}
    answer = json.dumps(ANSWER)
    structured = ("The following JSON Schema applies only" in str(messages[0].get("content", ""))
                  or "Your final answer must be a single valid JSON value" in str(messages[0].get("content", "")))
    return {"content": json.dumps({"final": ANSWER if structured else answer}) if react else answer}
