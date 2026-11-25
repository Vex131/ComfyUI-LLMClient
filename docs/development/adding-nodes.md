# Adding a node

Node classes are explicitly listed in `nodes/registry.py`; adding a file alone
does not register it. Keep node implementations in their own modules and add
only the new class to the registry. Avoid unrelated edits to existing node
input/output names or IDs, which can break saved workflows.

Minimal ComfyUI V3 example (`nodes/example_text.py`):

```python
from comfy_api.latest import io


class ExampleText(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ExampleText",
            display_name="Example Text",
            category="LLM Client",
            inputs=[io.String.Input("text", default="")],
            outputs=[io.String.Output("text")],
        )

    @classmethod
    def execute(cls, text):
        return io.NodeOutput(text)
```

Register it explicitly in `nodes/registry.py` by importing it and appending
the class after the existing `NODE_CLASSES` tuple:

```python
from .example_text import ExampleText

NODE_CLASSES = NODE_CLASSES + (ExampleText,)
```

This retains every existing registration and order; there is no separate
class/display-name mapping. The public node ID is `define_schema().node_id`,
so keep it stable after release. This example performs no filesystem
operation.

Run a focused import/schema check in the ComfyUI Python environment and add
coverage for registration and execution. Do not add demo nodes to the
production registry.
