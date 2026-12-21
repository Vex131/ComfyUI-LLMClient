"""Bounded UI preview with an unchanged downstream string."""
import re

from comfy_api.latest import io

UI_LIMIT = 1024 * 1024
CHUNK_SIZE = 65536


def preview_data(text):
    parts = []
    remaining = UI_LIMIT
    byte_count = 0
    # Bounded chunks avoid a second full-size allocation for very large strings.
    for start in range(0, len(text), CHUNK_SIZE):
        chunk = text[start:start + CHUNK_SIZE]
        # Replace unpaired surrogates with U+FFFD for valid JSON/UTF-8 delivery.
        safe = re.sub(r"[\ud800-\udfff]", "\ufffd", chunk) if not chunk.isascii() else chunk
        encoded = safe.encode("utf-8")
        byte_count += len(encoded)
        if remaining:
            prefix = encoded[:remaining].decode("utf-8", "ignore")
            parts.append(prefix)
            remaining -= len(prefix.encode("utf-8"))
            # Once a codepoint does not fit, the prefix must not resume later.
            if len(encoded) > len(prefix.encode("utf-8")):
                remaining = 0
    return {
        "text": "".join(parts),
        "codepoints": len(text),
        "lines": text.count("\n") + 1 if text else 0,
        "bytes": byte_count,
        "truncated": byte_count > UI_LIMIT,
    }


class LLMTextPreview(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LLMTextPreview", display_name="LLM Text Preview",
            category="LLM Client", inputs=[io.String.Input("text", force_input=True,
                                                          tooltip="Text to display in this node for reading or copying. The preview does not send it to an LLM provider.")],
            outputs=[io.String.Output("text", tooltip="The complete input text, unchanged, even if the visible preview is shortened.")], is_output_node=True,
        )

    @classmethod
    def execute(cls, text):
        return io.NodeOutput(text, ui={"llm_text_preview": [preview_data(text)]})
