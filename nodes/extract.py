import logging

from comfy_api.latest import io
from comfy_execution.graph_utils import ExecutionBlocker

from ..services import extract

DIRECT_FIELDS = 12
LLMExtractedFieldsType = io.Custom("LLM_EXTRACTED_FIELDS")


class LLMPatternExtract(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LLMPatternExtract",
            display_name="LLM Pattern Extract",
            category="LLM Client",
            description=(
                "Turn an LLM response into separate text outputs.\n\n"
                "1. Connect the LLM response to text_input, or paste it into text.\n"
                "2. Choose json for JSON fields, or regex to search ordinary text.\n"
                "3. Add one line per output: positive = reads the JSON key positive; "
                "positive = prompts.positive reads a nested key. The left side names the output.\n"
                "4. Connect the resulting outputs to text inputs. Add more lines for more stages or models; "
                "there is no fixed field-count limit.\n\n"
                "JSON example: {\"positive\":\"a cat\",\"negative\":\"blurry\"}\n"
                "Patterns:\npositive =\nnegative =\n\n"
                "Regex example: steps = Steps:\\s*(\\d+) extracts 30 from Steps: 30, as text.\n"
                "All outputs are text, even numbers. Use LLM Typed Pattern Extract for actual numbers and booleans."
            ),
            inputs=[
                io.String.Input("text", multiline=True, default="",
                                tooltip="Paste the LLM response here, or connect it to text_input. A connected text_input always overrides this box."),
                io.String.Input("text_input", optional=True, force_input=True,
                                tooltip="Connect the LLM's text output here. This connection overrides the text box, even if the connected text is empty."),
                io.Combo.Input(
                    "mode",
                    options=["json", "regex"],
                    default="json",
                    tooltip="json: read keys from a JSON object, such as positive or generation.steps. regex: search ordinary text using a regular expression. Both modes return text, not typed numbers.",
                ),
                io.String.Input(
                    "patterns",
                    multiline=True,
                    default="positive_prompt =\nnegative_prompt =",
                    tooltip="Write one output per line. JSON: positive = reads the positive key; no need to repeat its name. steps = generation.steps reads a nested key and names the output steps. Regex: steps = Steps:\\s*(\\d+) returns the captured digits as text. A named group called value takes priority, otherwise the first group or whole match is used; add (?s) for multiline matches. Add as many fields as needed. Blank lines and # comments are ignored.",
                ),
                io.Combo.Input(
                    "on_missing",
                    options=["continue", "block"],
                    default="continue",
                    optional=True,
                    tooltip="continue: return an empty string for each missing or empty field; other outputs still run. block: skip every connected output branch if any field is missing or empty. Invalid JSON follows this policy; an invalid regex still raises an error.",
                ),
            ],
            outputs=[io.String.Output("field_{}".format(i + 1), tooltip="Text extracted by configured pattern {}. Blank lines and comments do not count; the socket label follows the pattern's label.".format(i + 1))
                     for i in range(DIRECT_FIELDS)] + [
                         LLMExtractedFieldsType.Output("fields", tooltip="Internal bundle for additional text fields. The editor connects this automatically when you queue extended outputs.")],
        )

    @classmethod
    def execute(cls, text, mode, patterns, on_missing="continue", text_input=None) -> io.NodeOutput:
        if text_input is not None:
            text = text_input
        pairs = extract.parse_patterns(patterns)
        if not pairs:
            raise ValueError("Set at least one 'label = pattern' line in the patterns field.")
        try:
            values = extract.extract_all(text, mode, pairs)
        except extract.ExtractError as exc:
            if mode != "json":
                raise ValueError(str(exc)) from exc
            logging.warning("LLM Pattern Extract: %s", exc)
            values = [""] * len(pairs)
        missing = [label for (label, _), value in zip(pairs, values) if not value.strip()]
        if missing:
            logging.warning("LLM Pattern Extract: no value for %s (%s).",
                            ", ".join(missing), on_missing)
            if on_missing == "block":
                return io.NodeOutput(*([ExecutionBlocker(None)] * (DIRECT_FIELDS + 1)))
        fields = extract.ExtractedFields(tuple(values))
        direct = values[:DIRECT_FIELDS] + [""] * max(0, DIRECT_FIELDS - len(values))
        return io.NodeOutput(*direct, fields)


class LLMTypedPatternExtract(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LLMTypedPatternExtract",
            display_name="LLM Typed Pattern Extract",
            category="LLM Client",
            description=(
                "Turn a complete JSON response into text, integer, decimal and boolean outputs.\n\n"
                "1. Connect the LLM response to text_input, or paste JSON into text. "
                "Use a JSON object without Markdown fences or extra prose.\n"
                "2. Write one field per line: label : TYPE = JSON path. "
                "Leave the path blank when the JSON key matches the label.\n"
                "3. Connect outputs to matching input types. Add more declarations for additional models or stages; "
                "there is no fixed field-count or per-type limit.\n\n"
                "Examples:\npositive : STRING =\nseed : INT =\nsteps : INT = hires.steps\n"
                "denoise : FLOAT = hires.denoise\nenabled : BOOLEAN = hires.enabled\n\n"
                "STRING means text; INT means a whole number, including large seeds; "
                "FLOAT means a number such as 0.5; BOOLEAN means true or false. "
                "JSON numbers and booleans must not be quoted. Nested paths can include array indexes: stages[1].steps.\n"
                "Output sockets appear top to bottom in declaration order, and wires follow their sockets when lines move. "
                "Each type's sockets carry that type's declarations in line order, so reordering lines changes which "
                "value reaches a connection. Keep existing declarations in order and append new ones to preserve "
                "saved connections.\n"
                "on_missing controls missing keys, never invents zero/false settings, and does not suppress invalid JSON or type errors."
            ),
            inputs=[
                io.String.Input("text", multiline=True, default="",
                                tooltip="Paste one complete JSON object here, without ``` fences or extra prose. A connected text_input overrides this box."),
                io.String.Input("text_input", optional=True, force_input=True,
                                tooltip="Connect the LLM's JSON text here. This connection overrides the text box, even if the connected text is empty."),
                io.Combo.Input("mode", options=["json"], default="json",
                               tooltip="This node reads JSON only. Use LLM Pattern Extract if you need regex searches in ordinary text."),
                io.String.Input(
                    "patterns", multiline=True,
                    default="positive : STRING =\nnegative : STRING =\nseed : INT =\nsteps : INT =\nwidth : INT =\nheight : INT =\ncfg : FLOAT =\nsampler : STRING =\nscheduler : STRING =\ndenoise : FLOAT =",
                    tooltip="Write one output per line: label : TYPE = path. Example: seed : INT = reads the seed key without repeating its name. steps : INT = hires.steps reads a nested key. Types: STRING = text, INT = whole number, FLOAT = decimal number, BOOLEAN = true/false. Paths can include array indexes, such as stages[1].steps. Labels must be unique; types must be uppercase. Blank lines and # comments are ignored. Add more fields as needed; sockets appear in declaration order and each type's sockets follow that type's line order. JSON values must match their type: use 30, not \"30\", for INT.",
                ),
                io.Combo.Input(
                    "on_missing", options=["block", "continue"], default="block", optional=True,
                    tooltip="block: skip all output branches if a declared field is missing. "
                            "continue: skip only missing fields' branches and return the valid fields. "
                            "No zero/false defaults are invented. Invalid JSON, nulls and wrong types still fail.",
                ),
            ],
            outputs=[
                io.String.Output("string", tooltip="Value from the first STRING declaration, as text. Blocks its connected branch if not configured."),
                io.Int.Output("int", tooltip="Value from the first INT declaration, as a whole number. Blocks its connected branch if not configured."),
                io.Float.Output("float", tooltip="Value from the first FLOAT declaration, as a finite number. Blocks its connected branch if not configured."),
                io.Boolean.Output("boolean", tooltip="Value from the first BOOLEAN declaration, as true or false. Blocks its connected branch if not configured."),
            ] + [
                output("{}_{}".format(kind.lower(), slot + 1),
                       tooltip="Value from {} declaration {}, in declaration order for this type. Blocks its connected branch if not configured.".format(kind, slot + 1))
                for slot in range(1, extract.TYPED_DIRECT_SLOTS_PER_TYPE)
                for kind, output in zip(extract.TYPED_TYPES,
                                        (io.String.Output, io.Int.Output, io.Float.Output, io.Boolean.Output))
            ] + [LLMExtractedFieldsType.Output("fields", tooltip="Internal bundle for additional typed fields. The editor connects this automatically when you queue extended outputs.")],
        )

    @classmethod
    def execute(cls, text, mode, patterns, text_input=None, on_missing="block") -> io.NodeOutput:
        try:
            declarations = extract.parse_typed_patterns(patterns)
            values = extract.extract_typed(text_input if text_input is not None else text, mode, declarations,
                                           on_missing=on_missing)
        except extract.ExtractError as exc:
            raise ValueError(str(exc)) from exc
        direct_count = len(extract.TYPED_TYPES) * extract.TYPED_DIRECT_SLOTS_PER_TYPE
        return io.NodeOutput(*(ExecutionBlocker(None) if value is extract.TYPED_UNUSED else value
                               for value in values[:direct_count]),
                             extract.ExtractedFields(tuple(values), typed=True))


class LLMExtractOutput(io.ComfyNode):
    """Internal prompt-only adapter; the editor adds these for extended sockets."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LLMExtractOutput",
            category="LLM Client/internal",
            is_dev_only=True,
            description="Internal adapter generated automatically when a pattern extract node has extended outputs. You do not need to add it manually in the editor.",
            inputs=[LLMExtractedFieldsType.Input("fields", tooltip="Connect an extraction node's internal fields bundle; it contains the already-parsed field values."),
                    io.Int.Input("index", default=0, min=0, tooltip="Zero-based field index. Normal extraction uses declaration order; typed extraction interleaves STRING, INT, FLOAT and BOOLEAN occurrences.")],
            outputs=[
                io.String.Output("string", tooltip="The selected field when it is STRING. Other types and unconfigured fields block this branch."),
                io.Int.Output("int", tooltip="The selected field when it is INT, preserving large seeds exactly. Other types and unconfigured fields block this branch."),
                io.Float.Output("float", tooltip="The selected field when it is FLOAT. Other types and unconfigured fields block this branch."),
                io.Boolean.Output("boolean", tooltip="The selected field when it is BOOLEAN. Other types and unconfigured fields block this branch."),
            ],
        )

    @classmethod
    def execute(cls, fields, index) -> io.NodeOutput:
        if not isinstance(fields, extract.ExtractedFields):
            raise ValueError("Expected extracted fields from a pattern extract node.")
        kind, value = fields.select(index)
        return io.NodeOutput(*(value if output_kind == kind and value is not extract.TYPED_UNUSED
                               else ExecutionBlocker(None) for output_kind in extract.TYPED_TYPES))
