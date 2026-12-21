import logging

from comfy_api.latest import io
from comfy_execution.graph_utils import ExecutionBlocker

from ..services import extract

MAX_FIELDS = 12


class LLMPatternExtract(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LLMPatternExtract",
            display_name="LLM Pattern Extract",
            category="LLM Client",
            inputs=[
                io.String.Input("text", multiline=True, default="",
                                tooltip="Text to parse when text_input is not connected."),
                io.String.Input("text_input", optional=True, force_input=True,
                                tooltip="Optional connected text to parse; overrides the text box."),
                io.Combo.Input(
                    "mode",
                    options=["json", "regex"],
                    default="json",
                    tooltip="How to find values: json reads fields from a JSON object using paths such as sampler.name; regex finds the first match for each regular expression. Outputs are text in both modes.",
                ),
                io.String.Input(
                    "patterns",
                    multiline=True,
                    default="positive_prompt =\nnegative_prompt =",
                    tooltip="One output per line, written as label = pattern; for example, name = sampler.name in json mode. An empty JSON path uses the label as the key. In regex mode, extracts the named value group, otherwise group 1 or the full match; add (?s) to match across lines. Up to 12 outputs; lines starting with # are comments.",
                ),
                io.Combo.Input(
                    "on_missing",
                    options=["continue", "block"],
                    default="continue",
                    optional=True,
                    tooltip="continue: return empty strings for missing values. block: skip downstream "
                            "nodes if any configured value is missing or empty.",
                ),
            ],
            outputs=[io.String.Output("field_{}".format(i + 1), tooltip="Text extracted by configured pattern {}. Blank lines and comments do not count; the socket label follows the pattern's label.".format(i + 1))
                     for i in range(MAX_FIELDS)],
        )

    @classmethod
    def execute(cls, text, mode, patterns, on_missing="continue", text_input=None) -> io.NodeOutput:
        if text_input is not None:
            text = text_input
        pairs = extract.parse_patterns(patterns)
        if not pairs:
            raise ValueError("Set at least one 'label = pattern' line in the patterns field.")
        if len(pairs) > MAX_FIELDS:
            raise ValueError("At most {} patterns are supported, got {}.".format(MAX_FIELDS, len(pairs)))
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
                return io.NodeOutput(*([ExecutionBlocker(None)] * MAX_FIELDS))
        values += [""] * (MAX_FIELDS - len(values))
        return io.NodeOutput(*values)


class LLMTypedPatternExtract(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LLMTypedPatternExtract",
            display_name="LLM Typed Pattern Extract",
            category="LLM Client",
            inputs=[
                io.String.Input("text", multiline=True, default="",
                                tooltip="Text to parse when text_input is not connected."),
                io.String.Input("text_input", optional=True, force_input=True,
                                tooltip="Optional connected text; overrides the text box."),
                io.Combo.Input("mode", options=["json"], default="json",
                               tooltip="Typed extraction supports JSON only; use LLM Pattern Extract for regex."),
                io.String.Input(
                    "patterns", multiline=True,
                    default="text : STRING = text\ncount : INT = count\nvalue : FLOAT = value\nflag : BOOLEAN = flag",
                    tooltip="Declare each output as label : TYPE = JSON path; for example, count : INT = result.count. Types are STRING, INT, FLOAT and BOOLEAN, with up to three outputs per type, filled in declaration order. Paths support dots and array indexes; an empty path uses the label. Values must exist, be non-null and match the declared type. Unconfigured outputs block their connected branches.",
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
                for slot in range(1, extract.TYPED_SLOTS_PER_TYPE)
                for kind, output in zip(extract.TYPED_TYPES,
                                        (io.String.Output, io.Int.Output, io.Float.Output, io.Boolean.Output))
            ],
        )

    @classmethod
    def execute(cls, text, mode, patterns, text_input=None) -> io.NodeOutput:
        try:
            declarations = extract.parse_typed_patterns(patterns)
            values = extract.extract_typed(text_input if text_input is not None else text, mode, declarations)
        except extract.ExtractError as exc:
            raise ValueError(str(exc)) from exc
        return io.NodeOutput(*(ExecutionBlocker(None) if value is extract.TYPED_UNUSED else value
                               for value in values))
