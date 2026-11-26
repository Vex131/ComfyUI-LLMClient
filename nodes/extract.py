import logging

from comfy_api.latest import io
from comfy_execution.graph_utils import ExecutionBlocker

from ..providers import extract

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
                    tooltip="json: key paths into a JSON object output. regex: one match per pattern.",
                ),
                io.String.Input(
                    "patterns",
                    multiline=True,
                    default="positive_prompt =\nnegative_prompt =",
                    tooltip="One 'label = pattern' per line; socket labels update as you type. "
                            "json mode: pattern = key path (empty = label; use dots for nesting, e.g. "
                            "sampler.name). regex mode: pattern = regex; named group (?P<value>...) or "
                            "group 1 is extracted; prefix (?s) for multiline matches. Lines starting with "
                            "# are ignored.",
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
            outputs=[io.String.Output("field_{}".format(i + 1), tooltip="Extracted value for pattern {}.".format(i + 1))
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
                    tooltip="Declare only needed fields: 'label : TYPE = path', up to three per type. "
                            "Slots 0-3 remain STRING, INT, FLOAT, BOOLEAN; slots 4-7 and 8-11 repeat those types. "
                            "Each type's declarations fill its slots in line order. Unconfigured outputs block connected branches. "
                            "JSON paths use dots and array indexes, e.g. generation.items[0].name; empty path uses label. "
                            "Complete JSON object only; input <= 1048576 UTF-8 bytes, patterns <= 8192 bytes. "
                            "Missing, null and wrong types fail. INT accepts exactly integral JSON numbers "
                            "within +/-9007199254740991; FLOAT must be finite.",
                ),
            ],
            outputs=[
                io.String.Output("string", tooltip="STRING declaration value."),
                io.Int.Output("int", tooltip="INT declaration value."),
                io.Float.Output("float", tooltip="FLOAT declaration value."),
                io.Boolean.Output("boolean", tooltip="BOOLEAN declaration value."),
            ] + [
                output("{}_{}".format(kind.lower(), slot + 1),
                       tooltip="{} declaration {} (unconfigured: blocks downstream).".format(kind, slot + 1))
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
