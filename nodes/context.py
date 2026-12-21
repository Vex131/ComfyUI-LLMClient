from comfy_api.latest import io

LLMContextManagementType = io.Custom("LLM_CONTEXT_MANAGEMENT")


class LLMContextManagement(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LLMContextManagement", display_name="LLM Context Management",
            category="LLM Client",
            inputs=[
                io.Int.Input("max_context", default=-1, min=-1, max=10000000,
                             tooltip="Maximum total context in tokens, including input and output. -1 uses the detected serving limit. A positive value sets the request's target limit; it cannot raise a known server limit."),
                io.Boolean.Input("include_workflow_context", default=False,
                                 tooltip="Include a sanitized description of the current ComfyUI workflow in requests to the provider. OFF keeps workflow context out of the request."),
                io.Boolean.Input("auto_compaction", default=False,
                                 tooltip="When conversation history approaches the context limit, summarize older messages to make room. May make extra model requests and lose older detail; recent history is kept where possible."),
                io.String.Input("buffer", default="15%",
                                tooltip="Context headroom for automatic compaction. Use a percentage such as 15% or a whole token count above 100, such as 2048. Bare values below 100 mean percent; 0 and exactly 100 are invalid."),
                io.Int.Input("keep_recent_tokens", default=2048, min=0, max=1000000,
                             tooltip="Target number of recent conversation tokens to keep unsummarized during automatic compaction. Older history is summarized first; 0 requests no recent-token reserve."),
            ],
            outputs=[LLMContextManagementType.Output("context_management",
                                                     tooltip="Connect to LLM Generate to apply these context and conversation-compaction settings.")],
        )

    @classmethod
    def execute(cls, max_context=-1, auto_compaction=False, buffer="15%", keep_recent_tokens=2048,
                include_workflow_context=False):
        return io.NodeOutput({"max_context": max_context, "auto_compaction": auto_compaction, "buffer": buffer,
                              "keep_recent_tokens": keep_recent_tokens,
                              "include_workflow_context": include_workflow_context})

    @classmethod
    def fingerprint_inputs(cls, include_workflow_context=False, **kwargs):
        return float("nan") if include_workflow_context is True else False
