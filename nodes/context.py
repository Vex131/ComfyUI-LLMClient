from comfy_api.latest import io

LLMContextManagementType = io.Custom("LLM_CONTEXT_MANAGEMENT")


class LLMContextManagement(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LLMContextManagement", display_name="LLM Context Management",
            category="LLM Client",
            inputs=[
                io.Int.Input("max_context", default=-1, min=-1, max=10000000),
                io.Boolean.Input("auto_compaction", default=False),
                io.String.Input("buffer", default="15%",
                                tooltip="Below 100 means percent, optionally with %; above 100 means tokens."),
                io.Int.Input("keep_recent_tokens", default=2048, min=0, max=1000000),
                io.Boolean.Input("include_workflow_context", default=False),
            ],
            outputs=[LLMContextManagementType.Output("context_management")],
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
