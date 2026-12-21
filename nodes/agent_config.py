from comfy_api.latest import io

from .rag import LLMRagConfigType

LLMAgentConfigType = io.Custom("LLM_AGENT_CONFIG")


class LLMAgentConfig(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LLMAgentConfig",
            display_name="LLM Agent Config",
            category="LLM Client",
            inputs=[
                io.Boolean.Input(
                    "assets_tool",
                    default=True,
                    tooltip="Let the agent find installed checkpoints, LoRAs and embeddings and read their metadata, descriptions and trigger words. Returned details are sent to the selected LLM provider; model weights are not uploaded.",
                ),
                io.Boolean.Input(
                    "inspect_workflow_tool", default=False,
                    optional=True, tooltip="Let the agent inspect a sanitized description of the current ComfyUI workflow. Read-only: it cannot edit the workflow. Inspection results are sent to the selected LLM provider.",
                ),
                io.Boolean.Input(
                    "web_tool",
                    default=True,
                    tooltip="Let the agent search the web and read web pages, such as model cards and documentation. Search queries go to the search service; retrieved content is sent to the selected LLM provider.",
                ),
                io.Boolean.Input("allow_local_web", display_name="allow local network access",
                                 default=False, optional=True,
                                  tooltip="Allow the agent's web reader to access this computer and private-network addresses. OFF restricts it to public addresses. Only relevant when web_tool is ON; enable only for trusted workflows and networks."),
                io.Combo.Input(
                    "tool_registration",
                    options=["dynamic", "static", "discovery"],
                    default="dynamic",
                    optional=True,
                    advanced=True,
                    tooltip="dynamic lists only tools currently enabled and available. static keeps a stable tool list to reduce request changes, but disabled tools still cannot run. discovery lets the model look up tools as needed, reducing the initial tool list but possibly adding model calls. No mode guarantees provider cache reuse.",
                ),
                io.Combo.Input(
                    "tool_mode",
                    options=["auto", "native", "json"],
                    default="auto",
                    advanced=True,
                    tooltip="How the model requests tools: auto tries the provider's native tool calling and falls back to JSON text if rejected. native requires native tool support. json uses tool instructions and JSON text instead. The model and server must support the chosen approach.",
                ),
                io.Int.Input("max_iterations", default=18, min=1, max=64, advanced=True,
                             tooltip="Maximum agent rounds for choosing tools and processing their results before requesting a final answer. Higher values allow longer investigations but may increase time and provider cost."),
                LLMRagConfigType.Input("rag_config", optional=True,
                                      tooltip="Connect LLM RAG Config to let the agent search attached files and send retrieved passages with source IDs to the provider. Without it, Generate sends the full extracted file text and source IDs."),
            ],
            outputs=[LLMAgentConfigType.Output("agent_config", tooltip="Connect tool settings to LLM Generate.")],
        )

    @classmethod
    def execute(cls, assets_tool=True, web_tool=True, tool_mode="auto", max_iterations=18,
                rag_config=None, allow_local_web=False, inspect_workflow_tool=False,
                tool_registration="dynamic") -> io.NodeOutput:
        return io.NodeOutput(
            {
                "assets_tool": assets_tool,
                "web_tool": web_tool,
                "tool_registration": tool_registration if tool_registration in ("dynamic", "static", "discovery") else "dynamic",
                "tool_mode": tool_mode,
                "max_iterations": max_iterations,
                "rag_config": rag_config,
                "allow_local_web": allow_local_web,
                "inspect_workflow_tool": inspect_workflow_tool is True,
            }
        )

    @classmethod
    def fingerprint_inputs(cls, inspect_workflow_tool=False, **kwargs):
        return float("nan") if inspect_workflow_tool is True else False
