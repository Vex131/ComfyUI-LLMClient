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
                    tooltip="search_local_models / list_local_models / get_model_details: installed checkpoints, LoRA, embeddings "
                            "with embedded metadata (description cards, trigger words) and sidecar card files",
                ),
                io.Boolean.Input(
                    "inspect_workflow_tool", default=False,
                    optional=True, tooltip="Allow read-only, sanitized workflow inspection. Results are sent to the selected LLM provider.",
                ),
                io.Boolean.Input(
                    "web_tool",
                    default=True,
                    tooltip="web_search / web_fetch: look up model cards, trigger words or docs online",
                ),
                io.Boolean.Input("allow_local_web", display_name="allow local network access",
                                 default=False, optional=True,
                                 tooltip="Allow web_fetch to access this computer and private networks. "
                                          "Enable only for trusted workflows and networks."),
                io.Combo.Input(
                    "tool_registration",
                    options=["dynamic", "static", "discovery"],
                    default="dynamic",
                    optional=True,
                    advanced=True,
                    tooltip="Dynamic: Advertise enabled and available tools only. Changing available tools may "
                            "invalidate the conversation's cached prefix.\n"
                            "Static: Advertise a stable catalog of tools. Current execution permissions are enforced "
                            "separately to improve prefix stability during tool switching.\n"
                            "Discovery: Advertise permanent discovery and execution tools. Discover regular tools "
                            "on demand, reducing initial schema size at the cost of possible additional model calls. "
                            "No guaranteed KV reuse.",
                ),
                io.Combo.Input(
                    "tool_mode",
                    options=["auto", "native", "json"],
                    default="auto",
                    advanced=True,
                    tooltip="auto = native tool-calls, fall back to a JSON text protocol if the server rejects "
                            "tools. native = require tool-calling support (llama.cpp --jinja, "
                            "vLLM --enable-auto-tool-choice). json = text protocol only.",
                ),
                io.Int.Input("max_iterations", default=18, min=1, max=64, advanced=True,
                             tooltip="Maximum model/tool rounds per agent run before requesting a final answer."),
                LLMRagConfigType.Input("rag_config", optional=True,
                                      tooltip="Optional file search: retrieved passages and source IDs are sent to the generation provider. Without this config, full extracted file text and source IDs are sent directly."),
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
