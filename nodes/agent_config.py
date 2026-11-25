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
                io.String.Input(
                    "system_prompt",
                    multiline=True,
                    default="",
                    tooltip="The agent's purpose and rules. Empty = built-in generic agent instructions. "
                            "Write any task here: prompt authoring, code, summarization, research, ...",
                ),
                io.Combo.Input(
                    "output_format",
                    options=["text", "json"],
                    default="text",
                    tooltip="json forces a single JSON object final answer; feed it to LLM Pattern Extract",
                ),
                io.String.Input(
                    "json_hint",
                    default="",
                    tooltip="When output_format=json: comma-separated keys, e.g. "
                            "positive, negative, seed, steps, cfg, sampler, scheduler",
                ),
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
                io.Boolean.Input("include_workflow_context", default=False, optional=True, advanced=True,
                                 tooltip="Include sanitized execution context sent to the provider."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
            outputs=[LLMAgentConfigType.Output("agent_config", tooltip="Connect these instructions and tool settings to LLM Agent.")],
        )

    @classmethod
    def execute(cls, system_prompt, output_format, json_hint, assets_tool, web_tool, tool_mode,
                 max_iterations, rag_config=None, allow_local_web=False, workflow_tool=None,
                 workflow_context=None, target_model="", inspect_workflow_tool=None,
                 include_workflow_context=None, tool_registration="dynamic") -> io.NodeOutput:
        from ..providers import workflow_context as wc
        legacy = wc.legacy_settings_for(getattr(cls, "hidden", None))
        if workflow_tool is None:
            workflow_tool = legacy.get("workflow_tool", False)
        if workflow_context is None:
            workflow_context = legacy.get("workflow_context", "disabled")
        return io.NodeOutput(
            {
                "system_prompt": system_prompt,
                "output_format": output_format,
                "json_hint": json_hint,
                "assets_tool": assets_tool,
                "web_tool": web_tool,
                "tool_registration": tool_registration if tool_registration in ("dynamic", "static", "discovery") else "dynamic",
                "tool_mode": tool_mode,
                "max_iterations": max_iterations,
                "rag_config": rag_config,
                "allow_local_web": allow_local_web,
                "inspect_workflow_tool": wc.tool_enabled({"inspect_workflow_tool": inspect_workflow_tool}
                                                         if inspect_workflow_tool is not None else {"workflow_tool": workflow_tool}),
                "include_workflow_context": wc.include_context(include_workflow_context, workflow_context),
            }
        )

    @classmethod
    def fingerprint_inputs(cls, workflow_tool=None, workflow_context=None,
                           inspect_workflow_tool=None, include_workflow_context=None, **kwargs):
        from ..providers import workflow_context as wc
        # Fingerprinting receives no dynamic prompt, so absent canonical inputs
        # may hide legacy opt-ins that the host filtered out.
        if ((inspect_workflow_tool is None and workflow_tool is None) or
                (include_workflow_context is None and workflow_context is None)):
            return float("nan")
        tool = wc.tool_enabled({"inspect_workflow_tool": inspect_workflow_tool}
                               if inspect_workflow_tool is not None else {"workflow_tool": workflow_tool})
        return wc.cache_fingerprint(False, wc.include_context(include_workflow_context, workflow_context), tool)
