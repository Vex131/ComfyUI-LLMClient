"""Unified direct and tool-enabled LLM generation node."""
from comfy_api.latest import io

from ..core import context, memory, stats, execution_events
from ..core.workflow import context as wc
from ..core.generation import agent, direct, preparation
from ..services import structured_output
from .agent_config import LLMAgentConfigType
from .config import LLMModelConfigType
from .context import LLMContextManagementType
from .provider import LLMProviderType
from .rag import LLMDocumentsType


class LLMGenerate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LLMGenerate", display_name="LLM Generate", category="LLM Client",
            inputs=[
                LLMProviderType.Input("model"),
                LLMModelConfigType.Input("model_config", optional=True),
                LLMAgentConfigType.Input("agent_config", optional=True),
                LLMContextManagementType.Input("context_management", optional=True),
                io.String.Input("system_prompt", multiline=True, default="", socketless=True),
                io.String.Input("prompt", multiline=True, default="", socketless=True),
                io.Image.Input("image", optional=True),
                LLMDocumentsType.Input("files", optional=True),
                io.String.Input("system_prompt_input", display_name="system_prompt", optional=True, force_input=True,
                                tooltip="Connected system prompt overrides the local editor."),
                io.String.Input("prompt_input", display_name="prompt", optional=True, force_input=True,
                                tooltip="Connected prompt overrides the local editor."),
                io.String.Input("reasoning_effort", default="default",
                                tooltip="Default leaves reasoning effort to the provider; custom provider values are accepted."),
                io.Int.Input("seed", default=-1, min=-1, max=2147483647,
                             control_after_generate=True, advanced=True),
                io.Boolean.Input("image_labels", default=True,
                                 tooltip="Label images in multi-image batches as Image 1, Image 2, etc."),
                io.Combo.Input("output_format", options=["text", "json"], default="text"),
                io.String.Input("json_schema", multiline=True, default=""),
                io.Combo.Input("json_enforcement", options=["auto", "native", "local"], default="auto"),
                io.Int.Input("json_retries", default=1, min=0, max=3),
                io.Boolean.Input("memory", default=False),
                io.String.Input("sessions", default="", advanced=True),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt, io.Hidden.dynprompt, io.Hidden.extra_pnginfo],
            outputs=[io.String.Output("output"), io.String.Output("reasoning"),
                     io.String.Output("session"), io.String.Output("stats")],
        )

    @classmethod
    @execution_events.tracked
    async def execute(cls, model, model_config=None, context_management=None, agent_config=None,
                      system_prompt="", prompt="", image=None, files=None, output_format="text",
                      json_schema="", json_enforcement="auto", json_retries=1,
                      seed=-1, memory=False, sessions="", reasoning_effort="default", image_labels=True,
                      system_prompt_input=None, prompt_input=None):
        if system_prompt_input is not None:
            system_prompt = system_prompt_input
        if prompt_input is not None:
            prompt = prompt_input
        if agent_config is not None and not isinstance(agent_config, dict):
            raise ValueError("Invalid LLM Agent Config.")
        sampling, management = preparation.settings(model_config, context_management)
        schema = structured_output.settings(output_format, json_schema, json_enforcement, json_retries)
        reasoning = (reasoning_effort or "").strip() or "default"
        sampling["reasoning_effort"] = reasoning
        sampling["image_labels"] = image_labels
        run_stats = stats.RunStats(sampling["max_context"], context.model_scope(model, reasoning))
        sig = preparation.signature(model, sampling, management, agent_config, system_prompt,
                                    output_format, json_schema, json_enforcement, json_retries)
        hidden = getattr(cls, "hidden", None)

        async def run(entry):
            preparation.invalidate_incompatible(entry, sig)
            if agent_config is None:
                result = await direct.run(
                    model, system_prompt, prompt, image, sampling, sampling.get("vision", "auto"),
                    reasoning, seed, entry, management, run_stats,
                    management.get("include_workflow_context", False), files=files, schema=schema,
                    json_enforcement=json_enforcement, json_retries=json_retries, hidden=hidden)
            else:
                cfg = dict(agent_config)
                cfg.update(system_prompt=system_prompt, output_format=output_format, json_schema=json_schema,
                           json_enforcement=json_enforcement, json_retries=json_retries,
                           include_workflow_context=management.get("include_workflow_context", False))
                result = await agent.run(
                    model, prompt, cfg, sampling, reasoning, seed, image,
                    sampling.get("vision", "auto"), entry, files, management, run_stats, hidden=hidden)
            if entry is not None:
                entry["generate_signature"] = sig
            return result

        if memory:
            async with memory_module_conversation(sessions) as entry:
                return await run(entry)
        return await run(None)

    @classmethod
    async def fingerprint_inputs(cls, memory=False, seed=-1, files=None, agent_config=None,
                                 context_management=None, **kwargs):
        fingerprint = await preparation.fingerprint_files(memory, seed, files, agent_config)
        if context_management is not None and not isinstance(context_management, dict):
            return float("nan")
        return wc.cache_fingerprint(fingerprint,
                                    (context_management or {}).get("include_workflow_context", False),
                                    bool((agent_config or {}).get("inspect_workflow_tool", False))
                                    if isinstance(agent_config, dict) else False)


def memory_module_conversation(sessions):
    return memory.conversation("generate", sessions)
