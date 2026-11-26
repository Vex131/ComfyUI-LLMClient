import base64
import asyncio
from io import BytesIO

import aiohttp
import comfy.model_management
from comfy_api.latest import ComfyAPISync, io
from PIL import Image

from .. import config
from ..providers import client, context, stats
from ..providers import memory as conversation_memory
from ..providers import workflow_context as wc
from . import assets
from .config import LLMModelConfigType
from .context import LLMContextManagementType
from .provider import LLMProviderType
from .rag import LLMDocumentsType
from ..services import documents


def _image_data_url(image) -> str:
    array = (image.cpu().numpy() * 255.0).clip(0, 255).astype("uint8")
    buffer = BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


class LLMChat(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LLMChat",
            display_name="LLM Chat",
            category="LLM Client",
            inputs=[
                LLMProviderType.Input("model", tooltip="Provider and model selected by LLM Provider."),
                LLMModelConfigType.Input("model_config", optional=True, tooltip="Unconnected = provider defaults"),
                io.String.Input("system_prompt", multiline=True, default="", optional=True,
                                tooltip="Optional instructions that set the model's role and behavior."),
                io.String.Input("prompt", multiline=True, default="", tooltip="Message to send to the model."),
                LLMContextManagementType.Input("context_management", optional=True),
                io.Image.Input("image", optional=True, tooltip="Optional image for a vision model; only the first image in a batch is used."),
                LLMDocumentsType.Input("files", optional=True, tooltip="Full extracted text and source IDs are sent to the generation provider as untrusted reference data."),
                io.Combo.Input(
                    "vision",
                    options=["auto", "enabled", "disable"],
                    default="auto",
                    advanced=True,
                    tooltip="auto checks known capabilities; enabled forces image input; disable rejects connected images.",
                ),
                io.String.Input(
                    "reasoning_effort",
                    default="medium",
                    advanced=True,
                    tooltip="Reasoning effort; blank defaults to medium. Use a level supported by your provider.",
                ),
                io.Int.Input("seed", default=-1, min=-1, max=2147483647, control_after_generate=True, advanced=True,
                             tooltip="Sampling seed sent to the provider; -1 omits it. The provider may ignore seeds."),
                io.Boolean.Input("memory", default=False, optional=True,
                                 tooltip="Save and continue the selected session in ComfyUI's user directory."),
                io.String.Input("sessions", default="", advanced=True, optional=True,
                                 tooltip="Selected session; use the sessions menu to create or switch sessions."),
                io.Boolean.Input("include_workflow_context", default=False, optional=True, advanced=True,
                                 tooltip="Include sanitized execution context sent to the LLM provider."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt, io.Hidden.dynprompt, io.Hidden.extra_pnginfo],
            outputs=[
                io.String.Output("output", tooltip="The model's response text."),
                io.String.Output("reasoning", tooltip="Reasoning text when the provider returns it; otherwise empty."),
                io.String.Output("stats", tooltip="Run usage and timing; unavailable metrics are shown as N/A."),
            ],
        )

    @classmethod
    async def execute(cls, model, system_prompt, prompt, image=None, model_config=None, vision="auto",
                      reasoning_effort="medium", seed=-1, memory=False, sessions="",
                      context_management=None, workflow_context=None, target_model="",
                      include_workflow_context=None, files=None) -> io.NodeOutput:
        if workflow_context is None:
            workflow_context = wc.legacy_settings_for(getattr(cls, "hidden", None)).get("workflow_context", "disabled")
        include_workflow_context = wc.include_context(include_workflow_context, workflow_context)
        run_stats = stats.RunStats((model_config or {}).get("max_context", -1),
                                   context.model_scope(model, reasoning_effort))
        if memory:
            async with conversation_memory.conversation("chat", sessions) as entry:
                return await cls._execute(model, system_prompt, prompt, image, model_config, vision,
                                          reasoning_effort, seed, entry, context_management, run_stats,
                                          include_workflow_context, files=files)
        return await cls._execute(model, system_prompt, prompt, image, model_config, vision,
                                  reasoning_effort, seed, None, context_management, run_stats,
                                   include_workflow_context, files=files)

    @classmethod
    async def fingerprint_inputs(cls, memory=False, seed=-1, workflow_context=None, include_workflow_context=None, files=None, **kwargs):
        if workflow_context is None and include_workflow_context is None:
            return float("nan")
        fingerprint = wc.cache_fingerprint(conversation_memory.fingerprint(memory, seed),
                                           wc.include_context(include_workflow_context, workflow_context))
        if files is None:
            return fingerprint
        if not isinstance(files, dict):
            return float("nan")
        file_fingerprint = await asyncio.to_thread(documents.document_fingerprint, documents.descriptor_path(files))
        return float("nan") if isinstance(file_fingerprint, float) else (fingerprint, file_fingerprint)

    @classmethod
    async def _execute(cls, model, system_prompt, prompt, image, model_config, vision,
                       reasoning_effort, seed, entry, context_management=None, run_stats=None,
                       workflow_context="disabled", target_model="", files=None):
        run_stats = run_stats or stats.RunStats((model_config or {}).get("max_context", -1),
                                               context.model_scope(model, reasoning_effort))
        base_url = model["base_url"]
        model_id = model["model"]

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        history = conversation_memory.messages(entry) if entry is not None else []
        history_compactable = context.has_complete_older_turn(history)
        aware = wc.enabled(workflow_context)
        historical = wc.has_historical_inspection(history)
        messages.extend(wc.historical_messages(history) if aware or historical else history)
        execution_context = wc.RequestContext(
            wc.automatic_context(wc.inspection_for(getattr(cls, "hidden", None), assets.workflow_identity),
                                 wc.include_context(None, workflow_context)) if aware else None,
            historical=historical)

        content = prompt
        if image is not None:
            if vision in ("disable", "no"):
                raise ValueError("Vision override is set to 'disable' but an image is connected.")
            if vision == "auto":
                for model_entry in config.cached_models(base_url):
                    if model_entry.get("id") == model_id and model_entry.get("vision") is False:
                        raise ValueError(
                            "Selected model '{}' does not support image input. Set the vision override to 'enabled' to force it.".format(model_id)
                        )
            content = [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": _image_data_url(image[0])}},
            ]
        messages.append({"role": "user", "content": content})

        sampling = dict(model_config) if model_config else {}
        sampling["reasoning_effort"] = (reasoning_effort or "").strip() or "medium"
        def measured_estimate(request_messages, tools=None):
            anchor = run_stats.last_anchor() or (entry.get("context_usage_anchor") if entry else None)
            return context.estimate_request(request_messages, tools, anchor, run_stats.model_key)

        reference = (context.file_reference(await asyncio.to_thread(
            documents.extract_documents, documents.descriptor_path(files))) if files is not None else None)
        mandatory = messages[:1] + messages[-1:] if messages and messages[0]["role"] == "system" else messages[-1:]
        context.validate_request(context.attach_files(execution_context.attach(mandatory), reference),
                                 None, sampling, context_management, reference, history_compactable)

        payload = client.build_chat_payload(model_id, execution_context.attach(messages), sampling, seed)
        max_tokens = sampling.get("max_output_tokens", sampling.get("max_tokens", -1))

        api = ComfyAPISync()

        def on_chunk(text_len):
            if max_tokens > 0:
                api.execution.set_progress(text_len, max_tokens)

        api_key = client.resolve_key(base_url)
        timeout = aiohttp.ClientTimeout(total=sampling.get("timeout_seconds", 300))
        async with aiohttp.ClientSession(timeout=timeout) as session:
            # Discover serving metadata even when this representation cannot be
            # natively counted (for example an image on a text-only count API).
            await client.count_chat(session, base_url, api_key, dict(
                payload, messages=context.attach_files(payload["messages"], reference)))
            sampling["max_context"] = context.effective_capacity(
                sampling.get("max_context"), client.reliable_context(base_url, api_key, model_id)) or -1
            compactor = None
            summary_overflow = False
            if context_management and context_management.get("enabled"):
                if not system_prompt:
                    messages.insert(0, {"role": "system", "content": ""})
                compactor = context.Compactor(context_management, sampling,
                                              (wc.checkpoint_for(entry) if aware or historical else entry.get("context_checkpoint")) if entry else None,
                                              entry.get("context_usage_anchor") if entry else None,
                                              run_stats.model_key)
                compactor.request_transform = lambda view, tools: context.attach_files(
                    execution_context.attach(view), reference)
                async def count_request(view, tools):
                    return await client.count_chat(
                        session, base_url, api_key,
                        client.build_chat_payload(model_id, view, sampling, seed))
                compactor.count_request = count_request

                async def summarize(summary_messages, allowance, tools):
                    summary_payload = client.build_chat_payload(model_id, summary_messages, sampling, seed)
                    summary, _ = await client.chat_stream(
                        session, base_url, api_key, summary_payload, lambda _: None,
                         should_interrupt=comfy.model_management.processing_interrupted,
                         stats=run_stats, compaction=True, context_target=sampling["max_context"])
                    comfy.model_management.throw_exception_if_processing_interrupted()
                    return summary

                try:
                    prepared = await compactor.prepare(messages, summarize)
                except (client.ContextOverflowError, context.ContextBudgetError):
                    summary_overflow = True
                    prepared = messages[:1] + context.checkpoint_view(messages[1:], compactor.checkpoint)
                payload["messages"] = execution_context.attach(prepared)
            payload["messages"] = context.attach_files(payload["messages"], reference)
            context.validate_request(payload["messages"], None, sampling, context_management, reference,
                                     history_compactable, getattr(compactor, "estimate", measured_estimate))
            try:
                text, reasoning = await client.chat_stream(
                    session, base_url, api_key, payload, on_chunk,
                    should_interrupt=comfy.model_management.processing_interrupted,
                    stats=run_stats,
                    context_target=sampling["max_context"],
                )
            except (client.ContextOverflowError, context.ContextBudgetError):
                if compactor is None or summary_overflow:
                    raise
                prepared = await compactor.prepare(messages, summarize, force=True)
                retry_messages = context.attach_files(execution_context.attach(prepared), reference)
                if retry_messages == payload["messages"]:
                    raise
                payload["messages"] = retry_messages
                text, reasoning = await client.chat_stream(
                    session, base_url, api_key, payload, on_chunk,
                    should_interrupt=comfy.model_management.processing_interrupted,
                    stats=run_stats,
                    context_target=sampling["max_context"],
                )
        comfy.model_management.throw_exception_if_processing_interrupted()
        if entry is not None:
            if compactor is not None:
                entry["context_checkpoint"] = compactor.checkpoint
                entry["workflow_history_version"] = 2
                entry["context_usage_anchor"] = run_stats.last_anchor()
            else:
                entry["context_usage_anchor"] = run_stats.last_anchor()
            assistant = {"role": "assistant", "content": text}
            if reasoning:
                assistant["reasoning_content"] = reasoning
            conversation_memory.append(entry, [
                {"role": "user", "content": content},
                assistant,
            ])
            entry.setdefault("runs", []).append({"system_prompt": system_prompt, "model": model_id,
                                                  "reasoning": reasoning})
        return io.NodeOutput(text, reasoning, run_stats.render())
