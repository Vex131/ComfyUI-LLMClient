import asyncio
import hashlib
import json

import aiohttp
import comfy.model_management
from comfy_api.latest import ComfyAPISync, io

from ... import config
from ...providers import client
from .. import context, stats, memory as conversation_memory, execution_events, instructions
from ..workflow import context as wc
from ...services import assets, documents, images, structured_output
from ..agent import engine as agent, policy
from . import preparation


async def run(model, system_prompt, prompt, image, model_config, vision,
                   reasoning_effort, seed, entry, context_management=None, run_stats=None,
                   workflow_context="disabled", target_model="", files=None, schema=None,
                   json_enforcement="auto", json_retries=1, hidden=None, session_output=False, video=None,
                     attachment_reuse=None, audio=None):
    file_inputs = await preparation.file_attachments(files, model, model_config or {}, vision)
    with execution_events.profile("context_preparation"):
        prepared_run = preparation.prepare(model, prompt, image, model_config, vision, reasoning_effort,
                                           entry, run_stats, hidden, workflow_context, direct=True, video=video,
                                             attachment_reuse=attachment_reuse, audio=audio,
                                             file_image_parts=file_inputs.image_parts,
                                             file_image_metadata=file_inputs.image_metadata,
                                             file_inventory=file_inputs.inventory)
    run_stats, base_url, model_id = prepared_run.stats, prepared_run.base_url, prepared_run.model_id
    original_system_prompt = system_prompt
    schema_signature = hashlib.sha256(schema.schema_text.encode("utf-8")).hexdigest() if schema else None
    schema_checkpoint_compatible = not entry or entry.get("chat_schema_signature") == schema_signature

    messages = []
    with execution_events.profile("instructions"):
        operational = instructions.suffix(system_prompt, schema.guidance() if schema else "")
        instruction_metadata = instructions.build(system_prompt, operational)
    reporter = execution_events.current()
    if reporter and reporter.console_logs and reporter.debug_config and reporter.debug_config["effective_prompt_trace"]:
        reporter.trace_components = instruction_metadata
        reporter.trace_sensitive = (schema.schema_text,) if schema and schema.schema_text else ()
    system_prompt += operational
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    history_compactable, aware, historical = (prepared_run.history_compactable,
                                              prepared_run.aware, prepared_run.historical)
    messages.extend(prepared_run.history_view)
    execution_context = prepared_run.execution_context
    content = prepared_run.content
    messages.append({"role": "user", "content": content})

    sampling = prepared_run.sampling
    native_schema = client.use_native_json(schema, json_enforcement, base_url, model_id)
    response_format = client.json_response_format(schema) if native_schema else None
    def measured_estimate(request_messages, tools=None):
        anchor = run_stats.last_anchor() or (entry.get("context_usage_anchor") if entry else None)
        return context.estimate_request(request_messages, tools, anchor, run_stats.model_key, response_format,
                                        run_stats.visual_estimator)

    reference = file_inputs.reference
    if attachment_reuse:
        content = attachment_reuse.files(content, reference)
        messages[-1]["content"] = content
        reference = None
    checkpoint = None
    if context_management and context_management.get("enabled") and entry and schema_checkpoint_compatible:
        checkpoint = (wc.checkpoint_for(entry) if aware or historical
                      else entry.get("context_checkpoint"))
    projected_history = context.checkpoint_view(prepared_run.history_view, checkpoint)
    mandatory = messages[:1] + messages[-1:] if messages and messages[0]["role"] == "system" else messages[-1:]
    context.validate_request(context.attach_files(execution_context.attach(mandatory), reference),
                             None, sampling, context_management, reference, history_compactable)

    with execution_events.profile("request_construction"):
        discovery_messages = ([messages[0]] if system_prompt else []) + projected_history + [messages[-1]]
        payload = client.build_chat_payload(model_id, execution_context.attach(discovery_messages), sampling, seed)
    if native_schema:
        payload["response_format"] = response_format
    def on_chunk(text_len):
        pass

    api_key = client.resolve_key(base_url)
    run_stats.visual_estimator = client.accounting.visual_estimator(base_url, api_key, model_id, payload)
    reporter = execution_events.current()
    if reporter and reporter.console_logs and reporter.debug_config and (reporter.debug_config["effective_prompt_trace"] or reporter.debug_config["request_diagnostics"]):
        reporter.trace_secrets = (api_key,)
    timeout = aiohttp.ClientTimeout(total=sampling.get("timeout_seconds", 300))
    async with aiohttp.ClientSession(timeout=timeout) as session:
        await client.ensure_vllm_awake(session, base_url, api_key)
        # Discover serving metadata even when this representation cannot be
        # natively counted (for example an image on a text-only count API).
        execution_events.stage("counting")
        discovery_payload = dict(payload, messages=context.attach_files(payload["messages"], reference))
        if preparation.validate_projected_images(model, vision, discovery_payload["messages"], strict=False):
            await client.count_chat(session, base_url, api_key, discovery_payload)
        sampling["max_context"] = context.effective_capacity(
            sampling.get("max_context"), client.reliable_context(base_url, api_key, model_id)) or -1
        compactor = None
        summary_overflow = False
        if context_management and context_management.get("enabled"):
            if not system_prompt:
                messages.insert(0, {"role": "system", "content": ""})
            compactor = context.Compactor(context_management, sampling,
                                          (wc.checkpoint_for(entry) if aware or historical else entry.get("context_checkpoint")) if entry and schema_checkpoint_compatible else None,
                                          entry.get("context_usage_anchor") if entry and schema_checkpoint_compatible else None,
                                          run_stats.model_key)
            compactor.request_transform = lambda view, tools: context.attach_files(
                execution_context.attach(view), reference)
            compactor.response_format = response_format
            async def count_request(view, tools):
                execution_events.stage("counting")
                if not preparation.validate_projected_images(model, vision, view, strict=False):
                    return None
                count_payload = client.build_chat_payload(model_id, view, sampling, seed)
                if response_format is not None:
                    count_payload["response_format"] = response_format
                return await client.count_chat(
                    session, base_url, api_key, count_payload)
            compactor.count_request = count_request

            async def summarize(summary_messages, allowance, tools):
                execution_events.stage("compacting")
                preparation.validate_projected_images(model, vision, summary_messages)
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
        if video is not None:
            content = await preparation.attach_video_request(
                session, api_key, prepared_run, video, prompt, payload, model, context_management)
            if attachment_reuse:
                await preparation.confirm_video_reuse(attachment_reuse, video, prepared_run.sampling)
                content = attachment_reuse.video(content)
                # Video preparation rebuilds reference parts; retain attached files.
                content = attachment_reuse.files_content(content)
            messages[-1] = {"role": "user", "content": content}
            payload["messages"][-1] = messages[-1]
        async def validate_payload():
            if attachment_reuse:
                attachment_reuse.apply(payload["messages"], messages[-1])
                preparation.validate_reused_video_limit(model, payload["messages"])
            execution_events.stage("counting")
            preparation.validate_projected_images(model, vision, payload["messages"])
            count = await client.count_chat(session, base_url, api_key, payload)
            context.validate_request(payload["messages"], None, sampling, context_management, reference,
                                     history_compactable, measured_estimate, count,
                                     client.reliable_context(base_url, api_key, model_id),
                                     response_format=payload.get("response_format"))
        async def generate():
            nonlocal native_schema, response_format
            await validate_payload()
            try:
                return await client.chat_stream(
                    session, base_url, api_key, payload, on_chunk,
                    should_interrupt=comfy.model_management.processing_interrupted,
                    stats=run_stats, context_target=sampling["max_context"])
            except client.UnsupportedJSONError:
                if not native_schema or json_enforcement != "auto":
                    raise
                native_schema = False
                response_format = None
                payload.pop("response_format", None)
                if compactor is not None:
                    compactor.response_format = None
                comfy.model_management.throw_exception_if_processing_interrupted()
                await validate_payload()
                return await client.chat_stream(
                    session, base_url, api_key, payload, on_chunk,
                    should_interrupt=comfy.model_management.processing_interrupted,
                    stats=run_stats, context_target=sampling["max_context"])
        try:
            text, reasoning = await generate()
        except (client.ContextOverflowError, context.ContextBudgetError):
            if compactor is None or summary_overflow:
                raise
            prepared = await compactor.prepare(messages, summarize, force=True)
            retry_messages = context.attach_files(execution_context.attach(prepared), reference)
            if retry_messages == payload["messages"]:
                raise
            payload["messages"] = retry_messages
            text, reasoning = await generate()
        if schema:
            repairs = []
            for attempt in range(json_retries + 1):
                comfy.model_management.throw_exception_if_processing_interrupted()
                try:
                    execution_events.stage("validating", repair_attempt=attempt, repair_limit=json_retries)
                    schema.validate(text)
                    break
                except ValueError as exc:
                    if attempt == json_retries:
                        raise ValueError("Structured output validation failed: {}".format(exc)) from exc
                repairs += [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": "Correct the previous response. " + schema.guidance()}]
                execution_events.stage("repairing", repair_attempt=attempt + 1, repair_limit=json_retries)
                source = context.RequestMessages(
                    list(messages) + repairs,
                    tuple(range(len(messages), len(messages) + len(repairs))))
                if compactor is not None:
                    prepared = await compactor.prepare(source, summarize)
                else:
                    prepared = source
                payload["messages"] = context.attach_files(execution_context.attach(prepared), reference)
                try:
                    execution_events.stage("repairing", repair_attempt=attempt + 1, repair_limit=json_retries)
                    text, reasoning = await generate()
                except (client.ContextOverflowError, context.ContextBudgetError):
                    if compactor is None or summary_overflow:
                        raise
                    prepared = await compactor.prepare(source, summarize, force=True)
                    retry_messages = context.attach_files(execution_context.attach(prepared), reference)
                    if retry_messages == payload["messages"]:
                        raise
                    payload["messages"] = retry_messages
                    execution_events.stage("repairing", repair_attempt=attempt + 1, repair_limit=json_retries)
                    text, reasoning = await generate()
    comfy.model_management.throw_exception_if_processing_interrupted()
    if attachment_reuse:
        content = messages[-1]["content"]
    execution_events.stage("finalizing")
    if entry is not None:
        if session_output:
            entry["instructions"] = instruction_metadata
        entry["chat_schema_signature"] = schema_signature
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
        entry.setdefault("runs", []).append({"system_prompt": original_system_prompt, "model": model_id,
                                              "reasoning": reasoning})
    final_message = {"role": "assistant", "content": text}
    if reasoning:
        final_message["reasoning_content"] = reasoning
    transcript = "" if session_output else json.dumps(list(messages) + [final_message], indent=2, ensure_ascii=False)
    return io.NodeOutput(text, reasoning, transcript,
                         run_stats.render())
