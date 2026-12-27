import asyncio
import json
import threading

import aiohttp
import comfy.model_management
from comfy_api.latest import ComfyAPISync, io

from ... import config
from ...providers import client
from ...services import webfetch, websearch
from .. import context, stats, execution_events, instructions, continuation
from .. import memory as conversation_memory
from ..workflow import context as wc
from ..agent import engine as agent, policy
from ...tools import ToolContext, ToolRegistry
from ...tools import registration as tool_registration
from ...services import assets, documents as rag, images, structured_output
from . import preparation

DEFAULT_AGENT_CONFIG = {
    "system_prompt": "",
    "output_format": "text",
    "json_schema": "",
    "json_enforcement": "auto",
    "json_retries": 1,
    "assets_tool": True,
    "web_tool": True,
    "allow_local_web": False,
    "tool_mode": "auto",
    "tool_registration": "dynamic",
    "max_iterations": 18,
}


async def run(model, prompt, agent_config, model_config, reasoning_effort,
                    seed, image, vision, entry, documents, context_management=None, run_stats=None, hidden=None,
                    session_output=False, video=None, attachment_reuse=None, audio=None):
    owned = []
    ownership_lock = threading.Lock()
    cancelled = threading.Event()
    try:
        return await _run(
            model, prompt, agent_config, model_config, reasoning_effort, seed, image, vision,
            entry, documents, context_management, run_stats, hidden, session_output, video,
            attachment_reuse, audio, _owned_indices=owned,
            _ownership_lock=ownership_lock, _cancelled=cancelled)
    finally:
        # Byte-backed indexes are execution-local, never shared cached views.
        with ownership_lock:
            cancelled.set()
            for index in owned:
                owner = getattr(index, "_connection_owner", None)
                if owner is not None:
                    owner.close()


def _owned_media_index(loader, path, config, owned, lock, cancelled):
    """Register before publishing, or close a late worker result after cancellation."""
    index = loader(path, config)
    with lock:
        if cancelled.is_set():
            owner = getattr(index, "_connection_owner", None)
            if owner is not None:
                owner.close()
            raise RuntimeError("Native media indexing cancelled.")
        owned.append(index)
    return index


async def _run(model, prompt, agent_config, model_config, reasoning_effort,
               seed, image, vision, entry, documents, context_management=None, run_stats=None, hidden=None,
               session_output=False, video=None, attachment_reuse=None, audio=None, *,
               _owned_indices, _ownership_lock, _cancelled):
    cfg = dict(DEFAULT_AGENT_CONFIG)
    if agent_config:
        cfg.update(agent_config)
    schema = structured_output.settings(cfg["output_format"], cfg.get("json_schema", ""),
                                        cfg.get("json_enforcement", "auto"),
                                        cfg.get("json_retries", 1))

    registration = tool_registration.strategy(cfg.get("tool_registration", "dynamic"))
    system = cfg["system_prompt"] or ""

    tool_enabled = wc.tool_enabled(cfg)
    include_context = wc.include_context(cfg.get("include_workflow_context"))
    rag_config = cfg.get("rag_config")
    modalities = (rag_config.get("native_modalities", []) if isinstance(rag_config, dict) else [])
    retrieval_image = image if "image" in modalities else None
    retrieval_video = video if "video" in modalities else None
    file_inputs = await preparation.file_attachments(documents, model, model_config or {}, vision, rag_config)
    rag_config = file_inputs.config
    with execution_events.profile("context_preparation"):
        prepared_run = preparation.prepare(model, prompt, None if retrieval_image is not None else image,
                                           model_config, vision, reasoning_effort,
                                           entry, run_stats, hidden, include_context, tool_enabled, video=video,
                                            attachment_reuse=attachment_reuse, audio=audio,
                                            rag_config=rag_config,
                                             retrieval_only_video=retrieval_video is not None,
                                             file_image_parts=file_inputs.image_parts,
                                             file_image_metadata=file_inputs.image_metadata,
                                             file_inventory=file_inputs.inventory)
    if retrieval_video is not None:
        video = None
    run_stats, base_url, model_id = prepared_run.stats, prepared_run.base_url, prepared_run.model_id
    api_key = client.resolve_key(base_url)
    run_stats.visual_estimator = client.accounting.visual_estimator(base_url, api_key, model_id)
    reporter = execution_events.current()
    if reporter and reporter.console_logs and reporter.debug_config and (reporter.debug_config["effective_prompt_trace"] or reporter.debug_config["request_diagnostics"]):
        reporter.trace_secrets = (api_key,)
    history, history_compactable = prepared_run.history, prepared_run.history_compactable
    aware, historical = prepared_run.aware, prepared_run.historical
    inspection, automatic_context = prepared_run.inspection, prepared_run.automatic
    execution_context = prepared_run.execution_context
    messages = [{"role": "system", "content": system}] + prepared_run.history_view
    if registration != "dynamic":
        execution_context.messages = ([{"role": "system", "content": automatic_context}]
                                      if automatic_context else [])
    content = prepared_run.content
    index = None
    top_k = None
    reference = file_inputs.reference
    native_sources = list(prepared_run.audio_sources)
    if retrieval_image is not None or retrieval_video is not None or native_sources:
        from ...services.retrieval.native_media import (
            native_image_sources, native_video_sources, attach_native_media)
        interrupt = comfy.model_management.throw_exception_if_processing_interrupted
        if retrieval_image is not None:
            native_sources.extend(await rag.run_cpu_task(
                lambda: native_image_sources(retrieval_image, interrupt=interrupt)))
        if retrieval_video is not None:
            native_sources.extend(await rag.run_cpu_task(
                lambda: native_video_sources(retrieval_video, prepared_run.sampling.get("video_config"),
                                              interrupt=interrupt)))
        rag_config = attach_native_media(rag_config, native_sources)
    retained_collection = (isinstance(rag_config, dict) and
                           isinstance(rag_config.get("persistence"), dict) and
                           rag_config["persistence"].get("persistence") == "collection")
    media_sources = isinstance(rag_config, dict) and rag_config.get("media_sources") is not None
    if documents is not None or retained_collection or media_sources:
        execution_events.stage("documents")
        path = file_inputs.path
        if rag_config is None:
            pass
        elif path is None and not media_sources and not retained_collection:
            # A configured modality with no matching source is not a request to
            # index other modalities or instantiate an empty embedding runtime.
            pass
        elif any(key in rag_config for key in (
                "retrieval", "persistence", "chunk_size", "embedding_config",
                "verification", "exact_phrase", "relevance_threshold")):
            from ...services.retrieval.native import load_native_index_async, normalize_config
            normalized = normalize_config(rag_config)
            if media_sources:
                from ...services.retrieval.native_media import load_native_media_index
                if normalized["media_sources"].get("items"):
                    index = await rag.run_cpu_task(
                        _owned_media_index, load_native_media_index, path, normalized,
                        _owned_indices, _ownership_lock, _cancelled)
                else:
                    index = await rag.run_cpu_task(load_native_media_index, path, normalized)
            else:
                index = await load_native_index_async(path, normalized)
            top_k = normalized["top_k"]
        else:
            # Legacy serialized workflows keep their existing adapter and output
            # format; DocumentIndex already delegates inference to the shared
            # embedding registry/runtime.
            if (not isinstance(rag_config, dict) or
                    not isinstance(rag_config.get("embedding_model_path"), str) or
                    not rag_config["embedding_model_path"].strip() or
                    isinstance(rag_config.get("top_k"), bool) or
                    not isinstance(rag_config.get("top_k"), int) or
                    not 1 <= rag_config["top_k"] <= 20 or
                    rag_config.get("device", "GPU") not in ("GPU", "CPU")):
                raise ValueError("Invalid LLM RAG Config.")
            device = rag_config.get("device", "GPU")
            runner = rag.run_cpu_task if str(device).upper() == "CPU" else asyncio.to_thread
            index = await runner(rag.load_index, path, rag_config["embedding_model_path"], device)
            top_k = rag_config["top_k"]
    if rag_config is not None:
        await preparation.validate_file_sources(file_inputs)
    if attachment_reuse:
        content = attachment_reuse.files(content, reference)
        reference = None
    permissions = {key: value for key, value in cfg.items() if isinstance(value, bool)}
    permissions["inspect_workflow_tool"] = tool_enabled
    permissions["workflow_tool"] = tool_enabled
    interrupt_type = getattr(comfy.model_management, "InterruptProcessingException", None)
    registry = ToolRegistry(ToolContext(
        config=permissions, assets=assets, inspection=inspection, index=index,
        document_top_k=top_k, allow_local_web=cfg.get("allow_local_web") is True,
        webfetch=webfetch, websearch=websearch,
        interruption_exceptions=(interrupt_type,) if isinstance(interrupt_type, type) else ()))
    retrieval_handoff = None
    if callable(getattr(type(index), "resolve_media_evidence", None)):
        from .. import retrieval_dispatch
        retrieval_handoff = retrieval_dispatch.RetrievalDispatch(
            registry.dispatch, index, model, vision, prepared_run, attachment_reuse)
    allowed = registry.available_names()
    names = tool_registration.names(registration, registry)
    schemas = registry.schemas(names)
    active_policy = None
    current_turn_start = len(messages)
    if registration != "dynamic" or policy.latest(history) is not None:
        active_policy = policy.event(allowed, cfg.get("allow_local_web") is True)
        if policy.latest(history) != active_policy[policy.MARKER]:
            messages.append(active_policy)
    signature_schemas = (registry.schemas(
        tuple(definition.name for definition in registry.enumerate() if not definition.discovery))
        if registration == "static" else schemas)
    representation_signature = tool_registration.representation_signature(
        messages[0]["content"] + ("\n" + schema.guidance() if schema else ""),
        registration, cfg["tool_mode"], signature_schemas)
    previous_representation = cfg.get("_previous_representation_signature")
    if previous_representation and previous_representation != representation_signature:
        continuation.invalidate("agent_configuration_changed")
    def stable_instructions(react):
        stable = [{"role": "system", "content": system}]
        if schema:
            stable = agent.schema_messages(stable, schema, final_request=not schemas,
                                           json_protocol=react)
        operational = stable[0]["content"][len(system):]
        protocol = ""
        if react:
            protocol = agent._react_messages(stable, schemas)[0]["content"][len(stable[0]["content"]):]
        return instructions.build(system, operational, protocol)

    with execution_events.profile("instructions"):
        instruction_metadata = stable_instructions(bool(schemas and cfg["tool_mode"] == "json"))
    if reporter and reporter.console_logs and reporter.debug_config and reporter.debug_config["effective_prompt_trace"]:
        reporter.trace_components = instruction_metadata
        reporter.trace_sensitive = (schema.schema_text,) if schema and schema.schema_text else ()
    authorization_signature = tool_registration.authorization_signature(
        allowed, cfg.get("allow_local_web") is True)
    previous_authorization = cfg.get("_previous_authorization_signature")
    if previous_authorization and previous_authorization != authorization_signature:
        continuation.invalidate("agent_configuration_changed")
    prior_representation = entry.get("agent_representation_signature") if entry else None
    checkpoint_compatible = (prior_representation == representation_signature if prior_representation
                             else not active_policy and not (entry and entry.get("agent_policy_signature")))
    checkpoint = None
    if context_management and context_management.get("enabled") and entry and checkpoint_compatible:
        checkpoint = (wc.checkpoint_for(entry) if aware or historical
                      else entry.get("context_checkpoint"))
    projected_history = context.checkpoint_view(prepared_run.history_view, checkpoint)
    messages.append({"role": "user", "content": content})
    current_user = messages[-1]

    sampling = prepared_run.sampling
    mandatory = messages[:1] + messages[current_turn_start:]
    mandatory = context.attach_files(execution_context.attach(
        policy.outbound(mandatory, active_policy)), reference)
    if schema:
        mandatory = agent.schema_messages(mandatory, schema, final_request=not schemas,
                                          json_protocol=cfg["tool_mode"] == "json")
    def preflight_react():
        projected = agent._react_messages(mandatory, schemas) if schemas else agent.project_native_history(mandatory)
        context.validate_request(projected, None, sampling, context_management, reference, history_compactable)

    if cfg["tool_mode"] == "json":
        preflight_react()
    else:
        context.validate_request(mandatory, schemas, sampling, context_management, reference, history_compactable)
    def on_chunk(text_len):
        pass

    timeout = aiohttp.ClientTimeout(total=sampling.get("timeout_seconds", 300))
    async with aiohttp.ClientSession(timeout=timeout) as session:
        await client.ensure_vllm_awake(session, base_url, api_key)
        discovery_source = messages[:1] + projected_history + messages[1 + len(prepared_run.history_view):]
        discovery_messages = context.attach_files(
            policy.outbound(execution_context.attach(discovery_source), active_policy), reference)
        if schema:
            discovery_messages = agent.schema_messages(
                discovery_messages, schema, final_request=not schemas,
                json_protocol=cfg["tool_mode"] == "json")
        if schemas and cfg["tool_mode"] == "json":
            discovery_messages = agent._react_messages(discovery_messages, schemas)
        discovery_payload = client.build_chat_payload(model_id, discovery_messages, sampling, seed)
        if schemas and cfg["tool_mode"] != "json":
            discovery_payload.update(tools=list(schemas), tool_choice="auto")
        execution_events.stage("counting")
        if preparation.validate_projected_images(model, vision, discovery_messages, strict=False):
            await client.count_chat(session, base_url, api_key, discovery_payload)
        sampling["max_context"] = context.effective_capacity(
            sampling.get("max_context"), client.reliable_context(base_url, api_key, model_id)) or -1
        compactor = None
        prepare_messages = None
        summary_overflow = False
        preparing_final = False
        if context_management and context_management.get("enabled"):
            prior_representation = entry.get("agent_representation_signature") if entry else None
            checkpoint_compatible = (prior_representation == representation_signature if prior_representation
                                     else not active_policy and not (entry and entry.get("agent_policy_signature")))
            anchor_compatible = (checkpoint_compatible and entry and
                                 entry.get("agent_authorization_signature") == authorization_signature)
            compactor = context.Compactor(context_management, sampling,
                                          (wc.checkpoint_for(entry) if aware or historical else entry.get("context_checkpoint")) if entry and checkpoint_compatible else None,
                                          entry.get("context_usage_anchor") if entry and anchor_compatible else None,
                                          run_stats.model_key)
            def request_transform(view, tools):
                view = context.attach_files(policy.outbound(execution_context.attach(view), active_policy), reference)
                if preparing_final:
                    return agent.project_native_history(view)
                if not tools and schemas and cfg["tool_mode"] != "native":
                    return agent._react_messages(view, schemas)
                if not tools and cfg["tool_mode"] != "native":
                    return agent.project_native_history(view)
                return view
            compactor.request_transform = request_transform
            async def count_request(view, tools):
                execution_events.stage("counting")
                if not preparation.validate_projected_images(model, vision, view, strict=False):
                    return None
                payload = client.build_chat_payload(model_id, view, sampling, seed)
                if tools:
                    payload["tools"] = list(tools)
                    payload["tool_choice"] = "auto"
                if compactor.response_format is not None:
                    payload["response_format"] = compactor.response_format
                return await client.count_chat(session, base_url, api_key, payload)
            compactor.count_request = count_request

            async def summarize(summary_messages, allowance, tools):
                execution_events.stage("compacting")
                summary_messages = policy.outbound(summary_messages, active_policy)
                if not tools and cfg["tool_mode"] != "native":
                    summary_messages = agent.project_native_history(summary_messages)
                preparation.validate_projected_images(model, vision, summary_messages)
                payload = client.build_chat_payload(model_id, summary_messages, sampling, seed)
                if tools:
                    payload["tools"] = list(tools)
                    payload["tool_choice"] = "none"
                text, _, _ = await agent.chat_turn(
                    session, base_url, api_key, payload,
                    should_interrupt=comfy.model_management.processing_interrupted,
                    stats=run_stats, compaction=True, context_target=sampling["max_context"])
                comfy.model_management.throw_exception_if_processing_interrupted()
                return text

            async def prepare_messages(full_messages, tools, force=False):
                nonlocal summary_overflow, preparing_final
                preparing_final = getattr(full_messages, "final_request", False)
                compactor.response_format = getattr(full_messages, "response_format", None)
                compactor.anchor = run_stats.last_anchor() or compactor.anchor
                try:
                    if summary_overflow and not force:
                        prepared = full_messages[:1] + context.checkpoint_view(full_messages[1:], compactor.checkpoint)
                    else:
                        prepared = await compactor.prepare(
                            full_messages, summarize, tools, **({"force": True} if force else {}))
                except (client.ContextOverflowError, context.ContextBudgetError):
                    if force:
                        raise
                    summary_overflow = True
                    prepared = full_messages[:1] + context.checkpoint_view(full_messages[1:], compactor.checkpoint)
                prepared = execution_context.attach(prepared)
                return context.attach_files(policy.outbound(prepared, active_policy), reference)

        if prepare_messages is None and (execution_context.messages or active_policy or reference):
            async def prepare_messages(full_messages, tools):
                return context.attach_files(policy.outbound(execution_context.attach(full_messages), active_policy), reference)
        ordinary_prepare = prepare_messages
        react_preflight_done = cfg["tool_mode"] != "auto" or not schemas

        async def prepare_messages(full_messages, tools):
            nonlocal react_preflight_done
            evidence_message = await retrieval_handoff.attach(messages) if retrieval_handoff else None
            if evidence_message is not None:
                closing = (full_messages is not messages and messages and full_messages
                           and full_messages[-1] is messages[-1]
                           and len(full_messages) - 1 in getattr(full_messages, "non_turn_indices", ()))
                if closing:
                    messages.insert(len(messages) - 1, evidence_message)
                    index = len(full_messages) - 1
                    full_messages.insert(index, evidence_message)
                    full_messages.non_turn_indices = frozenset(
                        n + 1 if n >= index else n for n in full_messages.non_turn_indices)
                else:
                    messages.append(evidence_message)
                if not closing and full_messages is not messages:
                    full_messages.append(evidence_message)
            if not tools and not react_preflight_done:
                preflight_react()
                react_preflight_done = True
            prepared = await ordinary_prepare(full_messages, tools) if ordinary_prepare else full_messages
            if attachment_reuse:
                attachment_reuse.apply(prepared, current_user)
                preparation.validate_reused_video_limit(model, prepared)
            preparation.validate_projected_images(model, vision, prepared)
            return prepared

        options = {"prepare_messages": prepare_messages} if prepare_messages else {}
        if compactor is not None:
            async def recover_messages(full_messages, tools):
                if summary_overflow:
                    view = full_messages[:1] + context.checkpoint_view(full_messages[1:], compactor.checkpoint)
                    prepared = context.attach_files(policy.outbound(execution_context.attach(view), active_policy), reference)
                else:
                    prepared = await ordinary_prepare(full_messages, tools, force=True)
                if attachment_reuse:
                    attachment_reuse.apply(prepared, current_user)
                    preparation.validate_reused_video_limit(model, prepared)
                preparation.validate_projected_images(model, vision, prepared)
                return prepared
            options["recover_messages"] = recover_messages
        def measured_estimate(request_messages, tools=None, response_format=None):
            compatible = (entry
                          and entry.get("agent_representation_signature") == representation_signature
                          and entry.get("agent_authorization_signature") == authorization_signature)
            anchor = run_stats.last_anchor() or (entry.get("context_usage_anchor") if compatible else None)
            return context.estimate_request(request_messages, tools, anchor, run_stats.model_key, response_format,
                                            run_stats.visual_estimator)

        async def validate_request(payload):
            execution_events.stage("counting")
            count = await client.count_chat(session, base_url, api_key, payload)
            context.validate_request(
                payload["messages"], payload.get("tools"), sampling, context_management, reference,
                history_compactable, lambda view, tools=None: measured_estimate(
                    view, tools, payload.get("response_format")), count,
                client.reliable_context(base_url, api_key, model_id),
                response_format=payload.get("response_format"))
        options["validate_request"] = validate_request
        if video is not None:
            react = cfg["tool_mode"] == "json" and bool(schemas)
            initial_tools = schemas if not react else []
            native_format = (client.json_response_format(schema)
                             if schema and not schemas and client.use_native_json(
                                 schema, cfg.get("json_enforcement", "auto"), base_url, model_id)
                             else None)
            budget_source = messages
            if schema:
                budget_source = agent.schema_messages(
                    messages, schema, final_request=not schemas, json_protocol=react,
                    response_format=native_format)
            budget_view = await prepare_messages(budget_source, initial_tools)
            if react:
                budget_view = agent._react_messages(budget_view, schemas)
            elif cfg["tool_mode"] == "json" or (cfg["tool_mode"] == "auto" and not schemas):
                budget_view = agent.project_native_history(budget_view)
            budget_payload = client.build_chat_payload(model_id, budget_view, sampling, seed)
            if initial_tools:
                budget_payload["tools"] = list(initial_tools)
                budget_payload["tool_choice"] = "auto"
            if native_format is not None:
                budget_payload["response_format"] = native_format
            content = await preparation.attach_video_request(
                session, api_key, prepared_run, video, prompt, budget_payload, model,
                context_management)
            if attachment_reuse:
                await preparation.confirm_video_reuse(attachment_reuse, video, prepared_run.sampling)
                content = attachment_reuse.video(content)
                content = attachment_reuse.files_content(content)
            messages[-1] = {"role": "user", "content": content}
            current_user = messages[-1]
        result = await agent.run_loop(
            session, base_url, api_key, model_id, messages,
            sampling=sampling,
            seed=seed,
            dispatcher=retrieval_handoff or registry.dispatch,
            registered_tools=schemas,
            max_iterations=cfg["max_iterations"],
            tool_mode=cfg["tool_mode"],
            on_chunk=on_chunk,
            should_interrupt=comfy.model_management.processing_interrupted,
            stats=run_stats,
            **({"structured_schema": schema,
                "json_enforcement": cfg.get("json_enforcement", "auto"),
                "json_retries": cfg.get("json_retries", 1)} if schema else {}),
            **options,
        )
        if result.get("react") and cfg["tool_mode"] != "json":
            instruction_metadata = stable_instructions(True)
    comfy.model_management.throw_exception_if_processing_interrupted()
    execution_events.stage("finalizing")
    if entry is not None:
        if session_output:
            entry["instructions"] = instruction_metadata
        if compactor is not None:
            entry["context_checkpoint"] = compactor.checkpoint
            entry["workflow_history_version"] = 2
            entry["context_usage_anchor"] = run_stats.last_anchor()
            entry["agent_representation_signature"] = representation_signature
            entry["agent_authorization_signature"] = authorization_signature
        else:
            entry["context_usage_anchor"] = run_stats.last_anchor()
            entry["agent_representation_signature"] = representation_signature
            entry["agent_authorization_signature"] = authorization_signature
        conversation_memory.append(entry, result["messages"][current_turn_start:])
        entry.setdefault("runs", []).append({"system_prompt": messages[0]["content"], "model": model_id,
                                              "reasoning": result["reasoning"], "final": result["final"]})
    return io.NodeOutput(
        result["final"],
        result["reasoning"],
        "" if session_output else json.dumps(result["messages"], indent=2, ensure_ascii=False),
        run_stats.render(),
    )
