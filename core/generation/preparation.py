"""Request preparation shared by direct and tool-enabled generation."""
import hashlib
import json
import asyncio
import math
from types import SimpleNamespace

import comfy.model_management

from ... import config
from ...services import documents, images, file_sources, video_content, audio, video as video_service
from ...services.audio_config import resolve_audio_config
from ...providers import capabilities, client
from .. import context, memory, stats, execution_events
from .. import attachments
from ..agent import engine, policy
from ..workflow import context as wc
from ...services import assets
from ...services.video_config import copy_model_settings, resolve_video_config
from ...services.media_resize import fit_dimensions
from ...services.media_resources import check_payload
from ...services.retrieval.native_media import split_file_sources


def settings(model_config, context_management):
    if model_config is not None and not isinstance(model_config, dict):
        raise ValueError("Invalid LLM Model Config.")
    if context_management is not None and not isinstance(context_management, dict):
        raise ValueError("Invalid LLM Context Management.")
    sampling = copy_model_settings(model_config)
    current = {"temperature", "top_p", "top_k", "max_output_tokens", "timeout_seconds", "video_config",
               "image_config", "min_p", "repetition_penalty", "frequency_penalty", "presence_penalty",
                "sampling_defaults", "audio_config"}
    if set(sampling) - current:
        raise ValueError("LLM Model Config contains unsupported settings; recreate the configuration node.")
    management = dict(context_management or {})
    sampling["max_context"] = management.get("max_context", -1)
    management["enabled"] = management.get("auto_compaction", False) is True
    management["strategy"] = "compaction"
    return sampling, management


def signature(model, sampling, management, agent_config, system_prompt,
              output_format, json_schema, json_enforcement, json_retries):
    # Tool representation and authorization have separate, more precise
    # signatures in the agent executor. In particular static/discovery tool
    # permissions may change without changing the checkpoint representation.
    if output_format == "text":
        json_schema, json_enforcement, json_retries = "", None, None
    structural_sampling = {k: v for k, v in sampling.items()
                           if k not in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty",
                                         "frequency_penalty", "presence_penalty", "sampling_defaults", "seed", "max_tokens",
                                          "timeout_seconds", "max_context", "video_config", "image_config", "audio_config")}
    representation = [model, structural_sampling, management, agent_config is not None, system_prompt,
                      output_format, json_schema, json_enforcement, json_retries]
    encoded = json.dumps(representation, sort_keys=True, ensure_ascii=True, default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def invalidate_incompatible(entry, signature):
    if entry is not None and entry.get("generate_signature") != signature:
        for key in ("context_checkpoint", "context_usage_anchor", "chat_schema_signature",
                    "agent_representation_signature", "agent_authorization_signature"):
            entry.pop(key, None)


def user_content(model, prompt, image, sampling, run_stats, hidden=None):
    if image is not None:
        execution_events.stage("images")
    content, run_stats.images = images.user_content(
        prompt, image, sampling, sampling.get("vision", "auto"),
        config.cached_models(model["base_url"]), model["model"],
        comfy.model_management.throw_exception_if_processing_interrupted, base_url=model["base_url"],
        hidden=hidden)
    return content


def validate_projected_images(model, vision, messages, *, strict=True):
    """Apply the image policy to the actual request view, not stored history."""
    has_images = any(
        isinstance(message, dict) and isinstance(message.get("content"), list)
        and any(isinstance(part, dict) and part.get("type") == "image_url"
                for part in message["content"])
        for message in messages
    )
    if not has_images:
        return True
    if vision not in ("auto", "enabled", "disable"):
        raise ValueError("Unknown vision override; use current vision settings.")
    if vision == "disable":
        error = "Vision override is set to 'disable' but the request contains an image."
    elif vision == "auto" and next(
            (item for item in config.cached_models(model["base_url"])
             if item.get("id") == model["model"]), {}).get("vision") is False:
        error = "Selected model does not support image input in the request."
    else:
        return True
    if strict:
        raise ValueError(error)
    return False


def validate_reused_video_limit(model, messages):
    limit = capabilities.model_image_limit(model["base_url"], model["model"])
    if type(limit) is int and limit > 0 and video_content.image_count(messages) > limit:
        raise ValueError("Connected video and projected conversation exceed the provider image limit.")


def prepare_audio_inputs(audio_input, video, sampling, rag_config=None):
    """One direct/agent boundary; current generation adapters do not transport audio."""
    interrupt = comfy.model_management.throw_exception_if_processing_interrupted
    audio_policy = resolve_audio_config(sampling.get("audio_config"))
    enabled = (isinstance(rag_config, dict)
               and isinstance(rag_config.get("native_modalities"), list)
               and "audio" in rag_config["native_modalities"])
    sources = []
    if audio_input is not None:
        limits = audio.native_limits()
        sources.extend(audio.native_sources(
            audio_input, {"max_duration": min(audio_policy.max_duration, limits["duration_seconds"]),
                          "channels": "mono"},
            max_source_bytes=limits["source_bytes"], interrupt=interrupt))
    if video is not None and resolve_video_config(sampling.get("video_config")).include_audio:
        sources.extend(video_service.audio_sources(video, sampling.get("video_config"), audio_policy, interrupt))
    if sources and not enabled:
        raise ValueError("Audio generation transport is unsupported by the current provider adapters. "
                         "Connect LLM Audio RAG Config for audio retrieval, or disconnect audio / disable include_audio.")
    return sources


def prepare(model, prompt, image, model_config, vision, reasoning_effort, entry,
              run_stats, hidden, include_context, tool_enabled=False, direct=False, video=None,
              attachment_reuse=None, audio=None, rag_config=None, retrieval_only_video=False,
              file_image_parts=None, file_image_metadata=None, file_inventory=None):
    sampling = copy_model_settings(model_config)
    audio_sources = prepare_audio_inputs(audio, video, sampling, rag_config)
    sampling["reasoning_effort"] = (reasoning_effort or "").strip() or "medium"
    image_settings = dict(sampling)
    image_settings.setdefault("vision", vision)
    if video is not None and not retrieval_only_video:
        if "video_config" in sampling and sampling["video_config"] is None:
            raise ValueError("Invalid nested LLM Video Config.")
        video_settings = resolve_video_config(sampling.get("video_config"))
        if video_settings.mode == "native":
            raise ValueError("Native video is not supported; select sampled_frames or auto.")
        if vision == "disable":
            raise ValueError("Vision override is set to 'disable' but a video is connected.")
        cached = config.cached_models(model["base_url"])
        selected = next((item for item in cached if item.get("id") == model["model"]), {})
        if vision == "auto" and selected.get("vision") is False:
            raise ValueError("Selected model does not support image input required for sampled video.")
    run_stats = run_stats or stats.RunStats(sampling.get("max_context", -1),
                                           context.model_scope(model, reasoning_effort))
    history = memory.messages(entry) if entry is not None else []
    historical = wc.has_historical_inspection(history)
    if direct:
        history = engine.project_native_history([message for message in history
                                                 if policy.MARKER not in message])
    history_compactable = context.has_complete_older_turn(history)
    aware = wc.enabled(include_context, tool_enabled)
    inspection = wc.inspection_for(hidden, assets.workflow_identity) if aware else None
    automatic = wc.automatic_context(inspection, include_context) if aware else None
    execution_context = wc.RequestContext(automatic, tool=tool_enabled, historical=historical)
    history_view = wc.historical_messages(history) if aware or historical else history
    content = user_content(model, prompt, image, image_settings, run_stats, hidden)
    if file_image_parts:
        content = content if isinstance(content, list) else [{"type": "text", "text": content}]
        # Identical native/file pixels share the same encoded provider identity.
        # Keep source labels even when the image was already explicitly supplied.
        seen = {part["image_url"]["url"] for part in content if part.get("type") == "image_url"}
        for part in file_image_parts:
            if part.get("type") == "image_url":
                url = part["image_url"]["url"]
                if url in seen:
                    continue
                seen.add(url)
            content.append(part)
        run_stats.images.extend(file_image_metadata or [])
        check_payload(sum(len(part["image_url"]["url"]) for part in content
                          if part.get("type") == "image_url"), "combined image payload")
        limit = capabilities.model_image_limit(model["base_url"], model["model"])
        if type(limit) is int and limit > 0 and len(seen) > limit:
            raise ValueError("Connected images and folder images exceed the provider image limit.")
    if attachment_reuse:
        content = attachment_reuse.images(content)
    if file_inventory:
        content = content if isinstance(content, list) else [{"type": "text", "text": content}]
        content.append({"type": "text", "text": file_inventory})
    return SimpleNamespace(base_url=model["base_url"], model_id=model["model"],
                           sampling=sampling, stats=run_stats, history=history,
                           usage_anchor=entry.get("context_usage_anchor") if entry else None,
                           history_view=history_view, history_compactable=history_compactable,
                           historical=historical, aware=aware, inspection=inspection,
                           automatic=automatic, execution_context=execution_context,
                            content=content, audio_sources=audio_sources)


def attach_video(prepared, video, prompt, projected_history, request_without_video, model):
    """Attach sampled frames once, after callers construct their known request."""
    if video is None:
        return prepared.content
    reference_parts = prepared.content[1:] if isinstance(prepared.content, list) else []
    execution_events.stage("video")
    content, frame_metadata = video_content.prepare(
        video, prepared.sampling, prompt, reference_parts, projected_history,
        request_without_video, capabilities.model_image_limit(model["base_url"], model["model"]),
        comfy.model_management.throw_exception_if_processing_interrupted)
    prepared.stats.images = [item for item in prepared.stats.images
                             if item.get("media_kind") != "video_frame"]
    prepared.stats.images.extend(frame_metadata)
    prepared.content = content
    return content


async def attach_video_request(session, api_key, prepared, video, prompt, payload, model,
                               management=None):
    """Resolve serving capacity and budget the final no-video request before decode."""
    video_settings = resolve_video_config(prepared.sampling.get("video_config"))
    execution_events.stage("counting")
    count_payload = {key: value for key, value in payload.items() if not key.startswith("_")}
    baseline = await client.count_chat(session, prepared.base_url, api_key, count_payload)
    prepared.sampling["max_context"] = context.effective_capacity(
        prepared.sampling.get("max_context"),
        client.reliable_context(prepared.base_url, api_key, prepared.model_id)) or -1
    candidate = ("_schema_reserve" not in payload
                 and client.accounting.may_count_multimodal(prepared.base_url, api_key))
    anchor = prepared.stats.last_anchor() or prepared.usage_anchor
    visual_estimator = client.accounting.visual_estimator(
        prepared.base_url, api_key, prepared.model_id, count_payload)
    plan = context.video_budget(payload, prepared.sampling, native_count=baseline,
                                management=management, count_candidate=candidate,
                                anchor=anchor, model_key=prepared.stats.model_key,
                                visual_estimator=visual_estimator)
    prepared.sampling["_video_budget_active"] = True
    reference_parts = prepared.content[1:] if isinstance(prepared.content, list) else []
    execution_events.stage("video")
    reporter = execution_events.current()
    def progress(value):
        execution_events.stage("video", _throttled=True, video_progress=value)
    def calibrated_status(width, height):
        if not hasattr(visual_estimator, "status"):
            return False
        status = visual_estimator.status(width, height, context.visual_tokens(width, height))
        # Only isolated calibrate_frame_tokens probes produce these saved bounds.
        # Passive observations and generic formulas are advisory, not fitting gates.
        return (status.get("source") == "calibrated"
                and (status.get("reason") or "").startswith("saved_"))

    def frame_budget_cost(width, height):
        if not baseline_calibrated or not calibrated_status(width, height):
            return 0
        return (visual_estimator(width, height, context.visual_tokens(width, height))
                + (24 if video_settings.frame_timestamps else 8))

    def baseline_visuals_calibrated():
        for message in count_payload.get("messages", []):
            parts = message.get("content")
            for part in parts if isinstance(parts, list) else ():
                if part.get("type") != "image_url":
                    continue
                image = part.get("image_url")
                dimensions = context.image_dimensions(image)
                if (set(part) - {"type", "image_url"} or not isinstance(image, dict)
                        or set(image) - {"url", "detail"} or image.get("detail", "auto") != "auto"
                        or not str(image.get("url", "")).startswith("data:image/png;base64,")
                        or not dimensions or not calibrated_status(*dimensions)):
                    return False
        return True

    baseline_calibrated = False
    async def prepare_frames(budget, *, search_edge=None, search=False, calibration_sample=False):
        nonlocal baseline_calibrated
        baseline_calibrated = baseline_visuals_calibrated()
        return await asyncio.to_thread(
            video_content.prepare, video, prepared.sampling, prompt, reference_parts,
            payload.get("messages", [])[:-1], payload,
            capabilities.model_image_limit(model["base_url"], model["model"]),
            comfy.model_management.throw_exception_if_processing_interrupted,
            available_tokens=budget,
            token_estimator=(lambda width, height: 1 if video_settings.context_overflow == "reduce_frames"
                             else min(search_edge, width * height)) if search else
            frame_budget_cost,
             progress=progress if reporter and reporter.live_stats else None,
             calibration_sample=calibration_sample)

    def representative_frames(parts, metadata):
        images = [part for part in parts if part.get("type") == "image_url"][-len(metadata):]
        width, height = metadata[0]["transmitted"]
        matches = [image for image, item in zip(images, metadata)
                   if item.get("transmitted") == [width, height]]
        return matches or images[:1], width, height

    calibration = {"reason": "disabled", "probe_requests": 0}
    should_probe = (video_settings.calibrate_frame_tokens and not candidate
                    and client.accounting.visual_preprocessing_compatible(count_payload)
                    and client.accounting.completed_input_contract(
                        prepared.base_url, api_key, prepared.model_id) is not None)
    saved_ready = False
    if should_probe:
        dimensions = await asyncio.to_thread(
            video_content.known_tensor_dimensions, video, video_settings,
            comfy.model_management.throw_exception_if_processing_interrupted)
        if dimensions:
            status = visual_estimator.status(*dimensions, context.visual_tokens(*dimensions))
            if status.get("source") == "calibrated" and (status.get("reason") or "").startswith("saved_"):
                saved_ready = True
                calibration = {"reason": status["reason"], "probe_requests": 0}
                should_probe = False
    content, metadata = await prepare_frames(
        None if candidate or should_probe else plan["available_tokens"] if plan else None,
        calibration_sample=should_probe)
    if video_settings.calibrate_frame_tokens and not candidate:
        if should_probe and metadata:
            image, width, height = representative_frames(content, metadata)
            comfy.model_management.throw_exception_if_processing_interrupted()
            calibration = await client.accounting.calibrate_frame(
                session, prepared.base_url, api_key, prepared.model_id, image, width, height,
                comfy.model_management.throw_exception_if_processing_interrupted,
                timeout_seconds=prepared.sampling.get("timeout_seconds", 300),
                allow_two=(capabilities.model_image_limit(model["base_url"], model["model"]) or 2) >= 2)
            visual_estimator.invalidate()
            comfy.model_management.throw_exception_if_processing_interrupted()
            plan = context.video_budget(payload, prepared.sampling, native_count=baseline,
                                        management=management, anchor=anchor,
                                        model_key=prepared.stats.model_key,
                                        visual_estimator=visual_estimator)
            content, metadata = await prepare_frames(plan["available_tokens"] if plan else None)
        elif not saved_ready:
            calibration = {"reason": ("unverified_visual_usage"
                                      if client.accounting.visual_preprocessing_compatible(count_payload)
                                      else "preprocessing_override"), "probe_requests": 0}
    elif candidate and video_settings.calibrate_frame_tokens:
        calibration = {"reason": "native_count_preferred", "probe_requests": 0}
    if candidate:
        async def count_prepared(parts):
            candidate_payload = dict(count_payload)
            candidate_payload["messages"] = list(count_payload["messages"])
            candidate_payload["messages"][-1] = dict(candidate_payload["messages"][-1], content=parts)
            result = await client.count_chat(session, prepared.base_url, api_key, candidate_payload)
            exact = (isinstance(result, dict) and result.get("status") == "ok"
                     and result.get("authoritative") is True and result.get("equivalent") is True
                     and type(result.get("tokens")) is int and 0 <= result["tokens"] <= 10**12)
            return result if exact else None

        count = await count_prepared(content)
        searched = False
        output = plan["reserved_output"]
        # An unknown provider output default is not zero output headroom.
        # Keep a planning margin without inventing an output-token reservation.
        headroom = math.ceil(plan["capacity"] * 0.15) if not output else 0
        if headroom and management and management.get("enabled"):
            headroom = max(headroom, context.parse_buffer(management.get("buffer", "15%"),
                                                         plan["capacity"]))
        limit = plan["capacity"] - headroom
        if headroom:
            plan["safety_margin"] = headroom
            plan["available_tokens"] = max(0, limit - plan["existing_tokens"] - output)
        if count and count["tokens"] + output <= limit:
            plan["estimation"] = "equivalent provider-native complete request count"
            plan["complete_request_tokens"] = count["tokens"]
        else:
            if count and video_settings.context_overflow == "error":
                raise context.ContextBudgetError(
                    f"Request requires {count['tokens']} input tokens plus {output} reserved output "
                    f"tokens and {headroom} planning headroom, exceeding the applicable context "
                    f"capacity of {plan['capacity']}.")
            if count:
                # Search with a monotone geometric proxy, not the generic visual
                # token floor: only the complete provider count decides a fit.
                # Each preparation reuses the service's policy-aware selection,
                # including scene ranking, timestamp ordering and resource gates.
                # Clamp the proxy to this candidate's transmitted area so an
                # unselected larger source frame cannot impose its own minimum.
                # It is not a token estimate; every resulting candidate is counted.
                search_edge = (None if video_settings.context_overflow == "reduce_frames" else
                               max(math.prod(item["transmitted"]) for item in metadata))
                upper = None
                while True:
                    if video_settings.context_overflow == "reduce_frames":
                        current, floor = len(metadata), 1
                    else:
                        current = max(math.prod(item["transmitted"]) for item in metadata) * len(metadata)
                        floor = max(math.prod(fit_dimensions(*item["original"], video_settings.min_megapixels))
                                    for item in metadata)
                        if video_settings.context_overflow == "reduce_resolution":
                            floor *= len(metadata)
                    if current <= floor:
                        raise context.ContextBudgetError(
                            f"Policy-adjusted request requires {count['tokens']} input tokens plus "
                            f"{output} reserved output tokens and {headroom} planning headroom, "
                            f"exceeding capacity {plan['capacity']}; "
                            "reduce video density or resolution further.")
                    budget = max(floor, current // 2)
                    upper = current
                    content = metadata = None  # release encoded frames before re-decoding
                    content, metadata = await prepare_frames(budget, search=True, search_edge=search_edge)
                    searched = True
                    summary = metadata[0].get("video_summary", {})
                    summary["estimated_tokens"] = len(metadata) * max(
                        context.visual_tokens(*item["transmitted"])
                        + (24 if video_settings.frame_timestamps else 8) for item in metadata)
                    summary["estimated_visual_tokens"] = summary["estimated_tokens"]
                    summary.pop("available_tokens", None)
                    count = await count_prepared(content)
                    if not count or count["tokens"] + output <= limit:
                        break
                if count:
                    # Halving finds a fit quickly but can discard almost half
                    # the usable capacity. Refine only within the last bracket;
                    # every retained candidate has its own complete count.
                    lower = budget
                    best_content, best_metadata, best_count = content, metadata, count
                    for _ in range(4):
                        if upper - lower <= 1:
                            break
                        midpoint = (lower + upper) // 2
                        content, metadata = await prepare_frames(midpoint, search=True,
                                                                 search_edge=search_edge)
                        count = await count_prepared(content)
                        if not count:
                            break
                        if count["tokens"] + output <= limit:
                            lower = midpoint
                            best_content, best_metadata, best_count = content, metadata, count
                        else:
                            upper = midpoint
                    content, metadata, count = best_content, best_metadata, best_count
                    summary = metadata[0].get("video_summary", {})
                    summary["estimated_tokens"] = len(metadata) * max(
                        context.visual_tokens(*item["transmitted"])
                        + (24 if video_settings.frame_timestamps else 8) for item in metadata)
                    summary["estimated_visual_tokens"] = summary["estimated_tokens"]
                    summary.pop("available_tokens", None)
                if count:
                    plan["estimation"] = "equivalent provider-native complete request count"
                    plan["complete_request_tokens"] = count["tokens"]
            if not count:
                if (video_settings.calibrate_frame_tokens and metadata and
                        client.accounting.visual_preprocessing_compatible(count_payload) and
                        client.accounting.completed_input_contract(
                            prepared.base_url, api_key, prepared.model_id) is not None):
                    image, width, height = representative_frames(content, metadata)
                    calibration = await client.accounting.calibrate_frame(
                        session, prepared.base_url, api_key, prepared.model_id, image, width, height,
                        comfy.model_management.throw_exception_if_processing_interrupted,
                        timeout_seconds=prepared.sampling.get("timeout_seconds", 300),
                        allow_two=(capabilities.model_image_limit(model["base_url"], model["model"]) or 2) >= 2)
                    visual_estimator.invalidate()
                elif video_settings.calibrate_frame_tokens:
                    calibration = {"reason": ("unverified_visual_usage"
                                              if client.accounting.visual_preprocessing_compatible(count_payload)
                                              else "preprocessing_override"), "probe_requests": 0}
                plan = context.video_budget(payload, prepared.sampling, native_count=baseline,
                                            management=management, anchor=anchor,
                                            model_key=prepared.stats.model_key,
                                            visual_estimator=visual_estimator)
                summary = metadata[0].get("video_summary", {}) if metadata else {}
                estimated = (len(metadata) * max(
                    visual_estimator(*item["transmitted"],
                                     context.visual_tokens(*item["transmitted"]))
                    + (24 if video_settings.frame_timestamps else 8) for item in metadata)
                             if metadata else 0)
                summary["estimated_tokens"] = estimated
                summary["estimated_visual_tokens"] = estimated
                baseline_calibrated = baseline_visuals_calibrated()
                calibrated = baseline_calibrated and metadata and all(
                    calibrated_status(*item["transmitted"]) for item in metadata)
                if not calibrated:
                    # Failed counting/probing must not promote a heuristic to a limit.
                    pass
                elif not searched and type(estimated) is int and estimated <= plan["available_tokens"]:
                    # The candidate already satisfies conservative fallback.
                    summary["available_tokens"] = plan["available_tokens"]
                elif video_settings.context_overflow == "error":
                    raise context.ContextBudgetError(
                        f"Video requested {len(metadata)} frames, estimated {estimated} tokens; "
                        f"available {plan['available_tokens']}.")
                else:
                    content = metadata = None
                    content, metadata = await prepare_frames(plan["available_tokens"])
    if metadata and plan:
        calibrated = baseline_calibrated and all(
            calibrated_status(*item["transmitted"]) for item in metadata)
        summary = metadata[0].setdefault("video_summary", {})
        estimated = len(metadata) * max(
            visual_estimator(*item["transmitted"], context.visual_tokens(*item["transmitted"]))
            + (24 if video_settings.frame_timestamps else 8) for item in metadata)
        summary.update(estimated_tokens=estimated, estimated_visual_tokens=estimated,
                       token_budget_enforced=calibrated or "complete_request_tokens" in plan)
        statuses = ([visual_estimator.status(*item["transmitted"],
                                             context.visual_tokens(*item["transmitted"]))
                     for item in metadata] if hasattr(visual_estimator, "status") else [])
        if (not plan.get("complete_request_tokens") and statuses
                and all(item.get("source") == "calibrated" for item in statuses)):
            plan["estimation"] = "conservative empirical visual estimate; not an authoritative count"
        metadata[0].setdefault("video_summary", {}).update(plan)
    if metadata:
        metadata[0].setdefault("video_summary", {})["frame_calibration"] = calibration
    if reporter and reporter.live_stats and metadata:
        execution_events.stage("video", video_summary=metadata[0].get("video_summary", {}),
                               video_submitted_frames=len(metadata))
    prepared.stats.images = [item for item in prepared.stats.images
                             if item.get("media_kind") != "video_frame"] + metadata
    prepared.content = content
    return content


async def file_attachments(descriptor, model, sampling, vision, rag_config=None):
    """One discovery/routing boundary used by Direct and Agent, with no inference."""
    if rag_config is not None and (not isinstance(rag_config, dict) or not rag_config):
        raise ValueError("Invalid LLM RAG Config.")
    if descriptor is None:
        return SimpleNamespace(path=None, config=rag_config, reference=None, image_parts=[],
                               image_metadata=[], inventory=None, sources=None, descriptor=None)
    interrupt = comfy.model_management.throw_exception_if_processing_interrupted
    sources = await documents.run_cpu_task(file_sources.discover, descriptor, interrupt)
    modalities = (rag_config.get("native_modalities", ["document"])
                  if isinstance(rag_config, dict) else [])
    path = None
    if rag_config is not None:
        path, rag_config = await documents.run_cpu_task(
            lambda: split_file_sources(descriptor, rag_config, sources=sources))
    document_sources = [source for source in sources
                        if source.modality == "document" and "document" not in modalities]
    extracted = None
    if document_sources:
        execution_events.stage("documents")
        extracted = await documents.run_cpu_task(lambda: documents.extract_documents(
            documents.descriptor_path(descriptor), source_files=[source.path for source in document_sources]))
        for source in document_sources:
            source.check()
    direct_images = [source for source in sources if source.modality == "image" and "image" not in modalities]
    parts, metadata = [], []
    if direct_images:
        execution_events.stage("images")
        parts, metadata = await documents.run_cpu_task(
            images.file_content, direct_images, sampling, vision,
            config.cached_models(model["base_url"]), model["model"], interrupt, model["base_url"])
    reference = context.file_reference(extracted)
    inventory = file_sources.inventory(sources, modalities, extracted)
    # Detect source replacement/membership changes rather than report stale coverage.
    current = await documents.run_cpu_task(file_sources.discover, descriptor, interrupt)
    if sources != current:
        raise ValueError("Attached collection changed during preparation; retry with stable sources.")
    return SimpleNamespace(path=path, config=rag_config, reference=reference,
                           image_parts=parts, image_metadata=metadata, inventory=inventory,
                           sources=sources, descriptor=descriptor)


async def validate_file_sources(prepared):
    """Fence the asynchronous retrieval build against the displayed inventory."""
    if prepared.sources is not None:
        current = await documents.run_cpu_task(
            file_sources.discover, prepared.descriptor,
            comfy.model_management.throw_exception_if_processing_interrupted)
        if current != prepared.sources:
            raise ValueError("Attached collection changed during retrieval preparation.")


async def confirm_video_reuse(reuse, source, sampling):
    if reuse is not None and reuse.video_source is not None:
        identity = await asyncio.to_thread(
            video_content.source_identity, source, sampling,
            comfy.model_management.throw_exception_if_processing_interrupted)
        reuse.confirm_video(identity)


def _fingerprint_files(memory_enabled, seed, files, agent_config):
    fingerprint = memory.fingerprint(memory_enabled, seed)
    if files is None:
        config = (agent_config or {}).get("rag_config") if isinstance(agent_config, dict) else None
        if isinstance(config, dict) and config.get("persistence"):
            try:
                from ...services.retrieval.native import fingerprint as retrieval_fingerprint
                return fingerprint, retrieval_fingerprint(config)
            except (OSError, ValueError, KeyError):
                return float("nan")
        return fingerprint
    if not isinstance(files, dict):
        return float("nan")
    try:
        file_fingerprint = file_sources.fingerprint(files)
    except (OSError, ValueError):
        return float("nan")
    if isinstance(file_fingerprint, float):
        return float("nan")
    if agent_config is not None and not isinstance(agent_config, dict):
        return float("nan")
    rag_config = (agent_config or {}).get("rag_config")
    if rag_config is None:
        return fingerprint, file_fingerprint
    if not isinstance(rag_config, dict) or not isinstance(rag_config.get("embedding_model_path"), str):
        return float("nan")
    if any(key in rag_config for key in (
            "retrieval", "persistence", "chunk_size", "embedding_config",
            "verification", "exact_phrase", "relevance_threshold")):
        try:
            from ...services.retrieval.native import fingerprint as retrieval_fingerprint
            return fingerprint, file_fingerprint, retrieval_fingerprint(rag_config)
        except (OSError, ValueError, KeyError, TypeError):
            return float("nan")
    model_fingerprint = documents.model_fingerprint(rag_config["embedding_model_path"])
    if isinstance(model_fingerprint, float):
        return float("nan")
    # Legacy output and fingerprint shape stay compatible; inference still uses
    # the common embedding engine.
    import json
    try:
        retrieval_settings = json.dumps(rag_config, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
        return float("nan")
    return (fingerprint, file_fingerprint, model_fingerprint, retrieval_settings)


async def fingerprint_files(memory_enabled, seed, files, agent_config):
    return await asyncio.to_thread(_fingerprint_files, memory_enabled, seed, files, agent_config)
