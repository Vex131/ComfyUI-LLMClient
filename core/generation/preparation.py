"""Request preparation shared by direct and tool-enabled generation."""
import hashlib
import json
import asyncio
from types import SimpleNamespace

import comfy.model_management

from ... import config
from ...services import documents, images, video_content
from ...providers import capabilities
from .. import context, memory, stats, execution_events
from ..agent import engine, policy
from ..workflow import context as wc
from ...services import assets
from ...services.video_config import copy_model_settings, resolve_video_config


def settings(model_config, context_management):
    if model_config is not None and not isinstance(model_config, dict):
        raise ValueError("Invalid LLM Model Config.")
    if context_management is not None and not isinstance(context_management, dict):
        raise ValueError("Invalid LLM Context Management.")
    sampling = copy_model_settings(model_config)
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
                           if k not in ("temperature", "top_p", "top_k", "seed", "max_tokens",
                                         "timeout_seconds", "max_context", "video_config")}
    representation = [model, structural_sampling, management, agent_config is not None, system_prompt,
                      output_format, json_schema, json_enforcement, json_retries]
    encoded = json.dumps(representation, sort_keys=True, ensure_ascii=True, default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def invalidate_incompatible(entry, signature):
    if entry is not None and entry.get("generate_signature") != signature:
        for key in ("context_checkpoint", "context_usage_anchor", "chat_schema_signature",
                    "agent_representation_signature", "agent_authorization_signature"):
            entry.pop(key, None)


def user_content(model, prompt, image, sampling, run_stats):
    if image is not None:
        execution_events.stage("images")
    content, run_stats.images = images.user_content(
        prompt, image, sampling, sampling.get("vision", "auto"),
        config.cached_models(model["base_url"]), model["model"],
        comfy.model_management.throw_exception_if_processing_interrupted)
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
    if vision in ("disable", "no"):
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


def prepare(model, prompt, image, model_config, vision, reasoning_effort, entry,
            run_stats, hidden, include_context, tool_enabled=False, direct=False, video=None):
    sampling = copy_model_settings(model_config)
    sampling["reasoning_effort"] = (reasoning_effort or "").strip() or "medium"
    image_settings = dict(sampling)
    image_settings.setdefault("vision", vision)
    if video is not None:
        if "video_config" in sampling and sampling["video_config"] is None:
            raise ValueError("Invalid nested LLM Video Config.")
        video_settings = resolve_video_config(sampling.get("video_config"))
        if video_settings.mode == "native":
            raise ValueError("Native video is not supported; select sampled_frames or auto.")
        if vision in ("disable", "no"):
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
    return SimpleNamespace(base_url=model["base_url"], model_id=model["model"],
                           sampling=sampling, stats=run_stats, history=history,
                           history_view=history_view, history_compactable=history_compactable,
                           historical=historical, aware=aware, inspection=inspection,
                           automatic=automatic, execution_context=execution_context,
                           content=user_content(model, prompt, image, image_settings, run_stats))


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


async def full_document_reference(descriptor):
    if descriptor is None:
        return None
    execution_events.stage("documents")
    extracted = await asyncio.to_thread(documents.extract_documents, documents.descriptor_path(descriptor))
    return context.file_reference(extracted)


def _fingerprint_files(memory_enabled, seed, files, agent_config):
    fingerprint = memory.fingerprint(memory_enabled, seed)
    if files is None:
        return fingerprint
    if not isinstance(files, dict):
        return float("nan")
    file_fingerprint = documents.document_fingerprint(documents.descriptor_path(files))
    if isinstance(file_fingerprint, float):
        return float("nan")
    if agent_config is not None and not isinstance(agent_config, dict):
        return float("nan")
    rag_config = (agent_config or {}).get("rag_config")
    if rag_config is None:
        return fingerprint, file_fingerprint
    if not isinstance(rag_config, dict) or not isinstance(rag_config.get("embedding_model_path"), str):
        return float("nan")
    model_fingerprint = documents.model_fingerprint(rag_config["embedding_model_path"])
    if isinstance(model_fingerprint, float):
        return float("nan")
    return (fingerprint, file_fingerprint, model_fingerprint,
            rag_config.get("device"), rag_config.get("top_k"))


async def fingerprint_files(memory_enabled, seed, files, agent_config):
    return await asyncio.to_thread(_fingerprint_files, memory_enabled, seed, files, agent_config)
