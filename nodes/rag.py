import asyncio

from comfy_api.latest import io

from ..services import documents as rag
from .rag_modalities import (LLMDocumentRagConfigType, LLMImageRagConfigType, LLMVisualRagConfigType,
                             LLMVideoRagConfigType, LLMAudioRagConfigType)

LLMDocumentsType = io.Custom("LLM_DOCUMENTS")
LLMRagConfigType = io.Custom("LLM_RAG_CONFIG")
LLMMediaSourcesType = io.Custom("LLM_MEDIA_SOURCES")
LLMProviderType = io.Custom("LLM_PROVIDER")
LLMModelConfigType = io.Custom("LLM_MODEL_CONFIG")


def _verification_controls():
    return [
        io.String.Input("verification_instruction", default="", multiline=True, optional=True,
                        tooltip="Optional information-need instructions, not a universal factual-entailment rule."),
        io.Int.Input("verification_candidates", default=16, min=1, max=32,
                     tooltip="Maximum retrieved text candidates assessed in one bounded verification call."),
        io.Combo.Input("evidence_selection", options=["broad", "support_or_contradict", "support_only", "classify_only"],
                       default="broad",
                        tooltip="Choose accepted classifications. Empty accepted evidence remains empty; failures stop the request."),
        io.Combo.Input("evidence_policy", options=["classification", "strict"],
                       default="classification", optional=True,
                       tooltip="Classification preserves existing workflows. Strict requires meaningful exact source quotes for supporting and contradictory evidence; it validates text grounding, not factual truth."),
    ]


def _storage_options():
    return [
        io.DynamicCombo.Option("default", []),
        io.DynamicCombo.Option("approved", [
            io.String.Input("location", default="",
                            tooltip="Operator-approved storage location ID on the ComfyUI server, not a path on the browser computer."),
        ]),
        io.DynamicCombo.Option("custom", [
            io.String.Input("path", default="",
                            tooltip="Absolute server-side directory inside an operator-approved storage root. Unavailable drives fail; retrieval never falls back to another drive."),
        ]),
    ]


def _persistent_storage():
    return io.DynamicCombo.Input(
        "storage", options=_storage_options(),
        tooltip="Use the global retrieval directory, an approved named drive, or a permitted custom server path. Persistent text and vectors are unencrypted.")


def _reranker_options():
    from ..services.retrieval.models import ModelRegistry
    registry = ModelRegistry().refresh()
    installed = [p.id for p in registry.profiles.values() if p.kind == "reranking" and p.path]
    return list(dict.fromkeys(["bge-reranker-v2-m3", *installed]))


class LoadDocuments(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LLMLoadDocuments",
            display_name="Load Files",
            category="LLM Client",
            inputs=[
                io.String.Input("file_path", default="", optional=True,
                                tooltip="File or mixed folder on the ComfyUI server, or use the upload buttons. Generate routes documents/images directly unless their RAG modality is configured; unconfigured folder video/audio stays metadata-only."),
            ],
            outputs=[LLMDocumentsType.Output("files", tooltip="General attachment collection for Generate files: documents, images, videos, audio and a bounded unsupported-file inventory. This node performs no extraction or inference.")],
        )

    @classmethod
    async def fingerprint_inputs(cls, file_path=None):
        if file_path is None:
            return float("nan")
        from ..services.retrieval.native_media import file_sources_fingerprint
        return await asyncio.to_thread(file_sources_fingerprint, file_path)

    @classmethod
    def execute(cls, file_path=None):
        return io.NodeOutput({"file_path": file_path})


class LLMRagConfig(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        options = [io.DynamicCombo.Option(rag.DIRECT_MODEL, [
            io.String.Input("embedding_model_path", default="",
                            tooltip="Folder on the ComfyUI server containing an existing Sentence Transformers embedding model. Used when the custom/local model option is selected; this is not the generation model."),
        ])]
        options.extend(io.DynamicCombo.Option(name, []) for name in rag.model_options()
                       if name != rag.DIRECT_MODEL)
        return io.Schema(
            node_id="LLMRagConfig",
            display_name="LLM RAG Config (Legacy)",
            category="LLM Client",
            is_deprecated=True,
            inputs=[
                io.DynamicCombo.Input("embedding_model", options=options, optional=True,
                                      tooltip="Local model used to turn document passages and search queries into embeddings for matching. Choose a preset and use the download button if needed, or supply a local model folder. Listed sizes are approximate download sizes."),
                io.Int.Input("top_k", default=5, min=1, max=20,
                             tooltip="Maximum selected evidence items per search: passages for text-only retrieval, or shared text/media evidence for mixed collections. Not the number of source files."),
                io.Combo.Input("device", options=["GPU", "CPU"], default="GPU",
                               tooltip="Where the local embedding model runs: GPU uses graphics memory and CPU uses system memory. This setting does not change where your generation model runs."),
                io.DynamicCombo.Input("embedding_config", optional=True, options=[
                    io.DynamicCombo.Option("model-default", []),
                    io.DynamicCombo.Option("custom", [
                        io.String.Input("execution_profile", default="", optional=True,
                                        tooltip="Optional trusted operator execution profile name."),
                    ]),
                ], tooltip="Optional embedding execution settings, separate from generation."),
                io.DynamicCombo.Input("retrieval", optional=True, options=[
                    io.DynamicCombo.Option("semantic", []),
                    io.DynamicCombo.Option("lexical", []),
                    io.DynamicCombo.Option("hybrid", []),
                    io.DynamicCombo.Option("hybrid_rerank", [
                        io.Combo.Input("reranking_model", options=_reranker_options(),
                                       default="bge-reranker-v2-m3",
                                       tooltip="Discovered local reranker profile. Must be installed explicitly; search never downloads weights."),
                        io.Combo.Input("reranking_precision", options=["model-default", "bf16", "fp32", "fp16"],
                                       default="model-default",
                                       tooltip="Reranker precision, subject to operator policy. Explicit bf16 and fp16 require CUDA; model-default uses the configured default."),
                        io.String.Input("reranking_instruction", default="", optional=True, multiline=True,
                                         tooltip="Optional custom reranking instruction for Qwen rerankers only. Leave empty to use the model default."),
                        io.Combo.Input("reranking_device", options=["inherit", "model-default", "CPU", "GPU"], default="inherit",
                                       tooltip="Inherit the embedding device for legacy behavior, or select a separate device or provider default."),
                        io.String.Input("reranking_execution_profile", default="", optional=True,
                                        tooltip="Optional trusted operator execution profile for reranking."),
                    ]),
                ], tooltip="Semantic matches meaning; lexical matches terms; hybrid fuses ranks. Hybrid rerank additionally scores candidates with a local relevance model."),
                io.DynamicCombo.Input("persistence", optional=True, options=[
                    io.DynamicCombo.Option("ephemeral", []),
                    io.DynamicCombo.Option("automatic", [_persistent_storage()]),
                    io.DynamicCombo.Option("collection", [
                        io.String.Input("collection_name", default="",
                                        tooltip="Native collection name. Extracted text and vectors persist until explicitly deleted; API namespaces remain separate."),
                        _persistent_storage(),
                    ]),
                ], tooltip="Ephemeral retains no retrieval database. Automatic explicitly retains reusable derived indexes; collection retains managed source text and indexes."),
                io.Int.Input("chunk_size", default=800, min=64, max=16000, optional=True, advanced=True,
                             tooltip="Target extracted-text characters per passage. Paragraph and sentence boundaries are preferred; the model token limit is enforced separately."),
                io.Int.Input("chunk_overlap", default=150, min=0, max=2000, optional=True, advanced=True,
                             tooltip="Maximum overlapping extracted-text characters between passages. Must be smaller than chunk_size."),
                io.Int.Input("candidate_count", default=40, min=1, max=200, optional=True, advanced=True,
                             tooltip="Candidates per lexical and semantic stage before rank fusion and optional reranking."),
                io.Int.Input("context_bytes", default=16000, min=256, max=100000, optional=True, advanced=True,
                             tooltip="Text-only: maximum UTF-8 passage text. Mixed retrieval: shared serialized text/media evidence budget, including metadata. Whole evidence items are omitted when they do not fit."),
                io.Int.Input("neighbor_count", default=0, min=0, max=3, optional=True, advanced=True,
                              tooltip="Adjacent passages to consider on each side of a retrieved hit, within the same source section and context budget."),
                io.Int.Input("context_tokens", default=4096, min=1, max=32768, optional=True, advanced=True,
                               tooltip="Passage token budget using the embedding tokenizer, or conservative UTF-8 byte units for lexical-only retrieval. This is not the generation model's tokenizer."),
                io.Boolean.Input("exact_phrase", default=False, optional=True, advanced=True,
                                 tooltip="Require the complete query phrase in returned text passages."),
                io.DynamicCombo.Input("cosine_filter", optional=True, options=[
                    io.DynamicCombo.Option("disabled", []),
                    io.DynamicCombo.Option("enabled", [
                        io.Float.Input("relevance_threshold", default=0.0, min=-1.0, max=1.0,
                                       tooltip="Minimum cosine similarity for semantic candidates, not a relevance or factual-truth probability."),
                    ]),
                ], tooltip="Optional cosine similarity minimum for semantic candidates; not a reranker or truth score. Unavailable for lexical-only search."),
                io.DynamicCombo.Input("verification", optional=True, options=[
                    io.DynamicCombo.Option("disabled", []),
                    io.DynamicCombo.Option("profile", [
                        io.String.Input("profile", default="", tooltip="Explicit trusted verification profile; never uses the generation model implicitly."),
                        *_verification_controls(),
                    ]),
                    io.DynamicCombo.Option("native", [
                        io.String.Input("resource_profile", default="",
                                        tooltip="Operator-isolated resource profile approving this exact verification provider/model."),
                        LLMProviderType.Input("verification_model",
                                              tooltip="Separate explicitly selected verification provider/model; never inherits Generate's model."),
                        LLMModelConfigType.Input("verification_model_config",
                                                 tooltip="Separate text generation limits and sampling for verification."),
                        *_verification_controls(),
                    ]),
                ], tooltip="Optional separate text verification. Failures stop retrieval; successful rejection can return no text. Media verification is unsupported."),
                LLMMediaSourcesType.Input("media_sources", optional=True,
                                          tooltip="Optional typed image, video or PCM WAV sources from LLM Media Sources. Existing files sockets retain document-only behavior."),
                io.String.Input("visual_model", default="openai/clip-vit-base-patch32", optional=True, advanced=True,
                                tooltip="Installed registered image/text embedding profile for images and sampled video frames. Not a temporal video encoder."),
                io.String.Input("audio_model", default="laion/clap-htsat-unfused", optional=True, advanced=True,
                                tooltip="Installed registered audio/text embedding profile. Audio similarity is distinct from speech transcription."),
                io.Int.Input("media_limit", default=4, min=1, max=16, optional=True, advanced=True,
                              tooltip="Maximum distinct retrieved media assets included as authorized references, not inline base64 payloads."),
                io.Int.Input("lexical_candidates", default=0, min=0, max=200, optional=True, advanced=True,
                             tooltip="Lexical shortlist size. Zero inherits candidate_count; cannot exceed operator candidate limits."),
                io.Int.Input("semantic_candidates", default=0, min=0, max=200, optional=True, advanced=True,
                             tooltip="Semantic shortlist size. Zero inherits candidate_count; independent of final evidence count."),
                io.Int.Input("rerank_candidates", default=0, min=0, max=200, optional=True, advanced=True,
                              tooltip="Maximum fused primary candidates reranked once. Zero inherits candidate_count; verification and final context budgets remain separate."),
                LLMDocumentRagConfigType.Input("document_rag", optional=True,
                                               tooltip="Optional document extraction, text embedding and chunk settings; overrides legacy document controls."),
                LLMImageRagConfigType.Input("image_rag", optional=True,
                                            tooltip="Enable shared image indexing for supplied image and file sources with this visual embedding model."),
                LLMVideoRagConfigType.Input("video_rag", optional=True,
                                            tooltip="Enable bounded sampled-video retrieval; uses the shared visual embedding runtime."),
                LLMAudioRagConfigType.Input("audio_rag", optional=True,
                                            tooltip="Enable audio embedding retrieval for supplied audio; does not imply transcription or direct audio inference."),
            ],
            outputs=[LLMRagConfigType.Output("rag_config", tooltip="Connect to LLM Agent Config to search files. Retrieved passages and source IDs are sent to the generation provider.")],
        )

    @classmethod
    async def fingerprint_inputs(cls, embedding_model=None, **kwargs):
        if not isinstance(embedding_model, dict):
            return float("nan")
        return await asyncio.to_thread(cls._fingerprint_model, embedding_model)

    @staticmethod
    def _fingerprint_model(embedding_model):
        try:
            path = rag.resolve_model(embedding_model["embedding_model"],
                                     embedding_model.get("embedding_model_path", ""))
            return rag.model_fingerprint(path)
        except (KeyError, OSError, ValueError):
            return float("nan")

    @classmethod
    def execute(cls, embedding_model=None, top_k=5, device="GPU", retrieval=None, persistence=None,
                chunk_size=800, chunk_overlap=150, candidate_count=40,
                context_bytes=16000, neighbor_count=0, context_tokens=4096,
                media_sources=None, visual_model="openai/clip-vit-base-patch32",
                audio_model="laion/clap-htsat-unfused", media_limit=4,
                embedding_config=None, exact_phrase=False, cosine_filter=None, verification=None,
                 lexical_candidates=0, semantic_candidates=0, rerank_candidates=0,
                 document_rag=None, image_rag=None, video_rag=None, audio_rag=None):
        if document_rag is not None and (not isinstance(document_rag, dict)
                or not {"chunk_size", "chunk_overlap"} <= set(document_rag)
                or set(document_rag) - {"chunk_size", "chunk_overlap", "embedding_model_path", "device", "embedding_config"}):
            raise ValueError("Invalid modality RAG config.")
        for value, model, execution in ((image_rag, "visual_model", "visual_execution"),
                                       (video_rag, "visual_model", "visual_execution"),
                                       (audio_rag, "audio_model", "audio_execution")):
            if value is not None and (not isinstance(value, dict) or model not in value
                    or set(value) - {model, execution, "native_media_models"}):
                raise ValueError("Invalid modality RAG config.")
        if document_rag is not None:
            chunk_size = document_rag["chunk_size"]
            chunk_overlap = document_rag["chunk_overlap"]
        if image_rag is not None and video_rag is not None and image_rag["visual_model"] != video_rag["visual_model"]:
            raise ValueError("Image and video RAG must use the same visual model.")
        if image_rag is not None and video_rag is not None:
            for key in ("visual_execution", "native_media_models"):
                if image_rag.get(key) != video_rag.get(key):
                    raise ValueError("Legacy image/video RAG execution settings conflict; align their device and execution profile before converting to Visual RAG.")
        if image_rag is not None or video_rag is not None:
            visual_model = (image_rag or video_rag)["visual_model"]
        if audio_rag is not None:
            audio_model = audio_rag["audio_model"]
        if document_rag is not None and "embedding_model_path" in document_rag:
            model_path = document_rag["embedding_model_path"]
        elif (document_rag is None and any(value is not None for value in (image_rag, video_rag, audio_rag))
              and (embedding_model is None or embedding_model == {
                  "embedding_model": rag.DIRECT_MODEL, "embedding_model_path": ""})):
            # A media-only graph must not require an unrelated text model.
            model_path = ""
        elif isinstance(embedding_model, dict):
            model_path = rag.resolve_model(embedding_model["embedding_model"],
                                           embedding_model.get("embedding_model_path", ""))
        else:
            raise ValueError("Connect LLM Document RAG Config or select a legacy embedding model.")
        if document_rag is not None and "device" in document_rag:
            device = document_rag["device"]
        config = {"embedding_model_path": model_path, "top_k": top_k, "device": device}
        for value in (image_rag, video_rag, audio_rag):
            if value is None:
                continue
            for field in ("visual_execution", "audio_execution"):
                if field in value:
                    config[field] = value[field]
            for key, profile in value.get("native_media_models", {}).items():
                profiles = config.setdefault("native_media_models", {})
                if key in profiles and profiles[key] != profile:
                    raise ValueError("Conflicting native media model profiles.")
                profiles[key] = profile
        modalities = [name for name, value in (("document", document_rag), ("image", image_rag),
                                                 ("video", video_rag), ("audio", audio_rag))
                      if value is not None]
        if (modalities and document_rag is None and isinstance(embedding_model, dict)
                and model_path):
            # An explicitly retained legacy text model means historical document
            # retrieval remains enabled alongside newly attached media settings.
            modalities.insert(0, "document")
        if modalities:
            config["native_modalities"] = modalities
        if retrieval is not None:
            retrieval = dict(retrieval)
            if not retrieval.get("reranking_execution_profile"):
                retrieval.pop("reranking_execution_profile", None)
            config["retrieval"] = retrieval
        if persistence is not None:
            config["persistence"] = persistence
        config.update(chunk_size=chunk_size, chunk_overlap=chunk_overlap,
                        candidate_count=candidate_count, context_bytes=context_bytes,
                         neighbor_count=neighbor_count, context_tokens=context_tokens,
                          exact_phrase=exact_phrase)
        for name, value in (("lexical_candidates", lexical_candidates),
                            ("semantic_candidates", semantic_candidates),
                            ("rerank_candidates", rerank_candidates)):
            if type(value) is not int or not 0 <= value <= 200:
                raise ValueError("Invalid " + name + ".")
            if value:
                config[name] = value
        if embedding_config and embedding_config.get("embedding_config") == "custom":
            options = {key: embedding_config[key] for key in ("execution_profile",)
                       if embedding_config.get(key) and embedding_config[key] != "model-default"}
            if options:
                config["embedding_config"] = options
        if document_rag is not None and "embedding_config" in document_rag:
            config.pop("embedding_config", None)
            if document_rag["embedding_config"]:
                config["embedding_config"] = document_rag["embedding_config"]
        if cosine_filter and cosine_filter.get("cosine_filter") == "enabled":
            config["relevance_threshold"] = cosine_filter["relevance_threshold"]
        if verification and verification.get("verification") in ("profile", "native"):
            accepted = {
                "broad": ["supporting", "contradictory", "contextual"],
                "support_or_contradict": ["supporting", "contradictory"],
                "support_only": ["supporting"],
                "classify_only": ["supporting", "contradictory", "contextual", "topically_related", "unrelated", "ambiguous"],
            }
            policy = verification.get("evidence_selection", "broad")
            if policy not in accepted:
                raise ValueError("Invalid evidence selection policy.")
            assessment = {
                "max_candidates": verification.get("verification_candidates", 16),
                "accepted_classes": accepted[policy],
                "evidence_policy": verification.get("evidence_policy", "classification"),
            }
            if verification.get("verification_instruction"):
                assessment["instruction"] = verification["verification_instruction"]
            if verification["verification"] == "profile":
                assessment["profile"] = verification.get("profile", "")
            else:
                assessment.update(resource_profile=verification["resource_profile"],
                                  model=verification["verification_model"],
                                  model_config=verification["verification_model_config"])
            config["verification"] = assessment
        if media_sources is not None:
            config.update(media_sources=media_sources, visual_model=visual_model,
                          audio_model=audio_model, media_limit=media_limit)
        elif image_rag is not None or video_rag is not None or audio_rag is not None:
            config.update(visual_model=visual_model, audio_model=audio_model, media_limit=media_limit)
        from ..services.retrieval.native import normalize_config
        normalize_config(config)
        return io.NodeOutput(config)


class LLMRagConfigV2(io.ComfyNode):
    """Compact coordinator; the original node remains available for old graphs."""

    @classmethod
    def define_schema(cls):
        legacy = LLMRagConfig.define_schema()
        fields = {field.id: field for field in legacy.inputs}
        names = (
            "document_rag", "image_rag", "video_rag", "audio_rag",
            "top_k", "retrieval", "persistence",
            "candidate_count", "context_bytes", "neighbor_count", "context_tokens",
            "media_limit", "lexical_candidates", "semantic_candidates", "rerank_candidates",
        )
        return io.Schema(
            node_id="LLMRagConfigV2",
            display_name="LLM RAG Config",
            category="LLM Client",
            is_deprecated=True,
            inputs=[fields[name] for name in names],
            outputs=[LLMRagConfigType.Output(
                "rag_config", tooltip="Connect to LLM Agent Config to search the enabled modalities.")],
        )

    @classmethod
    def execute(cls, document_rag=None, image_rag=None, video_rag=None, audio_rag=None,
                top_k=5, retrieval=None, persistence=None, candidate_count=40,
                context_bytes=16000, neighbor_count=0, context_tokens=4096,
                media_limit=4, lexical_candidates=0, semantic_candidates=0,
                rerank_candidates=0):
        if all(value is None for value in (document_rag, image_rag, video_rag, audio_rag)):
            raise ValueError("Connect at least one document, image, video, or audio RAG config.")
        return LLMRagConfig.execute(
            document_rag=document_rag, image_rag=image_rag, video_rag=video_rag,
            audio_rag=audio_rag, top_k=top_k, retrieval=retrieval,
            persistence=persistence, candidate_count=candidate_count,
            context_bytes=context_bytes, neighbor_count=neighbor_count,
            context_tokens=context_tokens, media_limit=media_limit,
            lexical_candidates=lexical_candidates, semantic_candidates=semantic_candidates,
            rerank_candidates=rerank_candidates,
        )


class LLMRagConfigV3(io.ComfyNode):
    """Normal coordinator; historical socket contracts remain registered."""

    @classmethod
    def define_schema(cls):
        legacy = LLMRagConfig.define_schema()
        fields = {field.id: field for field in legacy.inputs}
        names = (
            "audio_rag", "top_k", "retrieval", "persistence",
            "candidate_count", "context_bytes", "neighbor_count", "context_tokens",
            "media_limit", "lexical_candidates", "semantic_candidates", "rerank_candidates",
        )
        return io.Schema(
            node_id="LLMRagConfigV3", display_name="LLM RAG Config", category="LLM Client",
            inputs=[
                fields["document_rag"],
                LLMVisualRagConfigType.Input("visual_rag", optional=True,
                                            tooltip="Optional shared image/video embedding settings; content enters through Generate."),
                *[fields[name] for name in names],
            ],
            outputs=[LLMRagConfigType.Output("rag_config", tooltip="Connect to LLM Agent Config.")],
        )

    @classmethod
    def execute(cls, document_rag=None, visual_rag=None, audio_rag=None, **kwargs):
        image = video = None
        if visual_rag is not None:
            if (not isinstance(visual_rag, dict) or "visual_model" not in visual_rag
                    or set(visual_rag) - {"visual_model", "visual_execution", "native_media_models",
                                         "index_images", "index_videos"}):
                raise ValueError("Invalid Visual RAG config.")
            images, videos = visual_rag.get("index_images"), visual_rag.get("index_videos")
            if type(images) is not bool or type(videos) is not bool or not (images or videos):
                raise ValueError("Enable index_images or index_videos, or disconnect Visual RAG.")
            shared = {key: value for key, value in visual_rag.items()
                      if key not in ("index_images", "index_videos")}
            image = shared if images else None
            video = shared if videos else None
        if "image_rag" in kwargs or "video_rag" in kwargs:
            raise ValueError("Use visual_rag on this coordinator; retain V2 for legacy image/video sockets.")
        return LLMRagConfigV2.execute(
            document_rag=document_rag, image_rag=image, video_rag=video,
            audio_rag=audio_rag, **kwargs)


class LLMMediaSources(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LLMMediaSources",
            display_name="LLM Media Sources",
            category="LLM Client",
            is_deprecated=True,
            inputs=[
                io.String.Input("source_path", default="",
                                tooltip="Image, video, PCM WAV file or bounded folder on the ComfyUI server. Original files are referenced in place; symlinks and junctions are rejected."),
                io.String.Input("annotation", default="", optional=True, multiline=True,
                                tooltip="Optional human annotation indexed as untrusted associated text, never represented as original OCR or transcription."),
            ],
            outputs=[LLMMediaSourcesType.Output(
                "media_sources", tooltip="Typed media source descriptor for LLM RAG Config. Does not change Load Files or Generate image/video sockets.")],
        )

    @classmethod
    async def fingerprint_inputs(cls, source_path="", annotation=""):
        from ..services.retrieval.native_media import source_fingerprint
        return await asyncio.to_thread(source_fingerprint, source_path, annotation)

    @classmethod
    def execute(cls, source_path, annotation=""):
        if not isinstance(source_path, str) or not source_path.strip() or not isinstance(annotation, str):
            raise ValueError("Select a media source path.")
        return io.NodeOutput({"source_path": source_path, "annotation": annotation})
