import asyncio

from comfy_api.latest import io

from ..services import documents as rag

LLMDocumentsType = io.Custom("LLM_DOCUMENTS")
LLMRagConfigType = io.Custom("LLM_RAG_CONFIG")
LLMMediaSourcesType = io.Custom("LLM_MEDIA_SOURCES")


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
                                tooltip="Path to a file or folder on the ComfyUI server. Use the upload buttons for files on your own computer. Generate sends extracted text and source IDs to the provider; Agent Config with RAG sends searched passages instead."),
            ],
            outputs=[LLMDocumentsType.Output("files", tooltip="Connect to Generate's files input to read these documents directly or search them with an attached RAG configuration.")],
        )

    @classmethod
    async def fingerprint_inputs(cls, file_path=None):
        if file_path is None:
            return float("nan")
        return await asyncio.to_thread(rag.document_fingerprint, file_path)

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
            display_name="LLM RAG Config",
            category="LLM Client",
            inputs=[
                io.DynamicCombo.Input("embedding_model", options=options,
                                      tooltip="Local model used to turn document passages and search queries into embeddings for matching. Choose a preset and use the download button if needed, or supply a local model folder. Listed sizes are approximate download sizes."),
                io.Int.Input("top_k", default=5, min=1, max=20,
                             tooltip="Maximum selected evidence items per search: passages for text-only retrieval, or shared text/media evidence for mixed collections. Not the number of source files."),
                io.Combo.Input("device", options=["GPU", "CPU"], default="GPU",
                               tooltip="Where the local embedding model runs: GPU uses graphics memory and CPU uses system memory. This setting does not change where your generation model runs."),
                io.DynamicCombo.Input("retrieval", optional=True, options=[
                    io.DynamicCombo.Option("semantic", []),
                    io.DynamicCombo.Option("lexical", []),
                    io.DynamicCombo.Option("hybrid", []),
                    io.DynamicCombo.Option("hybrid_rerank", [
                        io.Combo.Input("reranking_model", options=_reranker_options(),
                                       default="bge-reranker-v2-m3",
                                       tooltip="Discovered local reranker profile. Must be installed explicitly; search never downloads weights."),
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
                LLMMediaSourcesType.Input("media_sources", optional=True,
                                          tooltip="Optional typed image, video or PCM WAV sources from LLM Media Sources. Existing files sockets retain document-only behavior."),
                io.String.Input("visual_model", default="openai/clip-vit-base-patch32", optional=True, advanced=True,
                                tooltip="Installed registered image/text embedding profile for images and sampled video frames. Not a temporal video encoder."),
                io.String.Input("audio_model", default="laion/clap-htsat-unfused", optional=True, advanced=True,
                                tooltip="Installed registered audio/text embedding profile. Audio similarity is distinct from speech transcription."),
                io.Int.Input("media_limit", default=4, min=1, max=16, optional=True, advanced=True,
                             tooltip="Maximum distinct retrieved media assets included as authorized references, not inline base64 payloads."),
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
    def execute(cls, embedding_model, top_k=5, device="GPU", retrieval=None, persistence=None,
                chunk_size=800, chunk_overlap=150, candidate_count=40,
                context_bytes=16000, neighbor_count=0, context_tokens=4096,
                media_sources=None, visual_model="openai/clip-vit-base-patch32",
                audio_model="laion/clap-htsat-unfused", media_limit=4):
        model_path = rag.resolve_model(embedding_model["embedding_model"],
                                       embedding_model.get("embedding_model_path", ""))
        config = {"embedding_model_path": model_path, "top_k": top_k, "device": device}
        if retrieval is not None:
            config["retrieval"] = retrieval
        if persistence is not None:
            config["persistence"] = persistence
        config.update(chunk_size=chunk_size, chunk_overlap=chunk_overlap,
                       candidate_count=candidate_count, context_bytes=context_bytes,
                        neighbor_count=neighbor_count, context_tokens=context_tokens)
        if media_sources is not None:
            config.update(media_sources=media_sources, visual_model=visual_model,
                          audio_model=audio_model, media_limit=media_limit)
        from ..services.retrieval.native import normalize_config
        normalize_config(config)
        return io.NodeOutput(config)


class LLMMediaSources(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LLMMediaSources",
            display_name="LLM Media Sources",
            category="LLM Client",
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
