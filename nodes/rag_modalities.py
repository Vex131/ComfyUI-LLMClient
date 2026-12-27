"""Optional modality settings normalized by the existing RAG coordinator."""
import asyncio
from comfy_api.latest import io
from ..services import documents as rag

LLMDocumentRagConfigType = io.Custom("LLM_DOCUMENT_RAG_CONFIG")
LLMImageRagConfigType = io.Custom("LLM_IMAGE_RAG_CONFIG")
LLMVideoRagConfigType = io.Custom("LLM_VIDEO_RAG_CONFIG")
LLMVisualRagConfigType = io.Custom("LLM_VISUAL_RAG_CONFIG")
LLMAudioRagConfigType = io.Custom("LLM_AUDIO_RAG_CONFIG")


class LLMDocumentRagConfig(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        options = [io.DynamicCombo.Option(rag.DIRECT_MODEL, [
            io.String.Input("embedding_model_path", default="",
                            tooltip="Existing local Sentence Transformers model folder."),
        ])]
        options.extend(io.DynamicCombo.Option(name, []) for name in rag.model_options()
                       if name != rag.DIRECT_MODEL)
        return io.Schema(node_id="LLMDocumentRagConfig", display_name="LLM Document RAG Config",
                         category="LLM Client", inputs=[
                              io.DynamicCombo.Input("embedding_model", options=options,
                                                    tooltip="Text embedding preset or existing local model. Use the single download action to install explicitly; construction never downloads."),
                              io.Combo.Input("device", options=["GPU", "CPU"], default="GPU",
                                             tooltip="Execution device for document embeddings, subject to server policy; separate from generation."),
                             io.DynamicCombo.Input("embedding_config", optional=True, options=[
                                 io.DynamicCombo.Option("model-default", []),
                                 io.DynamicCombo.Option("custom", [
                                      io.String.Input("execution_profile", default="", optional=True,
                                                      tooltip="Trusted operator execution profile for text embedding; leave empty for model defaults."),
                                 ]),
                              ], tooltip="Optional trusted embedding execution settings, not generation sampling."),
                              io.Int.Input("chunk_size", default=800, min=64, max=16000,
                                           tooltip="Target passage size in extracted-text characters, preserving existing chunking defaults."),
                              io.Int.Input("chunk_overlap", default=150, min=0, max=2000, advanced=True,
                                           tooltip="Overlapping extracted characters between passages; must be smaller than chunk size."),
                          ], outputs=[LLMDocumentRagConfigType.Output("document_rag",
                                      tooltip="Connect to LLM RAG Config document_rag; content comes from Generate files.")])

    @classmethod
    async def fingerprint_inputs(cls, embedding_model=None, **kwargs):
        if not isinstance(embedding_model, dict):
            return float("nan")
        def fingerprint():
            try:
                path = rag.resolve_model(embedding_model["embedding_model"],
                                         embedding_model.get("embedding_model_path", ""))
                return rag.model_fingerprint(path)
            except (KeyError, OSError, ValueError):
                return float("nan")
        return await asyncio.to_thread(fingerprint)

    @classmethod
    def execute(cls, embedding_model, device="GPU", embedding_config=None,
                chunk_size=800, chunk_overlap=150):
        if type(chunk_size) is not int or type(chunk_overlap) is not int or not 64 <= chunk_size <= 16000 or not 0 <= chunk_overlap <= 2000 or chunk_overlap >= chunk_size:
            raise ValueError("Invalid document chunk settings.")
        model_path = rag.resolve_model(embedding_model["embedding_model"],
                                       embedding_model.get("embedding_model_path", ""))
        options = {}
        if embedding_config and embedding_config.get("embedding_config") == "custom":
            options = {key: embedding_config[key] for key in ("execution_profile",)
                       if embedding_config.get(key) and embedding_config[key] != "model-default"}
        return io.NodeOutput({"embedding_model_path": model_path, "device": device,
                              "embedding_config": options, "chunk_size": chunk_size,
                              "chunk_overlap": chunk_overlap})


class LLMImageRagConfig(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="LLMImageRagConfig", display_name="LLM Image RAG Config",
                         category="LLM Client", is_deprecated=True, inputs=[
                             io.String.Input("visual_model", default="openai/clip-vit-base-patch32",
                                             tooltip="Installed image/text profile; indexing does not download models."),
                          ], outputs=[LLMImageRagConfigType.Output("image_rag",
                                      tooltip="Connect to LLM RAG Config image_rag. Does not imply OCR or caption generation.")])

    @classmethod
    def execute(cls, visual_model="openai/clip-vit-base-patch32"):
        return io.NodeOutput({"visual_model": visual_model})


class LLMVideoRagConfig(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="LLMVideoRagConfig", display_name="LLM Video RAG Config",
                         category="LLM Client", is_deprecated=True, inputs=[
                             io.String.Input("visual_model", default="openai/clip-vit-base-patch32",
                                             tooltip="Installed image/text profile for sampled frames, not a temporal video encoder."),
                          ], outputs=[LLMVideoRagConfigType.Output("video_rag",
                                      tooltip="Connect to LLM RAG Config video_rag. Retrieves bounded sampled frames, not comprehensive temporal understanding.")])

    @classmethod
    def execute(cls, visual_model="openai/clip-vit-base-patch32"):
        return io.NodeOutput({"visual_model": visual_model})


def _media_inputs(modality):
    from ..services.retrieval.models import media_model_options
    options = [
        io.DynamicCombo.Option(name, [
            io.String.Input("model_path", default="",
                            tooltip="Existing server-local supported model directory; never a remote repository ID."),
        ] if name == rag.DIRECT_MODEL else [])
        for name in media_model_options(modality)
    ]
    return [
        io.DynamicCombo.Input("embedding_model", options=options,
                              tooltip="Installed compatible embedding preset or local directory. Downloads are explicit; execution never downloads."),
        io.Combo.Input("device", options=["GPU", "CPU"], default="GPU",
                       tooltip="Embedding execution device, subject to server admission and physical-device policy."),
    ]


def _media_config(embedding_model, model_path, modality, device, execution_profile):
    from ..services.retrieval.models import resolve_native_media_model
    if device not in ("CPU", "GPU"):
        raise ValueError("Embedding device must be GPU or CPU.")
    if not isinstance(execution_profile, str):
        raise ValueError("Invalid media execution profile.")
    if isinstance(embedding_model, dict):
        model_path = embedding_model.get("model_path", model_path)
        embedding_model = embedding_model.get("embedding_model")
    result = resolve_native_media_model(embedding_model, model_path, modality)
    execution = {"device": device}
    if execution_profile.strip():
        execution["execution_profile"] = execution_profile.strip()
    result[modality + "_execution"] = execution
    return result


class LLMVisualRagConfig(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LLMVisualRagConfig", display_name="LLM Visual RAG Config",
            category="LLM Client", inputs=[
                *_media_inputs("visual"),
                io.Boolean.Input("index_images", default=True,
                                 tooltip="Index supplied images. Independent of sampled video-frame indexing."),
                io.Boolean.Input("index_videos", default=False,
                                 tooltip="Index bounded sampled video frames, not temporal video understanding. Does not extract audio."),
                io.String.Input("execution_profile", default="", optional=True, advanced=True,
                                tooltip="Optional trusted operator execution profile; media precision remains model-default."),
            ],
            outputs=[LLMVisualRagConfigType.Output(
                "visual_rag", tooltip="Shared visual model for the enabled image/video modalities; connect to LLM RAG Config.")],
        )

    @classmethod
    def execute(cls, embedding_model, device="GPU", index_images=True,
                index_videos=False, execution_profile="", model_path=""):
        if type(index_images) is not bool or type(index_videos) is not bool:
            raise ValueError("Visual indexing controls must be true or false.")
        if not (index_images or index_videos):
            raise ValueError("Enable index_images or index_videos, or disconnect Visual RAG.")
        result = _media_config(embedding_model, model_path, "visual", device, execution_profile)
        result.update(index_images=index_images, index_videos=index_videos)
        return io.NodeOutput(result)

    @classmethod
    async def fingerprint_inputs(cls, **kwargs):
        return await _media_fingerprint(cls, kwargs)


async def _media_fingerprint(cls, kwargs):
    def fingerprint():
        from ..services.retrieval.models import DEFAULT_REGISTRY, native_media_registry
        from ..services.retrieval.multimodal import MediaEmbeddingEngine
        config = cls.execute(**kwargs).result[0]
        registry = native_media_registry(DEFAULT_REGISTRY, config.get("native_media_models", {}))
        model = config.get("visual_model", config.get("audio_model"))
        return MediaEmbeddingEngine(registry=registry).compatibility_identity(model)
    try:
        return await asyncio.to_thread(fingerprint)
    except (KeyError, TypeError, ValueError, OSError):
        return float("nan")


class LLMAudioRagConfig(io.ComfyNode):
    """Historical raw-ID schema retained for editor and API-prompt compatibility."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LLMAudioRagConfig", display_name="LLM Audio RAG Config",
            category="LLM Client", is_deprecated=True, inputs=[
                io.String.Input("audio_model", default="laion/clap-htsat-unfused",
                                tooltip="Legacy installed CLAP profile. Use the current Audio RAG node for model selection."),
            ], outputs=[LLMAudioRagConfigType.Output(
                "audio_rag", tooltip="Legacy audio embedding settings for the RAG coordinator.")])

    @classmethod
    def execute(cls, audio_model="laion/clap-htsat-unfused"):
        return io.NodeOutput({"audio_model": audio_model})


class LLMAudioRagConfigV2(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="LLMAudioRagConfigV2", display_name="LLM Audio RAG Config",
                         category="LLM Client", inputs=[
                             *_media_inputs("audio"),
                             io.String.Input("execution_profile", default="", optional=True, advanced=True,
                                             tooltip="Optional trusted operator profile. Embeddings are not speech transcription."),
                          ], outputs=[LLMAudioRagConfigType.Output("audio_rag",
                                      tooltip="Connect to LLM RAG Config audio_rag. Embedding retrieval is separate from direct audio and transcription.")])

    @classmethod
    def execute(cls, embedding_model, device="GPU",
                execution_profile="", model_path=""):
        return io.NodeOutput(_media_config(
            embedding_model, model_path, "audio", device, execution_profile))

    @classmethod
    async def fingerprint_inputs(cls, **kwargs):
        return await _media_fingerprint(cls, kwargs)
