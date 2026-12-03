import asyncio

from comfy_api.latest import io

from ..services import documents as rag

LLMDocumentsType = io.Custom("LLM_DOCUMENTS")
LLMRagConfigType = io.Custom("LLM_RAG_CONFIG")


class LoadDocuments(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LLMLoadDocuments",
            display_name="Load Files",
            category="LLM Client",
            inputs=[
                io.String.Input("file_path", default="", optional=True, tooltip="File or folder on the ComfyUI server; use upload buttons for local files. Generate sends full extracted text and source IDs to the provider unless configured for RAG, which sends retrieved passages and source IDs."),
                io.String.Input("document_path", optional=True, advanced=True,
                                tooltip="Legacy API alias for file_path."),
            ],
            outputs=[LLMDocumentsType.Output("files", tooltip="Connect to LLM Generate.")],
        )

    @classmethod
    async def fingerprint_inputs(cls, file_path=None, document_path=None, **kwargs):
        path = rag.compatible_value(file_path, document_path, "file_path", "document_path")
        if path is None:
            return float("nan")
        return await asyncio.to_thread(rag.document_fingerprint, path)

    @classmethod
    def execute(cls, file_path=None, document_path=None, **kwargs):
        return io.NodeOutput({"file_path": rag.compatible_value(file_path, document_path, "file_path", "document_path")})


class LLMRagConfig(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        options = [io.DynamicCombo.Option(rag.DIRECT_MODEL, [
            io.String.Input("embedding_model_path", default="",
                            tooltip="Directory containing a local Sentence Transformers model."),
        ])]
        options.extend(io.DynamicCombo.Option(name, []) for name in rag.model_options()
                       if name != rag.DIRECT_MODEL)
        return io.Schema(
            node_id="LLMRagConfig",
            display_name="LLM RAG Config",
            category="LLM Client",
            inputs=[
                io.DynamicCombo.Input("embedding_model", options=options,
                                      tooltip="Preset sizes are approximate download sizes."),
                io.Int.Input("top_k", default=5, min=1, max=20,
                             tooltip="Maximum document passages returned for each search."),
                io.Combo.Input("device", options=["GPU", "CPU"], default="GPU",
                               tooltip="Device used to compute document and query embeddings."),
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
    def execute(cls, embedding_model, top_k=5, device="GPU"):
        model_path = rag.resolve_model(embedding_model["embedding_model"],
                                       embedding_model.get("embedding_model_path", ""))
        return io.NodeOutput({"embedding_model_path": model_path, "top_k": top_k, "device": device})
