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
                             tooltip="Maximum matching document passages returned for each search, not the number of files. Higher values give the agent more context but send more text to the generation provider."),
                io.Combo.Input("device", options=["GPU", "CPU"], default="GPU",
                               tooltip="Where the local embedding model runs: GPU uses graphics memory and CPU uses system memory. This setting does not change where your generation model runs."),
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
