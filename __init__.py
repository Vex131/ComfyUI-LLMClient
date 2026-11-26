from typing_extensions import override

from comfy_api.latest import ComfyExtension, io

# Retain class exports for existing integrations; enumeration is centrally owned.
from .nodes.registry import (
    LLMAgent, LLMAgentConfig, LLMChat, LLMModelConfig, LLMContextManagement,
    LLMPatternExtract, LLMTypedPatternExtract, ComfyFreeModels, LLMProvider, LoadDocuments, LLMRagConfig,
    LLMUnload, LLMTextPreview, node_list,
)

WEB_DIRECTORY = "web"


class LLMClientExtension(ComfyExtension):
    @override
    async def on_load(self) -> None:
        from .services.platform import install

        install()
        from . import routes

    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return node_list()


async def comfy_entrypoint() -> LLMClientExtension:
    return LLMClientExtension()
