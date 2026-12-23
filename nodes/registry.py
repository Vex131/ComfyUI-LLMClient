"""Explicit V3 node catalog. Importing an unrelated class never registers it."""

from .agent_config import LLMAgentConfig
from .generate import LLMGenerate
from .config import LLMModelConfig
from .context import LLMContextManagement
from .extract import LLMPatternExtract, LLMTypedPatternExtract, LLMExtractOutput
from .free_models import ComfyFreeModels
from .provider import LLMProvider
from .rag import LoadDocuments, LLMRagConfig, LLMMediaSources
from .unload import LLMUnload
from .text_preview import LLMTextPreview
from .debug_config import LLMDebugConfig
from .video_config import LLMVideoConfig
from .image_config import LLMImageConfig


NODE_CLASSES = (
    LLMProvider,
    LLMModelConfig,
    LLMContextManagement,
    LLMGenerate,
    LLMAgentConfig,
    LoadDocuments,
    LLMRagConfig,
    LLMPatternExtract,
    LLMTypedPatternExtract,
    LLMUnload,
    ComfyFreeModels,
    LLMTextPreview,
    LLMDebugConfig,
    LLMVideoConfig,
    LLMImageConfig,
    LLMExtractOutput,
    LLMMediaSources,
)


def validate_nodes(classes):
    """Validate public schema IDs without registering arbitrary imported classes."""
    seen = set()
    result = []
    for cls in classes:
        identifier = cls.define_schema().node_id
        if not isinstance(identifier, str) or not identifier:
            raise ValueError("Node ID must be a nonempty string.")
        if identifier in seen:
            raise ValueError("Duplicate node ID: " + identifier)
        seen.add(identifier)
        result.append(cls)
    return result


def node_list():
    return validate_nodes(NODE_CLASSES)
