"""Native audio preparation settings; never implies provider audio support."""
from comfy_api.latest import io

from ..services.audio_config import resolve_audio_config

LLMAudioConfigType = io.Custom("LLM_AUDIO_CONFIG")


class LLMAudioConfig(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LLMAudioConfig", display_name="LLM Audio Config", category="LLM Client",
            description="Direct audio preparation only. Current generation adapters do not transport audio; use Audio RAG for supported retrieval.",
            inputs=[
                io.Float.Input("max_duration", default=120.0, min=0.01, max=3600.0,
                               tooltip="Maximum duration per native audio item in seconds. Oversized inputs fail; they are not silently truncated."),
                io.Combo.Input("channels", options=["preserve", "mono"], default="preserve",
                               tooltip="Preserve original channels, or explicitly mix down to mono. Original sample rate is retained. Retrieval applies its separate embedding preparation."),
            ],
            outputs=[LLMAudioConfigType.Output(
                "audio_config", tooltip="Connect to LLM Model Config, not RAG Config. Does not enable unsupported generation-provider audio transport.")],
        )

    @classmethod
    def execute(cls, max_duration=120.0, channels="preserve"):
        return io.NodeOutput(resolve_audio_config(
            {"max_duration": max_duration, "channels": channels}).as_dict())
