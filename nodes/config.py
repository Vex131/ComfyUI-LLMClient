from comfy_api.latest import io
from .video_config import LLMVideoConfigType
from .image_config import LLMImageConfigType
from .audio_config import LLMAudioConfigType
from ..services.audio_config import resolve_audio_config
from ..services.image_config import resolve_image_config
from ..services.video_config import resolve_video_config

LLMModelConfigType = io.Custom("LLM_MODEL_CONFIG")


class LLMModelConfig(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LLMModelConfig",
            display_name="LLM Model Config",
            category="LLM Client",
            inputs=[
                io.Float.Input(
                    "temperature",
                    default=-1.0,
                    min=-1.0,
                    max=4.0,
                    step=0.01,
                    tooltip="Control answer randomness: lower values favor predictable wording; higher values allow more variation. Default sends no value and uses the provider's setting. Reset returns to Default.",
                ),
                io.Boolean.Input("temperature_use_provider_default", default=True, optional=True,
                                 tooltip="Default sends no temperature value; turn off to send the numeric value. Managed by the compact temperature control."),
                io.Float.Input(
                    "top_p",
                    default=-1.0,
                    min=-1.0,
                    max=1.0,
                    step=0.01,
                    tooltip="Limit choices by their combined probability. Lower values narrow choices; 1 disables this filter. Default sends no value and uses the provider's setting. Reset returns to Default.",
                ),
                io.Boolean.Input("top_p_use_provider_default", default=True, optional=True,
                                 tooltip="Default sends no top_p value; turn off to send the numeric value. Managed by the compact top_p control."),
                io.Int.Input("top_k", default=-1, min=-1, max=1000,
                             tooltip="Limit each next-token choice to this many likely candidates. Default sends no value. An explicit -1 is sent as a number; some providers use it to disable this filter. Reset returns to Default."),
                io.Boolean.Input("top_k_use_provider_default", default=True, optional=True,
                                 tooltip="Default sends no top_k value; turn off to send the numeric value, including -1. Managed by the compact top_k control."),
                io.Boolean.Input("min_p_use_provider_default", default=True, optional=True,
                                 tooltip="Default sends no min_p value; turn off to send the numeric value. Managed by the compact min_p control."),
                io.Float.Input("min_p", default=0.05, min=0.0, max=1.0, step=0.01, optional=True,
                               tooltip="Filter out tokens less likely than this fraction of the most likely token. Higher values narrow choices; 0 disables this filter. Default sends no value. Reset returns to Default."),
                io.Boolean.Input("repetition_penalty_use_provider_default", default=True, optional=True,
                                 tooltip="Default sends no repetition penalty; turn off to send the numeric value. Managed by the compact repetition penalty control."),
                io.Float.Input("repetition_penalty", default=1.0, min=0.01, max=10.0, step=0.01, optional=True,
                               tooltip="Discourage repeating tokens. Above 1 reduces repetition; 1 disables the penalty; below 1 encourages repetition. Default sends no value. Reset returns to Default."),
                io.Boolean.Input("frequency_penalty_use_provider_default", default=True, optional=True,
                                 tooltip="Default sends no frequency penalty; turn off to send the numeric value, including -1. Managed by the compact frequency penalty control."),
                io.Float.Input("frequency_penalty", default=0.0, min=-2.0, max=2.0, step=0.01, optional=True,
                               tooltip="Discourage tokens more strongly the more often they appeared. Positive values reduce repetition; 0 disables the penalty; negative values, including -1, encourage repetition. Default sends no value. Reset returns to Default."),
                io.Boolean.Input("presence_penalty_use_provider_default", default=True, optional=True,
                                 tooltip="Default sends no presence penalty; turn off to send the numeric value, including -1. Managed by the compact presence penalty control."),
                io.Float.Input("presence_penalty", default=0.0, min=-2.0, max=2.0, step=0.01, optional=True,
                               tooltip="Discourage tokens that appeared at all, regardless of count. Positive values favor new tokens; 0 disables the penalty; negative values, including -1, encourage reuse. Default sends no value. Reset returns to Default."),
                io.Int.Input(
                    "max_output_tokens",
                    default=-1,
                    min=-1,
                    max=1000000,
                    optional=True,
                    tooltip="Maximum tokens the model may generate per request, including reasoning where the provider counts it. This is not the context window. -1 uses the provider default.",
                ),
                io.Int.Input(
                    "timeout_seconds",
                    display_name="timeout",
                    default=300,
                    min=1,
                    max=86400,
                    tooltip="Maximum seconds allowed for each model request, from sending it until the full response finishes. Includes streamed output; later requests get their own timeout.",
                 ),
                LLMImageConfigType.Input("image_config", optional=True,
                                         tooltip="Connect LLM Image Config to control sizing and labels for newly attached IMAGE inputs. Does not affect video frames or inherited images."),
                LLMVideoConfigType.Input("video_config", optional=True,
                                         tooltip="Connect LLM Video Config to control frame sampling, sizing and overflow handling. Connect the video itself separately to Generate."),
                LLMAudioConfigType.Input("audio_config", optional=True,
                                         tooltip="Optional direct audio preparation. Does not imply provider audio transport or configure Audio RAG."),
            ],
            outputs=[LLMModelConfigType.Output("model_config", tooltip="Connect to LLM Generate to apply these settings.")],
        )

    @classmethod
    def execute(cls, temperature=-1, top_p=-1, top_k=-1, max_output_tokens=-1,
                timeout_seconds=300, video_config=None, image_config=None,
                min_p_use_provider_default=True, min_p=0.05,
                repetition_penalty_use_provider_default=True, repetition_penalty=1.0,
                frequency_penalty_use_provider_default=True, frequency_penalty=0.0,
                presence_penalty_use_provider_default=True, presence_penalty=0.0,
                temperature_use_provider_default=None, top_p_use_provider_default=None,
                 top_k_use_provider_default=None, audio_config=None) -> io.NodeOutput:
        result = {
            "temperature": temperature, "top_p": top_p, "top_k": top_k,
            "min_p": min_p, "repetition_penalty": repetition_penalty,
            "frequency_penalty": frequency_penalty, "presence_penalty": presence_penalty,
            "max_output_tokens": max_output_tokens, "timeout_seconds": timeout_seconds,
            "sampling_defaults": [],
        }
        for name, use_default, value in (
                ("temperature", temperature_use_provider_default, temperature),
                ("top_p", top_p_use_provider_default, top_p),
                ("top_k", top_k_use_provider_default, top_k),
                ("min_p", min_p_use_provider_default, min_p),
                ("repetition_penalty", repetition_penalty_use_provider_default, repetition_penalty),
                ("frequency_penalty", frequency_penalty_use_provider_default, frequency_penalty),
                ("presence_penalty", presence_penalty_use_provider_default, presence_penalty)):
            # Old API workflows have no state inputs for these three fields.
            if use_default is None and name in ("temperature", "top_p", "top_k"):
                use_default = value < 0
            if type(use_default) is not bool:
                raise ValueError(f"{name}: use provider default must be a boolean.")
            if use_default:
                result["sampling_defaults"].append(name)
        if image_config is not None:
            result["image_config"] = resolve_image_config(image_config).as_dict()
        if video_config is not None:
            result["video_config"] = resolve_video_config(video_config).as_dict()
        if audio_config is not None:
            result["audio_config"] = resolve_audio_config(audio_config).as_dict()
        return io.NodeOutput(result)
