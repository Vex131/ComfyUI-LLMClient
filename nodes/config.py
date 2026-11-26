from comfy_api.latest import io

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
                    tooltip="Sampling randomness; lower values are more predictable. -1 uses the provider default.",
                ),
                io.Float.Input(
                    "top_p",
                    default=-1.0,
                    min=-1.0,
                    max=1.0,
                    step=0.01,
                    tooltip="Sample from the most likely tokens up to this cumulative probability. -1 uses the provider default.",
                ),
                io.Int.Input("top_k", default=-1, min=-1, max=1000,
                             tooltip="Limit sampling to this many candidate tokens. -1 uses the provider default."),
                io.Int.Input(
                    "max_output_tokens",
                    default=-1,
                    min=-1,
                    max=1000000,
                    optional=True,
                    tooltip="Maximum generated tokens per request, not the context window. -1 uses the provider default.",
                ),
                io.Int.Input(
                    "max_context",
                    default=-1,
                    min=-1,
                    max=10000000,
                    optional=True,
                    advanced=True,
                    tooltip="Context-window size in tokens; -1 means unknown. Does not change the provider.",
                ),
                io.Int.Input("max_tokens", default=-1, min=-1, max=1000000,
                             optional=True, advanced=True,
                             tooltip="Legacy max_tokens input for older workflows; use max_output_tokens."),
                io.Int.Input(
                    "timeout_seconds",
                    display_name="timeout",
                    default=300,
                    min=1,
                    max=86400,
                    tooltip="Maximum seconds for each complete model request, including streaming",
                ),
                io.Int.Input("max_images", default=8, min=1, max=32, optional=True, advanced=True),
                io.Int.Input("image_max_size", default=0, min=0, max=16384, optional=True, advanced=True,
                             tooltip="Maximum image edge; 0 preserves original dimensions. Never upscales."),
                io.Boolean.Input("image_labels", default=True, optional=True, advanced=True,
                                 tooltip="Label images in multi-image batches as Image 1, Image 2, etc."),
            ],
            outputs=[LLMModelConfigType.Output("model_config", tooltip="Connect to Chat or Agent to apply these settings.")],
        )

    @classmethod
    def execute(cls, temperature, top_p, top_k, max_output_tokens=-1, timeout_seconds=300,
                max_context=-1, max_tokens=-1, max_images=8, image_max_size=0, image_labels=True) -> io.NodeOutput:
        return io.NodeOutput(
            {
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "max_output_tokens": max_output_tokens if max_output_tokens != -1 else max_tokens,
                "timeout_seconds": timeout_seconds,
                "max_context": max_context,
                "max_images": max_images,
                "image_max_size": image_max_size,
                "image_labels": image_labels,
            }
        )
