"""Reusable settings for explicit IMAGE inputs."""
from comfy_api.latest import io
from ..services.image_config import resolve_image_config

LLMImageConfigType = io.Custom("LLM_IMAGE_CONFIG")


class LLMImageConfig(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LLMImageConfig", display_name="LLM Image Config", category="LLM Client",
            description="Submission packaging for explicit IMAGE inputs, not video frames. Use upstream image nodes for editing.",
            inputs=[
                io.Int.Input("max_resolution", default=-1, min=-1, max=0x7FFFFFFFFFFFFFFF,
                             tooltip="-1 preserves input dimensions. A positive integer limits the transmitted longest edge in pixels; 0 is invalid. Aspect ratio is preserved; images are never upscaled."),
                io.Boolean.Input("image_labels", default=True,
                                 tooltip="Include useful Image 1, Image 2 labels for batches without changing image order."),
            ],
            outputs=[LLMImageConfigType.Output("image_config")])

    @classmethod
    def execute(cls, max_resolution=-1, image_labels=True):
        value = dict(max_resolution=max_resolution, image_labels=image_labels)
        return io.NodeOutput(resolve_image_config(value).as_dict())
