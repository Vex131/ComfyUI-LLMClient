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
                io.Float.Input("max_megapixels", display_name="Max megapixels", default=0.0, min=0.0, step=0.01,
                               tooltip="Maximum pixel area of each image, in megapixels (1 MP = 1,000,000 pixels). 0 preserves original dimensions; 0.5 limits each image to half a million pixels. Preserves aspect ratio without upscaling or padding; does not affect video frames."),
                io.Boolean.Input("image_labels", default=True,
                                 tooltip="Add Image 1, Image 2 and similar text labels when sending multiple images, so the model can refer to each one. Image order is unchanged; a single image needs no label."),
                io.Boolean.Input("include_metadata", default=False,
                                 tooltip="Send saved PNG generation metadata as text beside each image. Supports standard Load Image sources, directly or through Image Batch. Other sources report unavailable. Metadata may contain private prompts or workflow settings and is sent to your provider."),
            ],
            outputs=[LLMImageConfigType.Output("image_config",
                                               tooltip="Connect to LLM Model Config to apply these settings to Generate's IMAGE input.")])

    @classmethod
    def execute(cls, max_megapixels=0.0, image_labels=True, include_metadata=False):
        value = dict(max_megapixels=max_megapixels, image_labels=image_labels,
                     include_metadata=include_metadata)
        return io.NodeOutput(resolve_image_config(value).as_dict())
