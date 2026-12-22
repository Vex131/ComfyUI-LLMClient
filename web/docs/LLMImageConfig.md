# LLM Image Config

Configure packaging for new explicit IMAGE inputs. Connect `image_config` to **LLM Model Config**, then connect that config to Generate. It does not change video frames.

## Inputs
| Input ID | Default / range | Description |
| --- | --- | --- |
| `max_megapixels` | 0; ≥0 | Per-image pixel area cap in millions of pixels. 0 preserves original dimensions; positive values downscale while preserving aspect ratio, without upscaling or padding. |
| `image_labels` | true | Add Image 1, Image 2, … labels for multiple explicit images; order remains unchanged. |
| `include_metadata` | true | Send saved PNG generation metadata as text beside supported source images. It may contain private prompts/workflow settings; disable it to omit metadata. |

## Outputs

| Output ID | Type | Description |
| --- | --- | --- |
| `image_config` | `LLM_IMAGE_CONFIG` | Image packaging settings. |

## Example

```text
LLM Image Config.image_config → LLM Model Config.image_config
LLM Model Config.model_config → LLM Generate.model_config
Image batch → LLM Generate.image
```

## Limitations and common mistakes

Metadata discovery supports standard Load Image sources, directly or through Image Batch. Other, transformed, generated, missing, or ambiguous sources may report unavailable. Metadata is enabled by default and sends selected text to the provider; disable **include_metadata** for private/untrusted files. This node controls submission packaging, not image editing; use upstream ComfyUI nodes for crops or other transforms.

Explicit images are transmitted as lossless PNG; there are no quality, WebP,
background-color or provider-detail controls. Inherited conversation images
retain their earlier packaging. A positive megapixel limit is an area cap, not
a required square resolution, and does not upscale smaller images.
