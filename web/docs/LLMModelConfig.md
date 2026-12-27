# LLM Model Config

Connect `model_config` to **LLM Generate**. Its sampling controls start in provider-default state: the request omits those values rather than sending the displayed numeric edit value.

## Inputs

| Input ID | Default / range | Description |
| --- | --- | --- |
| `temperature` | Default; -1–4, step .01 | Lower favors predictable wording; higher permits variation. |
| `top_p` | Default; -1–1, step .01 | Cumulative-probability filter; 1 disables it. |
| `top_k` | Default; -1–1000 | Candidate-count filter. Meaning of 0/-1 is provider-dependent. |
| `min_p` | Default; 0–1, step .01 | Relative probability floor; 0 disables it. |
| `repetition_penalty` | Default; .01–10, step .01 | Above 1 discourages repetition; 1 is neutral; below 1 encourages it. |
| `frequency_penalty` | Default; -2–2, step .01 | Penalizes tokens according to frequency; negative values encourage reuse. |
| `presence_penalty` | Default; -2–2, step .01 | Penalizes tokens that appeared; negative values encourage reuse. |
| `max_output_tokens` | -1; -1–1,000,000 | -1 omits the output limit. This is not context capacity. |
| `timeout` (`timeout_seconds`) | 300; 1–86,400 | Per-request limit, including streamed response time. |
| `image_config` | Optional | `LLM_IMAGE_CONFIG` packaging settings for new explicit images. |
| `video_config` | Optional | `LLM_VIDEO_CONFIG` sampled-frame preparation settings. |
| `audio_config` | Optional | `LLM_AUDIO_CONFIG` bounded native audio preparation policy; it does not enable provider audio transport. |

The schema also has optional Boolean inputs `temperature_use_provider_default`, `top_p_use_provider_default`, `top_k_use_provider_default`, `min_p_use_provider_default`, `repetition_penalty_use_provider_default`, `frequency_penalty_use_provider_default`, and `presence_penalty_use_provider_default`. Each defaults true. Sampling rows use ComfyUI's native canvas widget styling. In the compact editor, click a row to enter a value from **Default** and use its reset area to restore Default. Connected numeric inputs override the widget. For API workflows, true omits the parameter and false sends the numeric value. Explicit `-1` is distinct from Default for fields with a Boolean state.

## Outputs

| Output ID | Type | Description |
| --- | --- | --- |
| `model_config` | `LLM_MODEL_CONFIG` | Settings for Generate. |

## Example

```text
LLM Image Config.image_config → LLM Model Config.image_config
LLM Model Config.model_config → LLM Generate.model_config
```

Leave sampling at Default until the selected endpoint's supported settings are known.

## Limitations and common mistakes

Provider support and accepted values vary; unsupported values can fail at the provider.
Leaving a field at Default does not neutralize a provider's own filter or penalty.
To disable a supported filter, explicitly send its neutral value, such as
`top_p=1` or `repetition_penalty=1`.

The Penalties section can be collapsed without clearing active settings.
Use the node's **Sampling inputs** context menu to connect numeric inputs.
Image, video, and audio configuration belong here, not directly on Generate.
Older saved default-state values remain supported; do not replace managed
Boolean inputs with extra visible controls.
