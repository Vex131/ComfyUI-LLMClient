# LLM Video Config

Configure sampled-frame preparation. Connect `video_config` to **LLM Model Config**, connect that config to Generate, and connect the VIDEO itself separately to Generate `video`.

## Inputs
| Input ID | Default / choices | Description |
| --- | --- | --- |
| `mode` | `auto` (`auto` / `sampled_frames`) | Both modes submit selected images, not native video. Audio generation transport is not supported. |
| `sampling` | `fixed_fps` (`all_frames`, `fixed_fps`, `uniform_count`) | Select every source frame, use temporal rate/interval, or spread a target count across the time range. |
| `sampling_unit` | `fps` (`fps` / `interval_seconds`) | Unit for fixed temporal sampling. |
| `sample_fps` | 2.0; positive | Requested frames per second when unit is `fps`. |
| `interval_seconds` | 5.0; positive | Time between frames when unit is `interval_seconds`. |
| `target_frames` | 128; integer ≥1 | Target for `uniform_count`; source/overflow limits may reduce it. |
| `remove_duplicates` | false | Skip visually similar sampled frames; may miss subtle movement and is ignored for all-frames sampling. |
| `context_overflow` | `reduce_frames` (`error`, `reduce_frames`, `reduce_resolution`, `balanced`) | Choose allowed response to verified context/provider frame limits. |
| `max_megapixels` | 0.5; ≥0 | Per-frame pixel-area maximum; 0 preserves size. |
| `min_megapixels` | 0.05; positive | Lower area bound for automatic resolution reduction; cannot exceed nonzero maximum. |
| `start_time` | 0 seconds; ≥0 | Inclusive start on connected-video timeline. |
| `end_time` | -1 seconds; ≥-1 | Exclusive end; -1 means video end; otherwise must exceed start. |
| `frame_timestamps` | true | Include timestamp text before each sampled frame. |
| `calibrate_frame_tokens` | false | Permit separate sample requests for calibration when preparing new video; may consume time/credits. |
| `include_audio` | false | Opt into available audio for retrieval. Current generation adapters do not transport audio; connect LLM Audio RAG Config. Image-only components cannot recover missing audio. |

## Outputs

| Output ID | Type | Description |
| --- | --- | --- |
| `video_config` | `LLM_VIDEO_CONFIG` | Video preparation settings. |

## Example

```text
LLM Video Config.video_config → LLM Model Config.video_config
LLM Model Config.model_config → LLM Generate.model_config
Video source → LLM Generate.video
```

## Limitations and common mistakes

Frames are selected from the source, never interpolated. Sampling can miss events between observations. Native provider video and audio transport are not supported. Audio extraction is subject to media/audio bounds and the selected logical segment; sources without audio remain visual-only. Context, payload, decode, and provider limits remain distinct; calibration is opt-in and not a universal token guarantee.
