"""Reusable sampled-video preparation configuration; no media decoding."""

from comfy_api.latest import io

from ..services.video_config import resolve_video_config

LLMVideoConfigType = io.Custom("LLM_VIDEO_CONFIG")


class LLMVideoConfig(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LLMVideoConfig", display_name="LLM Video Config", category="LLM Client",
            description="Reusable context-aware sampled-video settings. Optional audio requires a separately configured supported audio path.",
            inputs=[
                io.Combo.Input("mode", options=["auto", "sampled_frames"], default="auto",
                               tooltip="Choose how the model receives video. auto uses supported image-frame sampling; sampled_frames explicitly requests it. Both send selected images, not a native video stream or audio."),
                io.Combo.Input("sampling", options=["all_frames", "fixed_fps", "uniform_count"], default="fixed_fps",
                               tooltip="all_frames selects every source frame, including identical ones. fixed_fps samples at a regular rate or time interval. uniform_count spreads target_frames across the selected time range. Overflow handling may reduce the selection; events between sampled frames can be missed."),
                io.Combo.Input("sampling_unit", options=["fps", "interval_seconds"], default="fps",
                               tooltip="Units for fixed_fps sampling: fps means frames per second; interval_seconds means seconds between frames. For example, 0.1 fps and a 10-second interval request the same rate. Only the selected unit's numeric field is used."),
                io.Float.Input("sample_fps", default=2.0, min=5e-324, step=0.01,
                               tooltip="Frames to sample per second when sampling_unit is fps. For example, 2 samples twice per second and 0.1 samples every 10 seconds. Must be positive; no frames are invented, so source availability and overflow handling can lower the actual rate."),
                io.Float.Input("interval_seconds", default=5.0, min=5e-324, step=0.1,
                               tooltip="Seconds between sampled frames when sampling_unit is interval_seconds. For example, 5 samples about once every five seconds. Must be positive; larger intervals send fewer frames."),
                io.Int.Input("target_frames", default=128, min=1, step=1,
                              tooltip="Number of frames to select across the chosen time range in uniform_count mode. Source availability and overflow handling may reduce the actual count. This is a sampling target, not a context-token limit."),
                io.Boolean.Input("remove_duplicates", default=False,
                                  tooltip="Skip visually similar sampled frames to reduce repetition. May miss slow or subtle movement and adds preview processing. Keeps the first and last sampled observations; ignored in all_frames mode."),
                io.Combo.Input("context_overflow", options=["error", "reduce_frames", "reduce_resolution", "balanced"], default="reduce_frames",
                                tooltip="What to do when the video exceeds a verified context or provider frame limit: error stops; reduce_frames sends fewer frames; reduce_resolution lowers frame detail; balanced can do both. Token-based reductions require compatible calibration or authoritative provider counts, not generic estimates. Separate memory and payload limits still apply."),
                io.Float.Input("max_megapixels", display_name="Max megapixels", default=0.5, min=0, step=0.01,
                               tooltip="Maximum pixel area per sampled frame, in megapixels (1 MP = 1,000,000 pixels), not frame height. 0 preserves original size; 0.5 allows half a million pixels per frame. Preserves aspect ratio and never upscales; overflow handling may shrink frames further."),
                io.Float.Input("min_megapixels", display_name="Min megapixels", default=0.05, min=1e-6, step=0.01,
                               tooltip="Smallest area limit allowed for automatic downscaling in reduce_resolution or balanced mode, in megapixels per frame. Must be positive and no greater than a nonzero maximum. Naturally smaller source frames stay smaller; rounding can put output area slightly below this limit."),
                io.Float.Input("start_time", default=0.0, min=0.0, step=0.1,
                               tooltip="Start sampling at this time in seconds, measured from the beginning of the connected video after any upstream trimming. The start time is included."),
                io.Float.Input("end_time", default=-1.0, min=-1.0, step=0.1,
                               tooltip="Stop sampling before this time in seconds on the connected video's timeline. -1 uses the video end; any other value must be greater than start_time."),
                io.Boolean.Input("frame_timestamps", default=True,
                                 tooltip="Send a timestamp before each sampled frame so the model can relate it to the video timeline. OFF removes timestamp text; internal timing information is still retained."),
                io.Boolean.Input("calibrate_frame_tokens", default=False,
                                   tooltip="Calibrate token budgeting using frames from the connected video. Sends separate sample requests when needed; reuses compatible saved results. No video input means no calibration requests. Requests may consume inference time or API credits."),
                io.Boolean.Input("include_audio", default=False,
                                  tooltip="Opt in to available source audio. Current generation transports do not accept audio; connect Audio RAG for retrieval. Image-only components cannot recover missing original audio. Videos without audio remain visual-only."),
            ],
            outputs=[LLMVideoConfigType.Output("video_config",
                                              tooltip="Reusable video preparation settings. Connect this output to LLM Model Config and connect the VIDEO input separately to LLM Generate.")],
        )

    @classmethod
    def execute(cls, mode="auto", sampling="fixed_fps", sampling_unit="fps", sample_fps=2.0,
                interval_seconds=5.0, target_frames=128,
                remove_duplicates=False, context_overflow="reduce_frames", max_megapixels=0.5,
                min_megapixels=0.05, start_time=0.0, end_time=-1.0, frame_timestamps=True,
                 calibrate_frame_tokens=False, include_audio=False):
        value = {"mode": mode, "sampling": sampling, "sampling_unit": sampling_unit, "sample_fps": sample_fps,
                 "interval_seconds": interval_seconds, "target_frames": target_frames,
                  "remove_duplicates": remove_duplicates, "context_overflow": context_overflow,
                 "max_megapixels": max_megapixels, "min_megapixels": min_megapixels,
                 "start_time": start_time, "end_time": end_time, "frame_timestamps": frame_timestamps,
                  "calibrate_frame_tokens": calibrate_frame_tokens, "include_audio": include_audio}
        return io.NodeOutput(resolve_video_config(value).as_dict())
