"""Reusable sampled-video preparation configuration; no media decoding."""

from comfy_api.latest import io

from ..services.video_config import resolve_video_config

LLMVideoConfigType = io.Custom("LLM_VIDEO_CONFIG")


class LLMVideoConfig(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LLMVideoConfig", display_name="LLM Video Config", category="LLM Client",
            description="Reusable context-aware video sampling settings. Native video transport is DEFERRED; sampled frames contain no audio.",
            inputs=[
                io.Combo.Input("mode", options=["auto", "sampled_frames"], default="auto",
                               tooltip="Selects how video is supplied to the LLM. Auto uses verified sampled-image support. Sampled Frames converts video into timestamped image frames. Native video transport is currently unavailable (DEFERRED)."),
                io.Combo.Input("sampling", options=["all_frames", "fixed_fps", "uniform_count"], default="fixed_fps",
                               tooltip="All Frames preserves every original frame for short clips and precise movement inspection, including identical frames. Fixed temporal sampling (fixed_fps) uses FPS or seconds between observations for predictable timing. Uniform Count spreads a requested quantity over elapsed time with beginning and ending coverage. Only the selected overflow policy may reduce fidelity; no sampler can describe unseen events."),
                io.Combo.Input("sampling_unit", options=["fps", "interval_seconds"], default="fps",
                               tooltip="Fixed temporal sampling units: FPS means frames per second (0.1 FPS is one observation every 10 seconds); interval_seconds means seconds between frames. Reciprocal rates select the same source frames. Only the active numeric field affects execution."),
                io.Float.Input("sample_fps", default=2.0, min=5e-324, step=0.01,
                               tooltip="Requested sampled frames per second. Any finite positive fractional value is supported. Existing unique source frames are selected without interpolation. Source availability or an allowed context adjustment may lower actual density."),
                io.Float.Input("interval_seconds", default=5.0, min=5e-324, step=0.1,
                               tooltip="Time in seconds between sampled frames. Any finite positive interval is supported. Larger intervals are useful for long videos. Only existing source frames are selected."),
                io.Int.Input("target_frames", default=128, min=1, step=1,
                              tooltip="Requested number of frames distributed evenly across the entire selected segment. This is a user sampling target, not an extension-wide frame limit."),
                io.Boolean.Input("remove_duplicates", default=False,
                                  tooltip="Optional visual near-duplicate removal for static recordings; off by default. Can remove useful slow or subtle movement and requires extra preview processing. Beginning and ending observations are protected. All Frames never removes visual duplicates; repeated references to the same source frame are never manufactured."),
                io.Combo.Input("context_overflow", options=["error", "reduce_frames", "reduce_resolution", "balanced"], default="reduce_frames",
                                tooltip="When the requested representation exceeds estimated available context: Error rejects it; Reduce Frames lowers temporal density; Reduce Resolution lowers spatial detail; Balanced permits both. Adjustments are reported. Visual token estimates are conservative and provider-dependent, not exact tokenizer counts."),
                io.Int.Input("max_resolution", default=768, min=0, step=1,
                             tooltip="Maximum longest edge of transmitted frames, in pixels. Aspect ratio is preserved; smaller frames are not upscaled. Zero preserves original resolution, subject to overflow policy and provider capabilities."),
                io.Int.Input("min_resolution", default=256, min=1, step=1,
                             tooltip="Minimum longest edge allowed for automatic downscaling under Reduce Resolution or Balanced. Naturally smaller source frames are not upscaled."),
                io.Float.Input("start_time", default=0.0, min=0.0, step=0.1,
                               tooltip="Inclusive start in seconds on the VIDEO logical timeline after upstream trims."),
                io.Float.Input("end_time", default=-1.0, min=-1.0, step=0.1,
                               tooltip="Exclusive end in logical seconds, greater than start_time; -1 means video end."),
                io.Boolean.Input("frame_timestamps", default=True,
                                 tooltip="Include logical timestamps in text before frames; timing remains available internally when off."),
                io.Boolean.Input("calibrate_frame_tokens", display_name="Calibrate Frame Tokens", default=False,
                                 tooltip="Measure sample-frame token usage to improve video context estimates. May make a few extra provider requests and consume inference time or API credits. Reuses compatible saved results."),
            ],
            outputs=[LLMVideoConfigType.Output("video_config",
                                              tooltip="Reusable video preparation settings. Connect this output to LLM Model Config and connect the VIDEO input separately to LLM Generate.")],
        )

    @classmethod
    def execute(cls, mode="auto", sampling="fixed_fps", sampling_unit="fps", sample_fps=2.0,
                interval_seconds=5.0, target_frames=128,
                remove_duplicates=False, context_overflow="reduce_frames", max_resolution=768,
                min_resolution=256, start_time=0.0, end_time=-1.0, frame_timestamps=True,
                calibrate_frame_tokens=False):
        value = {"mode": mode, "sampling": sampling, "sampling_unit": sampling_unit, "sample_fps": sample_fps,
                 "interval_seconds": interval_seconds, "target_frames": target_frames,
                  "remove_duplicates": remove_duplicates, "context_overflow": context_overflow,
                 "max_resolution": max_resolution, "min_resolution": min_resolution,
                 "start_time": start_time, "end_time": end_time, "frame_timestamps": frame_timestamps,
                 "calibrate_frame_tokens": calibrate_frame_tokens}
        return io.NodeOutput(resolve_video_config(value).as_dict())
