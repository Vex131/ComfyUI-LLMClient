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
                io.Combo.Input("sampling", options=["all_frames", "fixed_fps", "fixed_interval", "uniform_count", "scene_detection", "adaptive_motion", "smart_adaptive"], default="smart_adaptive",
                               tooltip="All Frames selects every source frame. Fixed FPS samples at a requested rate; Fixed Interval uses a time gap; Uniform Count distributes a target count. Scene Detection favors shot transitions; Adaptive Motion favors apparent movement; Smart Adaptive combines coverage, scene, motion, novelty and quality signals. Overflow policy controls allowed compromises."),
                io.Float.Input("sample_fps", default=2.0, min=0.0, step=0.01,
                               tooltip="Requested sampled frames per second. Any finite positive fractional value is supported. Existing unique source frames are selected without interpolation. Source availability or an allowed context adjustment may lower actual density."),
                io.Float.Input("interval_seconds", default=5.0, min=0.0, step=0.1,
                               tooltip="Time in seconds between sampled frames. Any finite positive interval is supported. Larger intervals are useful for long videos. Only existing source frames are selected."),
                io.Int.Input("target_frames", default=128, min=1, step=1,
                              tooltip="Requested number of frames distributed evenly across the entire selected segment. This is a user sampling target, not an extension-wide frame limit."),
                io.Float.Input("minimum_fps", default=0.1, min=0.0, step=0.01,
                               tooltip="Desired baseline frames per second for content-aware sampling, including static regions. Source availability or the selected overflow policy may lower actual coverage."),
                io.Float.Input("maximum_fps", default=2.0, min=0.0, step=0.01,
                                tooltip="Maximum permitted sampling density for content-aware methods, in frames per second. Selected frames must be at least 1/maximum_fps seconds apart. Must be positive and at least minimum_fps. A short scene or ending frame may be omitted when spacing conflicts; context fitting may lower density further. No interpolation."),
                io.Float.Input("scene_sensitivity", default=0.5, min=0.0, max=1.0, step=0.01,
                               tooltip="Responsiveness of classical multi-signal visual scene/shot segmentation, from 0 to 1. Higher values detect smaller changes; lower values prioritize stronger transitions. A visual transition does not guarantee a semantic location change."),
                io.Float.Input("motion_sensitivity", default=0.5, min=0.0, max=1.0, step=0.01,
                               tooltip="Responsiveness to local and accumulated apparent movement, from 0 to 1. Higher values prioritize subtler movement. Camera movement, occlusion and lighting can affect the estimate; it is not a guarantee of object motion."),
                io.Boolean.Input("remove_duplicates", default=True,
                                 tooltip="Removes visually near-identical sampled frames while protecting representative coverage. The default is on for content-aware methods and off for temporal methods. Source identity deduplication is always applied separately. Unavailable for All Frames."),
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
            ],
            outputs=[LLMVideoConfigType.Output("video_config",
                                              tooltip="Reusable video preparation settings. Connect this output to LLM Model Config and connect the VIDEO input separately to LLM Generate.")],
        )

    @classmethod
    def execute(cls, mode="auto", sampling="smart_adaptive", sample_fps=2.0,
                interval_seconds=5.0, target_frames=128, minimum_fps=0.1,
                maximum_fps=2.0, scene_sensitivity=0.5, motion_sensitivity=0.5,
                remove_duplicates=None, context_overflow="reduce_frames", max_resolution=768,
                min_resolution=256, start_time=0.0, end_time=-1.0, frame_timestamps=True):
        value = {"mode": mode, "sampling": sampling, "sample_fps": sample_fps,
                 "interval_seconds": interval_seconds, "target_frames": target_frames,
                 "minimum_fps": minimum_fps, "maximum_fps": maximum_fps,
                 "scene_sensitivity": scene_sensitivity, "motion_sensitivity": motion_sensitivity,
                 "remove_duplicates": remove_duplicates, "context_overflow": context_overflow,
                 "max_resolution": max_resolution, "min_resolution": min_resolution,
                 "start_time": start_time, "end_time": end_time, "frame_timestamps": frame_timestamps}
        return io.NodeOutput(resolve_video_config(value).as_dict())
