"""Reusable sampled-video preparation configuration; no media decoding."""

from comfy_api.latest import io

from ..services.video_config import DEFAULT_SETTINGS as D, resolve_video_config

LLMVideoConfigType = io.Custom("LLM_VIDEO_CONFIG")


class LLMVideoConfig(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LLMVideoConfig", display_name="LLM Video Config", category="LLM Client",
            inputs=[
                io.Combo.Input("mode", options=["auto", "native", "sampled_frames"], default=D.mode,
                               tooltip="Auto uses sampled frames for image-capable models. Native video transport is not supported."),
                io.Combo.Input("sampling", options=["uniform", "fixed_fps"], default=D.sampling,
                               tooltip="Uniform preserves segment coverage within the frame budget. Fixed FPS rejects an insufficient budget."),
                io.Float.Input("sample_fps", default=D.sample_fps, min=0.1, max=30.0, step=0.1,
                               tooltip="Requested sampling density, not interpolation. Only existing unique source frames are selected."),
                io.Int.Input("max_frames", default=D.max_frames, min=1, max=32, step=1,
                              tooltip="Video-frame upper limit, not a guaranteed count. Reference images share the current-turn 32-attachment ceiling."),
                io.Int.Input("max_resolution", default=D.max_resolution, min=64, max=4096, step=1,
                             tooltip="Longest transmitted frame edge in pixels. Aspect ratio is preserved; smaller frames are not upscaled."),
                io.Float.Input("start_time", default=D.start_time, min=0.0, step=0.1,
                               tooltip="Inclusive start in seconds on the VIDEO object's logical timeline, after upstream trims."),
                io.Float.Input("end_time", default=D.end_time, min=-1.0, step=0.1,
                               tooltip="Exclusive end in logical seconds, greater than start_time. -1.0 means the end of the video."),
                io.Boolean.Input("frame_timestamps", default=D.frame_timestamps,
                                 tooltip="Include logical timestamp text before each frame. Actual timestamps are always retained internally."),
            ],
            outputs=[LLMVideoConfigType.Output("video_config",
                                              tooltip="Configuration only: connect to LLM Model Config. Connect the native VIDEO separately to Generate.")],
        )

    @classmethod
    def execute(cls, mode=D.mode, sampling=D.sampling, sample_fps=D.sample_fps,
                max_frames=D.max_frames, max_resolution=D.max_resolution,
                start_time=D.start_time, end_time=D.end_time, frame_timestamps=D.frame_timestamps):
        return io.NodeOutput(resolve_video_config({
            "mode": mode, "sampling": sampling, "sample_fps": sample_fps,
            "max_frames": max_frames, "max_resolution": max_resolution,
            "start_time": start_time, "end_time": end_time, "frame_timestamps": frame_timestamps,
        }).as_dict())
