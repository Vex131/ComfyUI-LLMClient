"""Execution-local diagnostic settings for LLM Generate."""
import math
from comfy_api.latest import io
from ..core.monitoring import (
    DEFAULT_LIVE_STATS_INTERVAL, MIN_LIVE_STATS_INTERVAL, MAX_LIVE_STATS_INTERVAL,
)

LLMDebugConfigType = io.Custom("LLM_DEBUG_CONFIG")

DEFAULTS = {
    "console_logs": True,
    "log_level": "INFO",
    "request_diagnostics": False,
    "cache_diagnostics": False,
    "performance_profiling": False,
    "effective_prompt_trace": False,
    "live_stats_interval": DEFAULT_LIVE_STATS_INTERVAL,
}


def resolve_debug(value):
    """Validate an untrusted socket value without coercion or mutation."""
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) not in (
            set(DEFAULTS), set(DEFAULTS) - {"live_stats_interval"}):
        raise ValueError("Invalid LLM Debug Config.")
    if any(type(value[key]) is not bool for key in DEFAULTS
           if key not in ("log_level", "live_stats_interval")):
        raise ValueError("Invalid LLM Debug Config.")
    if type(value["log_level"]) is not str or value["log_level"] not in ("INFO", "DEBUG"):
        raise ValueError("Invalid LLM Debug Config.")
    interval = value.get("live_stats_interval", DEFAULT_LIVE_STATS_INTERVAL)
    if (type(interval) not in (int, float)
            or not MIN_LIVE_STATS_INTERVAL <= interval <= MAX_LIVE_STATS_INTERVAL
            or not math.isfinite(interval)):
        raise ValueError("Invalid LLM Debug Config.")
    return dict(value, live_stats_interval=float(interval))


class LLMDebugConfig(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LLMDebugConfig", display_name="LLM Debug Config", category="LLM Client",
            inputs=[
                io.Boolean.Input("console_logs", default=True,
                                 tooltip="Master switch: OFF disables all optional diagnostics and routine logs."),
                io.Combo.Input("log_level", options=["INFO", "DEBUG"], default="INFO",
                               tooltip="Execution-local verbosity; DEBUG progress is rate limited."),
                io.Boolean.Input("request_diagnostics", default=False,
                                 tooltip="Log bounded request metadata, never request bodies."),
                io.Boolean.Input("cache_diagnostics", default=False,
                                 tooltip="Explain structural compatibility and provider-reported cache measurements."),
                io.Boolean.Input("performance_profiling", default=False,
                                 tooltip="Collect bounded client timing aggregates; adds measurement overhead."),
                io.Boolean.Input("effective_prompt_trace", default=False,
                                 tooltip="Sensitive: logs outbound system instructions locally, with redaction. "
                                         "Enable deliberately; console logs must be ON."),
                io.Float.Input("live_stats_interval", default=DEFAULT_LIVE_STATS_INTERVAL,
                               min=MIN_LIVE_STATS_INTERVAL, max=MAX_LIVE_STATS_INTERVAL, step=0.1,
                               optional=True,
                               tooltip="Interval in seconds between periodic live statistics updates. "
                                       "Lower values provide more frequent updates but may increase monitoring "
                                       "overhead. Important execution state changes update immediately. "
                                       "Applies only when Live stats is enabled on Generate."),
            ],
            outputs=[LLMDebugConfigType.Output("debug")],
        )

    @classmethod
    def execute(cls, console_logs=True, log_level="INFO", request_diagnostics=False,
                cache_diagnostics=False, performance_profiling=False, effective_prompt_trace=False,
                live_stats_interval=DEFAULT_LIVE_STATS_INTERVAL):
        return io.NodeOutput(resolve_debug({
            "console_logs": console_logs, "log_level": log_level,
            "request_diagnostics": request_diagnostics, "cache_diagnostics": cache_diagnostics,
            "performance_profiling": performance_profiling,
            "effective_prompt_trace": effective_prompt_trace,
            "live_stats_interval": live_stats_interval,
        }))
