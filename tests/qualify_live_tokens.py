"""Opt-in estimator qualification; real usage is never inferred from chunks.

No tokenizer downloads or extra count requests. Generation requests below are
explicit qualification workloads, not requests introduced by the status feature.
"""
import argparse
import asyncio
import hashlib
import json
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.stats import RunStats
from core.token_estimation import StreamingTokenEstimator
from providers import client


SAMPLES = {
    "prose": "Explain how rain forms in ordinary English prose.",
    "creative": "Write a vivid story about a lighthouse keeper discovering a mysterious letter.",
    "code": "Write Python source code for a bounded LRU cache with tests. Output code only.",
    "json": 'Output a valid JSON object with a "records" array of numbered inventory records, names and quantities.',
    "sdxl_tags": "Output only SDXL-style comma-separated descriptive image prompt tags for an intricate futuristic city.",
    "multilingual": "Explain rain in Chinese, Japanese, Arabic, Hindi, Spanish and Russian, using each language.",
    "unicode": "Write an imaginative travel diary using Unicode and many varied emoji.",
    "reasoning": "Reason step by step about designing a fair bounded task scheduler with cancellation and priorities.",
    "tool_arguments": 'Output only JSON arguments for inspect_workflow: include section, filters, nested options and lists.',
}


def microbenchmark():
    """Separate estimator CPU/allocation from transport and event delivery."""
    results = []
    fragment = "Hello world! def foo(x): return {'値': x + 123} 🦊\n"
    for count in (1_000, 10_000, 100_000):
        elapsed = []
        for _ in range(3):
            estimator = StreamingTokenEstimator()
            started = time.process_time()
            for _ in range(count):
                estimator.feed(fragment)
            elapsed.append(time.process_time() - started)
        tracemalloc.start()
        estimator = StreamingTokenEstimator()
        for _ in range(count):
            estimator.feed(fragment)
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        results.append({
            "fragments": count, "characters": count * len(fragment),
            "cpu_median_s": statistics.median(elapsed),
            "cpu_us_per_fragment": statistics.median(elapsed) * 1e6 / count,
            "feature_traced_current_bytes": current, "feature_traced_peak_bytes": peak,
            "estimated_tokens": estimator.tokens,
        })
    return results


class SampleStats(RunStats):
    def __init__(self):
        super().__init__()
        self.estimator = StreamingTokenEstimator()
        self.prefixes = []
        self.fragments = 0

    def chunk(self, request, chunk):
        super().chunk(request, chunk)
        choices = chunk.get("choices") or []
        delta = choices[0].get("delta", {}) if choices else {}
        for value in (delta.get("reasoning_content") or delta.get("reasoning"), delta.get("content")):
            if isinstance(value, str):
                self.estimator.feed(value)
                self.fragments += 1
        for call in delta.get("tool_calls") or []:
            for key in ("name", "arguments"):
                value = (call.get("function") or {}).get(key)
                if isinstance(value, str):
                    self.estimator.feed(value)
                    self.fragments += 1
        usage = request.get("usage") or {}
        if len(self.prefixes) < 32 and self.fragments and self.fragments % 32 == 0:
            self.prefixes.append({"fragments": self.fragments, "estimated": self.estimator.tokens,
                                  "reported": usage.get("completion_tokens")})


async def qualify(provider, model, categories=None):
    runs = []
    key = client.resolve_key(provider)
    async with client.aiohttp.ClientSession(
            timeout=client.aiohttp.ClientTimeout(total=240)) as session:
        for category, instruction in SAMPLES.items():
            if categories and category not in categories:
                continue
            for label, cap in (("short", 48), ("medium", 192), ("long", 768)):
                stats = SampleStats()
                payload = client.build_chat_payload(model, [
                    {"role": "user", "content": instruction + f" Aim for approximately {cap} tokens."}],
                    {"max_output_tokens": cap,
                     "reasoning_effort": "default" if category == "reasoning" else "none"}, 7)
                started = time.monotonic()
                text, reasoning = await client.chat_stream(
                    session, provider, key, payload, lambda _: None, stats=stats)
                request = stats.requests[-1]
                reported = (request.get("usage") or {}).get("completion_tokens")
                estimated = stats.estimator.tokens
                absolute = abs(estimated - reported) if estimated is not None and reported is not None else None
                runs.append({
                    "category": category, "length": label, "output_cap": cap,
                    "reported": reported, "estimated": estimated,
                    "suitable": stats.estimator.suitable,
                    "displayed_estimate": estimated if stats.estimator.suitable else None,
                    "absolute_error": absolute,
                    "relative_error_percent": absolute * 100 / reported if absolute is not None and reported else None,
                    "signed_error": estimated - reported if absolute is not None else None,
                    "characters": len(text) + len(reasoning), "fragments": stats.fragments,
                    "sha256": hashlib.sha256((reasoning + text).encode()).hexdigest(),
                    "duration_s": time.monotonic() - started, "timings": request.get("timings"),
                    "usage": request.get("usage"), "prefixes": stats.prefixes,
                })
                print(json.dumps({key: runs[-1][key] for key in (
                    "category", "length", "reported", "estimated", "relative_error_percent")}), flush=True)
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--artifact", type=Path, default=Path("artifacts/context-estimator-qualification.json"))
    parser.add_argument("--microbenchmark", action="store_true")
    parser.add_argument("--categories", nargs="+", choices=list(SAMPLES))
    args = parser.parse_args()
    result = {"method": "presentation-only heuristic, no universal accuracy guarantee",
              "prefix_reference": "Only provider incremental usage when supplied; final-only usage is not a prefix reference."}
    if args.microbenchmark:
        result["microbenchmark"] = microbenchmark()
    if args.provider:
        if not args.model:
            parser.error("--model required with --provider")
        result["real_provider"] = args.provider
        result["model"] = args.model
        result["runs"] = asyncio.run(qualify(args.provider, args.model, args.categories))
    args.artifact.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(str(args.artifact))
