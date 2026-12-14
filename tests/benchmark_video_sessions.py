"""Local synthetic PNG session costs; no inference or media payloads are saved."""
import asyncio
import base64
import io
import json
import random
import statistics
import sys
import tempfile
import time
import tracemalloc
import threading
import gc
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image
from core import continuation, memory, session_transport


@contextmanager
def sampled_rss():
    """Bounded task-owned sampler; includes native allocations, not just Python."""
    try:
        import psutil
    except ImportError:
        yield {"baseline_bytes": None, "peak_bytes": None, "additional_peak_bytes": None}
        return
    process = psutil.Process()
    baseline = process.memory_info().rss
    result = {"baseline_bytes": baseline, "peak_bytes": baseline}
    stop = threading.Event()
    def sample():
        while not stop.wait(0.002):
            result["peak_bytes"] = max(result["peak_bytes"], process.memory_info().rss)
    worker = threading.Thread(target=sample)
    worker.start()
    try:
        yield result
    finally:
        result["peak_bytes"] = max(result["peak_bytes"], process.memory_info().rss)
        stop.set()
        worker.join()
        result["additional_peak_bytes"] = result["peak_bytes"] - baseline


async def benchmark():
    rows = []
    provenance = {"persistent": False, "turns": [], "omitted": False}
    for size, frames in ((128, 3), (384, 8), (768, 16)):
        # Encode genuine, deterministic noisy PNG data once, outside timed history reuse.
        pixels = random.Random(size).randbytes(size * size * 3)
        buffer = io.BytesIO()
        Image.frombytes("RGB", (size, size), pixels).save(buffer, format="PNG")
        png = buffer.getvalue()
        url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        entry = session_transport.empty()
        # Construct each frame as its own message so transcript growth is represented.
        entry["messages"] = []
        for i in range(frames):
            entry["messages"].append({"role": "user", "content": [
                {"type": "text", "text": f"Video frame at {i} seconds"},
                {"type": "image_url", "image_url": {"url": url}}]})
            entry["messages"].append({"role": "assistant", "content": "ok"})
        samples = {name: [] for name in ("snapshot", "pack", "unpack", "persistent", "digest", "observe")}
        gc.collect()
        tracemalloc.start()
        with sampled_rss() as rss, tempfile.TemporaryDirectory() as directory, \
             patch.object(memory, "session_directory", return_value=Path(directory)), \
             patch.object(Image.Image, "save", side_effect=AssertionError("historical PNG re-encoded")):
            identifier = memory.new_session()
            for _ in range(3):
                start = time.perf_counter()
                session_transport.snapshot(entry)
                samples["snapshot"].append(time.perf_counter() - start)
                start = time.perf_counter()
                packed = session_transport.pack(entry, provenance)
                samples["pack"].append(time.perf_counter() - start)
                start = time.perf_counter()
                restored, _ = session_transport.unpack(packed)
                samples["unpack"].append(time.perf_counter() - start)
                assert restored["messages"] == entry["messages"]
                start = time.perf_counter()
                async with memory.conversation("generate", identifier) as stored:
                    stored.update(entry)
                samples["persistent"].append(time.perf_counter() - start)
                persistent_bytes = memory._session_path("generate", identifier).stat().st_size
                start = time.perf_counter()
                memory.entry_digest(entry)
                samples["digest"].append(time.perf_counter() - start)
                start = time.perf_counter()
                scope = continuation.Scope(None)
                scope.observe("local", "", {"model": "fixture", "messages": entry["messages"]}, 1)
                samples["observe"].append(time.perf_counter() - start)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rows.append({"dimensions": [size, size], "frames": frames, "png_bytes_each": len(png),
                      "raw_png_bytes": frames * len(png),
                      "encoded_media_bytes": frames * len(url.split(",", 1)[1]),
                      "session_bytes": len(packed.encode("utf-8")), "setup_png_encodes": 1,
                      "persistent_file_bytes": persistent_bytes,
                      "video_preparation_calls_during_operations": 0,
                      "historical_png_encodes_during_operations": 0,
                      "median_ms": {key: statistics.median(values) * 1000 for key, values in samples.items()},
                      "tracemalloc_peak_bytes": peak, "sampled_rss": rss})
        del packed, restored, entry, url, png, pixels, buffer, scope, stored
    result = {"scope": "local synthetic PNG, three trials; persistent includes disk sync; not inference",
              "limitations": ["Constructed canonical histories, not a decoder benchmark.",
                              "2 ms RSS sampling can miss brief peaks; tracemalloc itself adds overhead.",
                              "RSS includes temporary serialization copies and native allocations.",
                              "Repeated frames share immutable string content; retained media bytes are logical totals."],
              "rows": rows}
    path = Path("docs/development/video-support/evidence/phase-03/transport-benchmarks.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(benchmark())
