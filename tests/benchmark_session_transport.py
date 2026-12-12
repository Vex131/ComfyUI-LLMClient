"""Synthetic transport-only profile; excludes provider work and host queue time."""
import base64
import gc
import json
from pathlib import Path
import statistics
import sys
import time
import tracemalloc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import session_transport


def benchmark():
    results = []
    image = "data:image/png;base64," + base64.b64encode(b"fixture" * 10000).decode("ascii")
    for multimodal in (False, True):
        entry = session_transport.empty()
        for execution in range(1, 21):
            content = ([{"type": "text", "text": "Synthetic image review " + "history " * 1000},
                        {"type": "image_url", "image_url": {"url": image}}]
                       if multimodal else "Synthetic history " * 1000)
            entry["messages"].extend([{"role": "user", "content": content},
                                      {"role": "assistant", "content": "Synthetic answer " * 1000}])
            if execution not in (1, 5, 10, 20):
                continue
            provenance = {"persistent": False, "turns": [], "omitted": False}
            durations, cpu = [], []
            gc.collect()
            tracemalloc.start()
            for _ in range(5):
                started, cpu_started = time.perf_counter(), time.process_time()
                encoded = session_transport.pack(entry, provenance)
                decoded, _ = session_transport.unpack(encoded)
                assert decoded["messages"] == entry["messages"]
                cpu.append(time.process_time() - cpu_started)
                durations.append(time.perf_counter() - started)
                del decoded
            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            results.append({"multimodal": multimodal, "turns": execution,
                            "transport_bytes": len(encoded.encode("utf-8")),
                            "pack_unpack_median_ms": statistics.median(durations) * 1000,
                            "cpu_median_ms": statistics.median(cpu) * 1000,
                            "traced_current_bytes": current, "traced_peak_bytes": peak})
    path = Path("artifacts/session-transport-performance.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"scope": "synthetic Python pack/unpack, 5 trials, tracemalloc enabled",
                                "results": results}, indent=2), encoding="utf-8")
    print(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    benchmark()
