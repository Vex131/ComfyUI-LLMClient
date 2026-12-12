"""Synthetic continuity/transport overhead only; never contacts inference."""
import base64
import json
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import continuation, session_transport


def benchmark():
    rows = []
    for multimodal in (False, True):
        for target in (4096, 16384, 65536):
            content = "qualification context " * (target // 5)
            if multimodal:
                content = [{"type": "text", "text": content}, {"type": "image_url", "image_url": {
                    "url": "data:image/png;base64," + base64.b64encode(b"fixture" * 18000).decode("ascii")}}]
            messages = [{"role": "system", "content": "stable instructions"},
                        {"role": "user", "content": content}]
            assistant = {"role": "assistant", "content": "OK"}
            payload = {"model": "fixture", "messages": messages}
            initial = continuation.Scope(None, "prefer")
            initial.observe("http://fixture/v1/chat/completions", "", payload, 1)
            live = initial.finish(assistant, direct=True)
            entry = session_transport.empty()
            entry.update(messages=messages[1:] + [assistant], live_continuation=live)
            provenance = {"persistent": False, "turns": [], "omitted": False}
            following = dict(payload, messages=messages + [assistant, {"role": "user", "content": "next"}])
            transport, observe = [], []
            tracemalloc.start()
            for _ in range(5):
                start = time.perf_counter()
                packed = session_transport.pack(entry, provenance)
                unpacked, _ = session_transport.unpack(packed)
                transport.append(1000 * (time.perf_counter() - start))
                start = time.perf_counter()
                scope = continuation.Scope(unpacked["live_continuation"], "prefer")
                scope.observe("http://fixture/v1/chat/completions", "", following, 1)
                assert scope.status == "unverified"
                observe.append(1000 * (time.perf_counter() - start))
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            rows.append({"target_text_tokens_approximate": target, "multimodal_synthetic": multimodal,
                         "transport_bytes": len(packed.encode("utf-8")),
                         "live_descriptor_bytes": len(json.dumps(live).encode("utf-8")),
                         "pack_unpack_median_ms": statistics.median(transport),
                         "continuation_observe_median_ms": statistics.median(observe),
                         "traced_peak_bytes": peak})
    artifact = Path("artifacts/session-continuity-transport.json")
    artifact.parent.mkdir(exist_ok=True)
    artifact.write_text(json.dumps({"kind": "synthetic CPU, five trials, tracemalloc enabled",
                                    "not_inference_throughput_certification": True, "rows": rows}, indent=2),
                        encoding="utf-8")
    print(artifact.read_text(encoding="utf-8"))


if __name__ == "__main__":
    benchmark()
