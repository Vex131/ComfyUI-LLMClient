"""Synthetic orchestration diagnostics, not real-model inference qualification."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from services.retrieval import models
from services.retrieval.cache import LRUCache
from services.retrieval.embeddings import EmbeddingEngine
from services.retrieval.reranking import RerankingEngine
from services.retrieval.runtime import ModelRuntime
from tests.test_retrieval_runtime import FakeEmbedding, FakeReranker, FakeTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    timings = {}
    def measure(name, function, count=1):
        start = time.perf_counter()
        for _ in range(count):
            value = function()
        timings[name] = {"seconds": time.perf_counter() - start, "operations": count}
        return value
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "model"
        root.mkdir()
        for name in ("config.json", "tokenizer.json"):
            (root / name).write_text("{}")
        (root / "model.safetensors").write_bytes(b"x" * (4 * 1024**2))
        revision = measure("initial_content_verification", lambda: models.model_identity(root))
        settings = Path(directory) / "settings.json"
        settings.write_text(json.dumps({"runtime": {
            "identity_policy": "immutable_revision", "immutable_revisions": {str(root): revision}}}))
        registry = models.ModelRegistry({})
        registry.register("embedding", root, profile=models.ModelProfile(
            "embedding", "embedding", "sentence-transformers", 2, 16384))
        registry.register("reranker", root, profile=models.ModelProfile(
            "reranker", "reranking", "cross-encoder", max_tokens=16384))
        runtime = ModelRuntime(max_bytes=64 * 1024**2, residency="resident")
        loads = {"embedding": 0, "reranker": 0}
        def load_embedding(*_):
            loads["embedding"] += 1
            backend = FakeEmbedding()
            backend.max_seq_length = 16384
            return backend
        def load_reranker(*_):
            loads["reranker"] += 1
            backend = FakeReranker()
            backend.max_length = 16384
            return backend
        embedding = EmbeddingEngine(registry, runtime, load_embedding, LRUCache(),
                                    tokenizer_factory=lambda _: (FakeTokenizer(), 16384))
        reranker = RerankingEngine(registry, runtime, load_reranker)
        with patch.dict(os.environ, {"COMFYUI_LLMCLIENT_RETRIEVAL_SETTINGS": str(settings)}):
            models.invalidate_model_identity()
            with patch.object(models, "model_identity", wraps=models.model_identity) as hashes:
                measure("first_tokenizer_only_count", lambda: embedding.token_count("embedding", ["apple"]))
                assert loads["embedding"] == 0
                measure("warm_verified_identity", lambda: models.cached_model_identity(root), 100)
                envelope = ["a" * 1000 for _ in range(16)]
                cold = measure("fake_cold_embedding", lambda: embedding.embed("embedding", envelope))
                measure("fake_warm_embedding", lambda: embedding.embed("embedding", envelope), 20)
                measure("query_cache_fill", lambda: embedding.embed("embedding", ["apple"], purpose="query"))
                runtime.release()
                before = loads["embedding"]
                measure("validated_query_cache_hit", lambda: embedding.embed(
                    "embedding", ["apple"], purpose="query"), 100)
                assert loads["embedding"] == before
                measure("fake_cold_rerank", lambda: reranker.rerank("reranker", "apple", ["apple", "banana"]))
                measure("fake_warm_rerank", lambda: reranker.rerank(
                    "reranker", "apple", ["apple", "banana"]), 20)
                report = {"synthetic": True, "timings": timings, "backend_loads": loads,
                          "full_hash_calls_after_pin_setup": hashes.call_count,
                          "logical_weight_bytes": 4 * 1024**2,
                          "query_cache_hit_extra_model_loads": loads["embedding"] - before,
                          "response_bytes": len(json.dumps(cold).encode("utf-8")),
                          "illustria_utf8_input_bytes": sum(len(v.encode("utf-8")) for v in envelope),
                          "physical_device_writes": "NOT MEASURED",
                          "live_latency_quality_gpu": "NOT RUN"}
        runtime.release()
        models.invalidate_model_identity()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
