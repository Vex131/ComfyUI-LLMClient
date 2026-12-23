"""Offline synthetic benchmark; writes a JSON report to stdout."""
import json
import pathlib
import sys
import tempfile
import time
import tracemalloc
import argparse
import statistics

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from test_retrieval_storage import retrieval, embed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=pathlib.Path)
    parser.add_argument("--dimensions", type=int, default=384)
    parser.add_argument("--counts", type=int, nargs="+", default=[1000, 10000, 50000])
    parser.add_argument("--disk-bytes", type=int, default=512 * 1024 * 1024)
    args = parser.parse_args(argv)
    if not 2 <= args.dimensions <= 4096:
        parser.error("--dimensions must be 2–4096")
    if any(count < 1 for count in args.counts) or args.disk_bytes < 1024 * 1024:
        parser.error("counts must be positive and disk budget at least 1 MiB")
    report = []
    for count in args.counts:
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "bench.db"
            quotas = {"chunks": count + 10, "retained_chunks": 3 * count + 30,
                      "bytes": 50_000_000, "disk_bytes": args.disk_bytes}
            store = retrieval.RetrievalStore(path, quotas=quotas)
            collection = store.create_collection("bench", "synthetic")
            other = store.create_collection("bench", "other")
            store.put_document("bench", other, "auxiliary", ["auxiliary collection"])
            pages = ["apple item %s" % n for n in range(count)]
            doc = store.put_document("bench", collection, "synthetic", pages)
            calls = [0]
            def versioned(model, texts, **kwargs):
                calls[0] += len(texts)
                result = embed(model, texts, **kwargs)
                for row in result["data"]:
                    row["embedding"] += [0.] * (args.dimensions - len(row["embedding"]))
                return dict(result, identity="benchmark-v1")
            def build():
                return retrieval.build_index(store, "bench", collection, versioned, "synthetic",
                                             lambda s: len(s.split()), batch_size=256,
                                             model_revision="benchmark-v1")
            tracemalloc.start()
            start = time.perf_counter()
            index = build()
            build_seconds = time.perf_counter() - start
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            latencies = {}
            writes = []
            def trace(statement):
                command = statement.lstrip().split(None, 1)[0].upper() if statement.strip() else ""
                if command in {"INSERT", "UPDATE", "DELETE", "CREATE", "DROP", "ALTER", "REPLACE"}:
                    writes.append(command)
            store.db.set_trace_callback(trace)
            for mode in ("lexical", "semantic", "hybrid"):
                trials = []
                for _ in range(3):
                    start = time.perf_counter()
                    result = retrieval.search(store, "bench", collection, "apple", mode=mode,
                                              embed=versioned, model="synthetic")
                    trials.append(time.perf_counter() - start)
                latencies[mode] = {"median_seconds": statistics.median(trials),
                                   "trials_seconds": trials}
            start = time.perf_counter()
            retrieval.search(store, "bench", collection, "apple", mode="lexical",
                             neighbors=2, context_bytes=16000, passage_limit=20)
            context_seconds = time.perf_counter() - start
            store.db.set_trace_callback(None)
            store.close()
            store = retrieval.RetrievalStore(path, quotas=quotas)
            calls[0] = 0
            start = time.perf_counter()
            reused = build()
            reuse_seconds = time.perf_counter() - start
            assert reused == index and calls[0] == 0
            pages.append("apple new item")
            store.put_document("bench", collection, "synthetic", pages, doc)
            calls[0] = 0
            start = time.perf_counter()
            build()
            incremental_seconds = time.perf_counter() - start
            assert calls[0] == 1
            report.append({"chunks": count, "collections": 2, "build_seconds": build_seconds,
                           "dimensions": args.dimensions, "search": latencies,
                           "lexical_with_expansion_seconds": context_seconds,
                           "restart_reuse_seconds": reuse_seconds,
                           "incremental_seconds": incremental_seconds, "incremental_embedded": calls[0],
                           "storage_bytes": store.disk_usage(), "traced_peak_bytes": peak,
                           "search_sql_write_count": len(writes),
                           "search_sql_write_operations": writes,
                           "search_results": len(result)})
            store.close()
    output = {"synthetic": True, "memory_measurement": "Python tracemalloc, not process RSS",
              "real_model_load_embedding_reranking_quality": "LIVE QUALIFICATION PENDING", "runs": report}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
