"""Offline synthetic incremental storage benchmark; no model or network required."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import tracemalloc
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "incremental_benchmark_package", ROOT / "services" / "retrieval" / "__init__.py",
    submodule_search_locations=[str(ROOT / "services" / "retrieval")])
package = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = package
spec.loader.exec_module(package)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", type=int, default=50000, choices=range(1, 50001), metavar="N")
    parser.add_argument("--lexical-snapshot", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    count = args.chunks
    if args.lexical_snapshot:
        benchmark_snapshot(count, args.output)
        return
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "index.sqlite"
        store = package.RetrievalStore(path, {"chunks": count + 1, "retained_chunks": count * 2 + 1,
                                              "disk_bytes": 1024 * 1024 * 1024})
        collection = store.create_collection("benchmark", "synthetic")
        pages = ["passage %06d" % i for i in range(count)]
        document = store.put_document("benchmark", collection, "synthetic", pages)
        embedded = [0]
        def embed(model, texts, **kwargs):
            embedded[0] += len(texts)
            return {"identity": "benchmark-v1", "data": [
                {"embedding": [float(len(text)), 1.0]} for text in texts]}
        def build():
            return package.build_index(store, "benchmark", collection, embed, "synthetic", len,
                                       max_tokens=64, batch_size=256, model_revision="benchmark-v1")
        started = time.perf_counter()
        build()
        initial_seconds = time.perf_counter() - started
        before_payloads = store.db.execute("SELECT count(*) FROM chunk_payloads").fetchone()[0]
        before_payload_id = store.db.execute("SELECT max(id) FROM chunk_payloads").fetchone()[0]
        before_main = os.path.getsize(path)
        before_changes = store.db.total_changes
        pages[count // 2] = "changed passage"
        pages.append("appended passage")
        statements = [0, 0]
        journal_peak = [0]
        def trace(sql):
            statements[0] += 1
            if sql.lstrip().upper().startswith(("INSERT", "UPDATE", "DELETE", "REPLACE")):
                statements[1] += 1
            if statements[0] % 256 == 0:
                journal_peak[0] = max(journal_peak[0], sum(
                    os.path.getsize(str(path) + suffix) for suffix in ("-wal", "-journal")
                    if os.path.exists(str(path) + suffix)))
        embedded[0] = 0
        store.db.set_trace_callback(trace)
        tracemalloc.start()
        started = time.perf_counter()
        store.put_document("benchmark", collection, "synthetic", pages, document)
        build()
        elapsed = time.perf_counter() - started
        _, peak_python = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        store.db.set_trace_callback(None)
        result = {
            "synthetic": True,
            "initial_build_seconds": initial_seconds,
            "initial_chunks": count,
            "second_build_chunks": count + 1,
            "initial_payloads": before_payloads,
            "final_payloads": store.db.execute("SELECT count(*) FROM chunk_payloads").fetchone()[0],
            "membership_rows": store.db.execute("SELECT count(*) FROM chunk_membership").fetchone()[0],
            "new_embeddings": embedded[0],
            "elapsed_seconds": round(elapsed, 3),
            "trace_sql_statements": statements[0],
            "trace_write_statements": statements[1],
            "sqlite_total_changes_delta": store.db.total_changes - before_changes,
            "main_file_bytes_before": before_main,
            "main_file_bytes_after": os.path.getsize(path),
            "sampled_peak_journal_wal_bytes": journal_peak[0],
            "python_tracemalloc_peak_bytes": peak_python,
            "new_payload_bytes": dict(zip(("text_utf8", "vectors"), store.db.execute(
                "SELECT coalesce(sum(length(cast(text AS BLOB))),0),coalesce(sum(length(vector)),0) "
                "FROM chunk_payloads WHERE id>?", (before_payload_id,)).fetchone())),
            "process_io_bytes": None,
            "physical_nand_writes": None,
            "measurement_scope": "Synthetic offline build; traced SQL is not physical writes. "
                                 "Journal/WAL size is sampled, not cumulative I/O. tracemalloc "
                                 "excludes SQLite native memory, OS cache and allocations before the update."
        }
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
        store.close()


def benchmark_snapshot(count, output=None):
    from incremental_benchmark_package import lexical_cache, storage_policy
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "db").mkdir()
        (root / "performance").mkdir()
        store = package.RetrievalStore(root / "db" / "index.sqlite",
                                       {"chunks": count, "retained_chunks": count})
        collection = store.create_collection("bench", "synthetic")
        store.put_document("bench", collection, "synthetic",
                           ["apple passage %06d" % i for i in range(count)])
        def embed(model, texts, **kwargs):
            return {"data": [{"embedding": [1., 2.]} for _ in texts]}
        package.build_index(store, "bench", collection, embed, "model", len, max_tokens=100)
        settings = {"storage": {"performance_dir": str(root / "performance"),
                                "performance_cache_bytes": 128 * 1024**2}}
        lexical_cache._CACHE.clear()
        with patch.object(storage_policy, "load_settings", return_value=settings):
            times = []
            for _ in range(3):
                started = time.perf_counter()
                package.search(store, "bench", collection, "apple", mode="lexical", limit=5)
                times.append(time.perf_counter() - started)
            files = list((root / "performance").glob("*.sqlite"))
            sizes = sum(path.stat().st_size for path in files)
            lexical_cache._CACHE.clear()
            started = time.perf_counter()
            package.search(store, "bench", collection, "apple", mode="lexical", limit=5)
            reload_time = time.perf_counter() - started
            result = {"chunks": count, "cold_rebuild_seconds": times[0], "ram_hit_seconds": times[1],
                      "promotion_query_seconds": times[2], "snapshot_reload_query_seconds": reload_time,
                      "snapshot_admitted": bool(files), "snapshot_file_bytes": sizes,
                      "snapshot_hits": lexical_cache.stats()["snapshot_hits"],
                      "scope": "Synthetic single-process search; timings include query and eligibility filtering. "
                               "Promotion compares measured SQLite reload with initial index build. "
                                "Page cache is uncontrolled; bytes are file size, not cumulative I/O."}
            if output:
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(result, indent=2))
        lexical_cache._CACHE.clear()
        store.close()


if __name__ == "__main__":
    main()
