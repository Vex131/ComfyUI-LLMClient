"""Opt-in, bounded HTTP qualification; does not configure or administer the provider."""
import argparse
import json
import math
import os
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/reranking_narrative.json"
MODEL = "Qwen/Qwen3-Reranker-4B"
EMBED = "sentence-transformers/all-MiniLM-L6-v2"
INSTRUCTION = ("Retrieve passages from a fictional narrative containing direct or reasonably inferable evidence relevant to the query. "
               "Distinguish character identities, aliases, temporal states, transformations, hypothetical events, dreams, dialogue and actual narrative events. "
               "Shared character names or locations alone are insufficient. Preserve evidence that explicitly contradicts the queried proposition.")
SAFE_FIELDS = ("model", "canonical_model", "revision", "identity", "requested_precision",
               "actual_precision", "requested_device", "device", "score_semantics",
               "instruction_supported", "custom_instruction_applied")


def request(base, path, body=None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    token = os.environ.get("COMFYUI_LLMCLIENT_QUALIFICATION_TOKEN")
    if token and path.startswith("/llmclient/"):
        if len(token) > 512 or any(c.isspace() for c in token):
            raise ValueError("Invalid private qualification credential")
        headers["Authorization"] = "Bearer " + token
    req = urllib.request.Request(base.rstrip("/") + path, data=data,
                                 headers=headers)
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None
    opener = urllib.request.build_opener(NoRedirect())
    with opener.open(req, timeout=300) as response:
        return json.load(response)


def validate_rerank(response, count, top_n, expected_uuid, custom):
    if response.get("model") != MODEL or response.get("canonical_model") != MODEL:
        raise ValueError("Unexpected reranker model")
    for key in ("revision", "identity"):
        value = response.get(key)
        if (not isinstance(value, str) or len(value) != 64
                or any(c not in "0123456789abcdef" for c in value)):
            raise ValueError("Missing or invalid reranker revision/identity")
    if (response.get("actual_precision") != "bf16" or
            not str(response.get("device", "")).startswith("cuda") or
            not isinstance(response.get("physical_device"), dict) or
            response["physical_device"].get("uuid") != expected_uuid):
        raise ValueError("Reranker runtime identity mismatch")
    if custom and (response.get("instruction_supported") is not True or
                   response.get("custom_instruction_applied") is not True):
        raise ValueError("Custom instruction not applied")
    rows = response.get("results")
    if not isinstance(rows, list) or len(rows) != top_n:
        raise ValueError("Invalid result count")
    seen = set()
    previous = None
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid result")
        index, score = row.get("index"), row.get("relevance_score")
        if (type(index) is not int or not 0 <= index < count or index in seen or
                type(score) not in (int, float) or not math.isfinite(score)):
            raise ValueError("Invalid result index or score")
        order = (-score, index)
        if previous is not None and order < previous:
            raise ValueError("Invalid result order")
        seen.add(index)
        previous = order
    batches = response.get("batches")
    if (not isinstance(batches, list) or not batches or any(
            not isinstance(b, dict) or any(type(b.get(k)) is not int or b[k] <= 0
                                          for k in ("candidates", "padded_tokens"))
            for b in batches) or sum(b["candidates"] for b in batches) != count):
        raise ValueError("Invalid batch accounting")


def sanitize_rerank(response):
    result = {k: response[k] for k in SAFE_FIELDS if isinstance(response.get(k), (str, bool))}
    result["results"] = [{"index": row["index"], "relevance_score": row["relevance_score"]}
                         for row in response["results"]]
    for field, keys in (("physical_device", ("name", "uuid")), ("usage", ("input_tokens",)),
                         ("timing", ("seconds", "inference_seconds")), ("memory", ("free_bytes", "total_bytes",
                         "allocated_bytes", "reserved_bytes", "peak_allocated_bytes", "peak_reserved_bytes"))):
        value = response.get(field)
        if isinstance(value, dict):
            result[field] = {k: value[k] for k in keys if k in value and
                             (value[k] is None or type(value[k]) in (str, int, float))}
    result["batches"] = [{k: b[k] for k in ("candidates", "padded_tokens")}
                         for b in response["batches"]]
    return result


def summarize(case, response):
    ranking = [{"index": row["index"], "grade": case["documents"][row["index"]]["grade"],
                "contradiction": case["documents"][row["index"]].get("contradiction", False)}
               for row in response["results"]]
    first = next((i for i, row in enumerate(ranking, 1) if row["grade"] > 0), None)
    return {"ranking": ranking, "relevant_count": sum(r["grade"] > 0 for r in ranking),
            "reciprocal_rank": 1 / first if first else 0.0}


def validate_embedding(response, expected_identity, expected_revision):
    rows = response.get("data")
    if (response.get("model") != EMBED or response.get("device") != "cpu" or
            response.get("identity") != expected_identity or
            response.get("revision") != expected_revision or
            not isinstance(rows, list) or len(rows) != 1 or rows[0].get("index") != 0):
        raise ValueError("Embedding identity or response mismatch")
    vector = rows[0].get("embedding")
    if (not isinstance(vector, list) or len(vector) != 384 or
            any(type(x) not in (int, float) or not math.isfinite(x) for x in vector) or
            not any(vector)):
        raise ValueError("Invalid embedding vector")


def run(args, output):
    cases = json.loads(FIXTURE.read_text(encoding="utf-8"))["cases"]
    for value, prefix in ((args.expected_embedding_identity, "597697"),
                          (args.expected_embedding_revision, "d7f447")):
        if (not isinstance(value, str) or len(value) != 64 or
                not value.startswith(prefix) or any(c not in "0123456789abcdef" for c in value)):
            raise ValueError("Full expected embedding identity and revision are required")
    queue = request(args.base, "/queue")
    if (not isinstance(queue, dict) or queue.get("queue_running") != [] or
            queue.get("queue_pending") != []):
        raise ValueError("Queue not empty or unavailable")
    output["queue_empty_at_discovery"] = True
    output["exclusivity"] = "Operator must ensure exclusivity; queue check is not a lock."
    models = request(args.base, "/llmclient/v1/models")
    status = request(args.base, "/llmclient/v1/status")
    data = models.get("data")
    if not isinstance(data, list) or not any(
            m.get("id") == MODEL and m.get("installed") and m.get("externally_enabled")
            for m in data if isinstance(m, dict)):
        raise ValueError("Reranker unavailable in discovery")
    runtime = status.get("runtime")
    output["discovery"] = {"runtime_busy": runtime.get("busy") if isinstance(runtime, dict) else None,
                           "cold_eligibility": "unknown; status cannot guarantee a cold model"}
    if isinstance(runtime, dict) and runtime.get("busy") is True:
        raise ValueError("Runtime busy")

    revisions = set()
    identities = {}
    def score(query, docs, instruction=None):
        body = {"model": MODEL, "query": query, "documents": docs, "top_n": len(docs)}
        if instruction is not None:
            body["instruction"] = instruction
        start = time.perf_counter()
        response = request(args.base, "/llmclient/v1/rerank", body)
        elapsed = time.perf_counter() - start
        validate_rerank(response, len(docs), len(docs), args.expected_gpu_uuid, instruction is not None)
        revisions.add(response["revision"])
        if len(revisions) != 1:
            raise ValueError("Reranker revision changed during qualification")
        previous = identities.setdefault(instruction, response["identity"])
        if previous != response["identity"]:
            raise ValueError("Reranker compatibility identity changed during qualification")
        return {"http_seconds": elapsed, "candidates_per_second": len(docs) / elapsed if elapsed else None,
                "response": sanitize_rerank(response)}

    # The first inference after discovery is measured separately; coldness is not asserted.
    first = cases[0]
    output["first_inference"] = score(first["query"], [d["text"] for d in first["documents"]])
    output["first_inference"]["cold"] = "unknown"
    embedding = request(args.base, "/llmclient/v1/embeddings", {"model": EMBED, "input": ["A small synthetic sentence."]})
    validate_embedding(embedding, args.expected_embedding_identity, args.expected_embedding_revision)
    output["embedding_smoke"] = {"model": embedding["model"], "identity": embedding["identity"],
                                 "revision": embedding["revision"], "device": embedding["device"],
                                 "vector_count": 1, "dimensions": 384,
                                 "identity_validation": "full expected values"}
    docs = [d["text"] for case in cases for d in case["documents"]]
    extended = " ".join(["The traveler considered the evidence and continued along the quiet road."] * 24)
    output["benchmarks"] = []
    for count in (1, 4, 8, 16, 32):
        candidates = [docs[i % len(docs)] + (" " + extended if i % 2 else "") for i in range(count)]
        for repeat in range(2):
            entry = score("What happened in the narrative?", candidates)
            entry.update(candidates=count, repeat=repeat + 1, lengths="mixed short and moderately long")
            output["benchmarks"].append(entry)
    output["narrative"] = []
    for case in cases:
        for label, instruction in (("generic", None), ("narrative", INSTRUCTION)):
            entry = score(case["query"], [d["text"] for d in case["documents"]], instruction)
            entry.update(case=case["id"], instruction=label, **summarize(case, entry["response"]))
            output["narrative"].append(entry)
    output["idle_cleanup"] = "not verified"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize-live", action="store_true")
    parser.add_argument("--base", default="http://127.0.0.1:8189")
    parser.add_argument("--expected-gpu-uuid", default="GPU-0e1fc2bd-a9a4-670b-b102-3971a4e89f53")
    parser.add_argument("--expected-embedding-identity", help="Full expected MiniLM identity beginning 597697")
    parser.add_argument("--expected-embedding-revision", help="Full expected MiniLM revision beginning d7f447")
    parser.add_argument("--output", default=str(ROOT / "docs/run-artifacts/qwen3-reranker-4b-provider-qualification/live-results.json"))
    args = parser.parse_args(argv)
    if not args.authorize_live:
        parser.error("network and inference require --authorize-live")
    result = {"status": "incomplete", "score_interpretation": "Relevance scores are not factual entailment or truth probabilities.",
              "idle_cleanup": "not verified"}
    try:
        run(args, result)
        result["execution_status"] = "complete"
        result["status"] = "partial"
        result["remaining_gates"] = ["live cancellation", "idle residency cleanup",
                                     "independent assessment of observed relevance and resource measurements"]
        code = 0
    except Exception:
        # Never persist server error bodies, paths, or exception text.
        result["failure"] = "Qualification failed; inspect provider locally."
        code = 1
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
