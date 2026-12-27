#!/usr/bin/env python3
"""Opt-in evaluation of frozen generic evidence labels; never tunes a threshold."""
import argparse
import asyncio
import hashlib
import json
import os
import time
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request
import aiohttp

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "evidence_verification.json"
HELDOUT_FIXTURE = ROOT / "tests" / "fixtures" / "evidence_verification_heldout.json"
RELIABILITY_FIXTURE = ROOT / "tests/fixtures/verification_reliability.json"
SCALE_FIXTURE = ROOT / "tests/fixtures/verification_scale.json"
LABELS = frozenset({"supporting", "contradictory", "contextual", "topically_related",
                    "unrelated", "ambiguous"})
ACCEPTED = frozenset({"supporting", "contradictory"})
RESPONSE_BYTES = 1024 * 1024
STATUSES = frozenset({"ok", "malformed", "ungrounded", "timeout", "failed", "busy", "unavailable"})


def validate_response(result, items, policy):
    """Independently validate candidate mapping, source quotes and selection."""
    if not isinstance(result, dict) or result.get("status") not in STATUSES:
        return "invalid_response", None
    status = result["status"]
    if status != "ok":
        return status, None
    candidates = result.get("candidates")
    selected = result.get("selected_indices")
    if not isinstance(candidates, list) or len(candidates) != len(items) or not isinstance(selected, list):
        return "invalid_response", None
    originals = {item.get("index", i): item for i, item in enumerate(items)}
    mapped = {}
    for candidate in candidates:
        if not isinstance(candidate, dict):
            return "invalid_response", None
        index = candidate.get("index")
        label, quotes = candidate.get("classification"), candidate.get("quotes")
        if (type(index) is not int or index not in originals or index in mapped
                or not isinstance(label, str) or label not in LABELS
                or not isinstance(quotes, list) or len(quotes) > 4
                or any(not isinstance(q, str) or not q or len(q) > 1024 or q not in originals[index]["text"]
                       for q in quotes)):
            return "invalid_response", None
        if policy == "strict" and ((label in ACCEPTED and not quotes)
                                   or any(not any(c.isalnum() for c in q) for q in quotes)):
            return "ungrounded", None
        mapped[index] = candidate
    expected_selection = {i for i, candidate in mapped.items() if candidate["classification"] in ACCEPTED}
    if (any(type(i) is not int for i in selected) or len(selected) != len(set(selected))
            or set(selected) != expected_selection):
        return "invalid_response", None
    return "ok", mapped


def read_response(stream):
    payload = stream.read(RESPONSE_BYTES + 1)
    if len(payload) > RESPONSE_BYTES:
        raise ValueError("Oversized response.")
    return json.loads(payload), len(payload)


def trials(fixture):
    primary = [case for case in fixture["cases"] if case["split"] == "primary"]
    heldout = [case for case in fixture["cases"] if case["split"] == "heldout"]
    repeated = []
    for repeat in fixture["equivalence_repeats"]:
        original = next(case for case in primary if case["id"] == repeat["case"])
        rows = [dict(row, index=index) for row, index in zip(
            original["candidates"], repeat["indices_in_original_order"], strict=True)]
        repeated.append({**original, "id": original["id"] + "-equivalent",
                         "candidates": list(reversed(rows)) if repeat.get("reverse_order") else rows})
    return primary + repeated + heldout


def assess(case, result):
    """Separate model quality from independently validated mapping and grounding."""
    status, mapped = validate_response(result, case["candidates"], "strict")
    valid = status == "ok"
    items = case["candidates"]
    candidates = result.get("candidates") if isinstance(result, dict) and result.get("status") == "ok" else None
    indices = [row["index"] for row in items]
    candidate_indices = [row.get("index") for row in candidates if isinstance(row, dict)] if isinstance(candidates, list) else []
    mapping = (isinstance(candidates, list) and len(candidates) == len(items)
               and len(candidate_indices) == len(items)
               and all(type(i) is int for i in candidate_indices)
               and len(set(candidate_indices)) == len(indices)
               and set(candidate_indices) == set(indices))
    grounded = None
    if mapping:
        originals = {row["index"]: row["text"] for row in items}
        grounded = all(
            isinstance(row.get("quotes"), list) and len(row["quotes"]) <= 4
            and all(isinstance(q, str) and bool(q) and len(q) <= 1024
                    and q in originals[row["index"]] and any(c.isalnum() for c in q)
                    for q in row["quotes"])
            and (not isinstance(row.get("classification"), str)
                 or row["classification"] not in ACCEPTED or bool(row["quotes"]))
            for row in candidates)
    correct = valid and all(mapped[row["index"]]["classification"] in row["expected"]
                            for row in case["candidates"])
    # Legacy fixtures intentionally have no binary gold labels. A permissible
    # classification is not a substitute for a selection ground truth.
    selection_labeled = all(type(row.get("expected_selected")) is bool for row in case["candidates"])
    false_accept = false_reject = selection_correct = None
    if valid and selection_labeled:
        actual = set(result["selected_indices"])
        false_accept = sum(row["index"] in actual and not row["expected_selected"]
                           for row in case["candidates"])
        false_reject = sum(row["index"] not in actual and row["expected_selected"]
                           for row in case["candidates"])
        selection_correct = false_accept == false_reject == 0
    return {"valid": valid, "mapping": mapping, "grounded": grounded,
            "expected_classification": bool(correct), "expected_selection": selection_correct,
            "classification_correct_count": sum(mapped[row["index"]]["classification"] in row["expected"]
                                                for row in items) if valid else None,
            "selection_correct_count": len(items) - false_accept - false_reject if valid and selection_labeled else None,
            "candidate_count": len(items),
            "false_accept_count": false_accept, "false_reject_count": false_reject}


def scale_cases(fixture):
    """Expand independently labeled synthetic rows into bounded batch cases."""
    cases = []
    rows = fixture["candidates"]
    for size in fixture["sizes"]:
        if type(size) is not int or size not in (6, 16, 32):
            raise ValueError("Invalid scale size.")
        candidates = [dict(rows[i % len(rows)], index=100 + i * 7) for i in range(size)]
        if any(type(row.get("expected_selected")) is not bool for row in candidates):
            raise ValueError("Scale candidates require explicit selection labels.")
        cases.append({"id": "scale-" + str(size), "split": "scale",
                      "query": fixture["query"], "candidates": candidates})
    return cases


def scale_preflight(case, config):
    """Check a locally resolved profile; never assert a remote profile matches it.

    Output reservation is a conservative one-byte-per-token bound for a
    representative complete response, not a guarantee of model output length.
    """
    from services.retrieval import verification

    items = [{"index": row["index"], "text": row["text"]} for row in case["candidates"]]
    _, sampling, _, _, _, _ = verification._resolve(config)
    representative = {"candidates": [
        {"index": row["index"], "classification": "topically_related",
         "quotes": [row["text"]], "explanation": "Evidence classification."}
        for row in items]}
    output_bound = len(json.dumps(representative, ensure_ascii=False).encode("utf-8"))
    if sampling["max_output_tokens"] < output_bound:
        return {"fits": False, "reason": "output_budget", "output_bound": output_bound}
    try:
        prefix, coverage = verification.prepare_candidates(case["query"], items, config)
    except verification.VerificationBudgetError:
        return {"fits": False, "reason": "context_or_candidate_budget", "output_bound": output_bound}
    return {"fits": len(prefix) == len(items), "reason": coverage["limiting_reason"],
            "output_bound": output_bound}


async def _reliability_request(provider, body, headers, timeout):
    # Unlike a socket-idle timeout, this includes the entire response read.
    async with asyncio.timeout(timeout):
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(
                total=timeout, ceil_threshold=float("inf"))) as session:
            async with session.post(provider.rstrip("/") + "/llmclient/v1/verify",
                                    json=body, headers=headers, allow_redirects=False) as response:
                raw = bytearray()
                async for chunk in response.content.iter_chunked(16384):
                    raw.extend(chunk)
                    if len(raw) > RESPONSE_BYTES:
                        raise ValueError("Oversized response.")
                return response.status, json.loads(raw)


async def run_reliability(args):
    data = RELIABILITY_FIXTURE.read_bytes()
    fixture = json.loads(data)
    cases = trials(fixture)
    if len(cases) > args.max_requests:
        raise ValueError("Frozen qualification exceeds the request cap.")
    started = time.monotonic()
    deadline = started + args.max_seconds
    output = {"status": "PARTIAL", "scope": "Standalone verifier only; not full retrieval acceptance.",
              "fixture_sha256": hashlib.sha256(data).hexdigest(),
              "caps": {"requests": args.max_requests, "generations": args.max_generations,
                       "seconds": args.max_seconds, "conservative_token_units": 294912},
              "cases": [], "requests": 0, "generations": 0}
    token = os.environ.get("COMFYUI_LLMCLIENT_QUALIFICATION_TOKEN")
    if token and (len(token) > 512 or any(c.isspace() for c in token)):
        raise ValueError("Invalid private qualification credential.")
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token

    try:
        for case in cases:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or output["generations"] + 2 > args.max_generations:
                output["stop_reason"] = "authorization_cap"
                break
            config = {**fixture["config"], "profile": args.profile}
            if args.instruction:
                config["instruction"] = args.instruction
            body = {"query": case["query"], "candidates": [
                {"index": row["index"], "text": row["text"]} for row in case["candidates"]],
                "config": config}
            begin = time.monotonic()
            output["requests"] += 1
            try:
                status, result = await _reliability_request(
                    args.provider, body, headers, min(remaining, 125))
                if not isinstance(result, dict):
                    raise ValueError("Invalid response shape.")
            except Exception:
                output["stop_reason"] = "transport_or_response_uncertain"
                output["uncertain_request"] = case["id"]
                break
            attempts = result.get("attempts")
            if type(attempts) is not int or not 0 <= attempts <= 2:
                output["stop_reason"] = "corrected_backend_not_loaded_or_contract_invalid"
                break
            output["generations"] += attempts
            measurement = assess(case, result) if 200 <= status < 300 else {
                "valid": False, "mapping": False, "grounded": None, "expected_classification": False,
                "expected_selection": None, "classification_correct_count": None,
                "selection_correct_count": None, "candidate_count": len(case["candidates"]),
                "false_accept_count": None, "false_reject_count": None}
            entry = {"case": case["id"], "split": case["split"], "http_status": status,
                     "seconds": time.monotonic() - begin, **measurement}
            entry["result"] = {key: result.get(key) for key in (
                "status", "error_code", "validation_category", "attempts", "attempt_diagnostics",
                "resource_state", "remote_state", "profile_identity", "selected_indices", "candidates")}
            output["cases"].append(entry)
            if (result.get("remote_state") not in ("completed", "not_started")
                    or result.get("resource_state") != "available"):
                output["stop_reason"] = "resource_uncertain"
                break
        entries = output["cases"]
        output["summary"] = {
            "completed_requests": len(entries), "planned_requests": len(cases),
            "first_attempt_malformed": sum(bool(e["result"]["attempt_diagnostics"]) and
                e["result"]["attempt_diagnostics"][0]["status"] == "malformed" for e in entries),
            "recovered": sum(e["result"]["attempts"] == 2 and e["valid"] for e in entries),
            "final_valid": sum(e["valid"] for e in entries),
            "quality_expected": sum(e["expected_classification"] for e in entries),
            "selection_labeled_cases": sum(e["expected_selection"] is not None for e in entries),
            "selection_correct_cases": sum(e["expected_selection"] is True for e in entries),
            "classification_labeled_candidates": sum(e["candidate_count"] for e in entries if e["valid"]),
            "classification_correct_candidates": sum(e["classification_correct_count"] or 0 for e in entries),
            "selection_labeled_candidates": sum(e["candidate_count"] for e in entries if e["expected_selection"] is not None),
            "selection_correct_candidates": sum(e["selection_correct_count"] or 0 for e in entries),
            "false_accept_count": (sum(e["false_accept_count"] or 0 for e in entries)
                                   if any(e["expected_selection"] is not None for e in entries) else None),
            "false_reject_count": (sum(e["false_reject_count"] or 0 for e in entries)
                                   if any(e["expected_selection"] is not None for e in entries) else None)}
    finally:
        output["elapsed_seconds"] = time.monotonic() - started
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": output["status"], "summary": output.get("summary"),
                      "stop_reason": output.get("stop_reason")}))
    summary = output.get("summary", {})
    return 0 if (summary.get("quality_expected") == len(cases)
                 and summary.get("selection_correct_cases") == summary.get("selection_labeled_cases")) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--authorize-live", action="store_true")
    parser.add_argument("--fixture", choices=("development", "heldout", "reliability"), default="development")
    parser.add_argument("--evidence-policy", choices=("classification", "strict"), default="classification")
    parser.add_argument("--resources-confirmed", action="store_true")
    parser.add_argument("--instruction", default="")
    parser.add_argument("--max-requests", type=int, default=18)
    parser.add_argument("--max-generations", type=int, default=36)
    parser.add_argument("--max-seconds", type=float, default=900)
    args = parser.parse_args(argv)
    if not args.authorize_live:
        parser.error("Real verification requires explicit --authorize-live and isolated operator-approved resources.")
    target = urllib.parse.urlsplit(args.provider)
    if (target.scheme not in ("http", "https") or not target.netloc or
            target.username or target.password or target.query or target.fragment):
        parser.error("Use a provider origin without credentials, query or fragment.")
    if args.output.exists():
        parser.error("Output already exists; preserve previous measurements.")
    if args.fixture == "reliability":
        if not args.resources_confirmed:
            parser.error("Confirm reconciled quarantine, idle queues and non-competing GPU routes.")
        if not (1 <= args.max_requests <= 20 and 1 <= args.max_generations <= 36
                and 0 < args.max_seconds <= 900):
            parser.error("Caps exceed this bounded qualification scope.")
        return asyncio.run(run_reliability(args))
    data = (HELDOUT_FIXTURE if args.fixture == "heldout" else FIXTURE).read_bytes()
    fixture = json.loads(data)
    token = os.environ.get("COMFYUI_LLMCLIENT_QUALIFICATION_TOKEN")
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    trials, requests = [], []
    for row in fixture:
        items = row.get("candidates", [row])
        body = {"query": row["query"],
                "candidates": [{"index": i, "text": item["text"]} for i, item in enumerate(items)],
                "config": {"profile": args.profile, "max_candidates": len(items),
                           "context": row.get("context", {}),
                           "accepted_classes": sorted(ACCEPTED),
                           "evidence_policy": args.evidence_policy}}
        request_data = json.dumps(body).encode("utf-8")
        request = urllib.request.Request(args.provider.rstrip("/") + "/llmclient/v1/verify",
                                         data=request_data, headers=headers)
        started = time.monotonic()
        result, mapped, response_bytes = {}, None, None
        try:
            try:
                with urllib.request.urlopen(request, timeout=310) as response:
                    result, response_bytes = read_response(response)
                response_status, mapped = validate_response(result, items, args.evidence_policy)
            except urllib.error.HTTPError as exc:
                with exc:
                    error, response_bytes = read_response(exc)
                # HTTP errors are never qualified, even if the body claims success.
                response_status = error.get("status") if isinstance(error, dict) else None
                if response_status not in STATUSES - {"ok"}:
                    response_status = "http_error"
        except (ValueError, TypeError, AttributeError):
            response_status = "invalid_response"
        except (urllib.error.URLError, OSError, KeyError):
            # Do not serialize transport errors containing private URLs/headers.
            response_status = "transport_error"
        elapsed = time.monotonic() - started
        valid = mapped is not None
        requests.append({"status": response_status, "elapsed_seconds": elapsed,
                         "request_bytes": len(request_data), "response_bytes": response_bytes,
                         "query_bytes": len(row["query"].encode("utf-8")),
                         "candidate_bytes": [len(item["text"].encode("utf-8")) for item in items],
                         "total_candidate_bytes": sum(len(item["text"].encode("utf-8")) for item in items),
                         "context_bytes": len(json.dumps(row.get("context", {}), ensure_ascii=False).encode("utf-8")),
                         "configured_candidate_cap": len(items), "http_response_byte_cap": RESPONSE_BYTES,
                         "provider_input_limit": "UNVERIFIED", "provider_output_token_cap": "UNVERIFIED",
                         "output_token_usage": "UNVERIFIED"})
        for i, item in enumerate(items):
            actual = mapped[i]["classification"] if valid else None
            trials.append({"case": item.get("case", row["case"]), "expected": item["label"],
                           "status": "qualified" if valid else "unqualified",
                           "response_status": response_status, "actual": actual,
                           "quotes": mapped[i]["quotes"] if valid else [],
                           "matches_expected": valid and actual == item["label"],
                           "selected": actual in ACCEPTED if valid else None})
    qualified = sum(trial["status"] == "qualified" for trial in trials)
    matched = sum(trial["matches_expected"] for trial in trials)
    report = {
        "status": "MEASURED" if qualified == len(trials) else "PARTIAL",
        "fixture_sha256": hashlib.sha256(data).hexdigest(),
        "fixture": args.fixture, "evidence_policy": args.evidence_policy,
        "cases": len(trials), "qualified": qualified, "matched_expected": matched,
        "false_accept_count": sum(t["selected"] is True and t["expected"] not in ACCEPTED for t in trials),
        "false_reject_count": sum(t["selected"] is False and t["expected"] in ACCEPTED for t in trials),
        "malformed_rate": sum(r["status"] in ("malformed", "invalid_response") for r in requests) / len(requests),
        "grounding_failure_rate": sum(r["status"] == "ungrounded" for r in requests) / len(requests),
        "provider_failure_rate": sum(r["status"] in ("failed", "timeout", "transport_error", "http_error")
                                     for r in requests) / len(requests),
        "error_rate": sum(r["status"] != "ok" for r in requests) / len(requests),
        "mean_latency_seconds": sum(r["elapsed_seconds"] for r in requests) / len(requests),
        "interpretation": "Small synthetic evaluation, not proof of generalization or factual truth.",
        "requests": requests, "trials": trials,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("status", "cases", "qualified", "matched_expected")}))
    return 0 if qualified == matched == len(trials) else 1


if __name__ == "__main__":
    raise SystemExit(main())
