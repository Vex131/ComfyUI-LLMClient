#!/usr/bin/env python3
"""Opt-in evaluation of frozen generic evidence labels; never tunes a threshold."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "evidence_verification.json"
HELDOUT_FIXTURE = ROOT / "tests" / "fixtures" / "evidence_verification_heldout.json"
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
    mapped = {}
    for candidate in candidates:
        if not isinstance(candidate, dict):
            return "invalid_response", None
        index = candidate.get("index")
        label, quotes = candidate.get("classification"), candidate.get("quotes")
        if (type(index) is not int or not 0 <= index < len(items) or index in mapped
                or not isinstance(label, str) or label not in LABELS
                or not isinstance(quotes, list) or len(quotes) > 4
                or any(not isinstance(q, str) or not q or len(q) > 1024 or q not in items[index]["text"]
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--authorize-live", action="store_true")
    parser.add_argument("--fixture", choices=("development", "heldout"), default="development")
    parser.add_argument("--evidence-policy", choices=("classification", "strict"), default="classification")
    args = parser.parse_args(argv)
    if not args.authorize_live:
        parser.error("Real verification requires explicit --authorize-live and isolated operator-approved resources.")
    target = urllib.parse.urlsplit(args.provider)
    if (target.scheme not in ("http", "https") or not target.netloc or
            target.username or target.password or target.query or target.fragment):
        parser.error("Use a provider origin without credentials, query or fragment.")
    if args.output.exists():
        parser.error("Output already exists; preserve previous measurements.")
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
