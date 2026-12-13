"""Opt-in live-provider comparison; run only after user-confirmed host restart.

Uses disposable prompts and new session identities. Never unloads, clears caches,
changes server settings, or reads existing conversations. Credentials are resolved
by the existing store and are never included in the evidence artifact.
"""
import argparse
import asyncio
import json
import re
import sys
import time
import uuid
import hashlib
from pathlib import Path

import aiohttp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from providers import client
from core.stats import RunStats, _input_accounting
from tests.check_execution_status_http import Client

SYSTEM = "Read the conversation evidence. Answer the latest request with only the word OK."
FOLLOWUP = "Continue using the earlier evidence. Reply OK."


def evidence_identity(value):
    """Correlate arbitrary identifiers without persisting embedded credentials."""
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def safe_runtime_metadata(value):
    """Only bounded numeric/Boolean capacity evidence and known status values."""
    if not isinstance(value, dict):
        return {}
    result = {}
    for name in ("max_context", "slot_n_ctx", "total_n_ctx"):
        item = value.get(name)
        if type(item) is int and 0 <= item <= 10485760:
            result[name] = item
    for name in ("images", "loaded"):
        if type(value.get(name)) is bool:
            result[name] = value[name]
    if value.get("status") in ("ok", "ready", "loading", "error"):
        result["status"] = value["status"]
    return result


def metric(stats, name):
    match = re.search(r"^" + re.escape(name) + r":\s+([0-9.,]+)", stats, re.MULTILINE)
    return float(match[1].replace(",", "")) if match else None


def measurement(request):
    usage = request.get("usage") or {}
    total = usage.get("prompt_tokens")
    details = usage.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    _, inclusive, _, approximate, compatible = _input_accounting(request)
    raw = request.get("raw_usage", usage)
    measured_input = (total if type(total) is int and raw.get("prompt_tokens") == total
                      and compatible and not approximate and total == inclusive else None)
    valid = (measured_input is not None and type(cached) is int and 0 <= cached <= total)
    timings = request.get("timings") or {}
    return {
        "input_tokens": measured_input,
        "input_token_source": "provider-reported" if measured_input is not None else "unverified",
        "cached_input_tokens": cached,
        "new_input_tokens": total - cached if valid else None,
        "ttft_seconds": (request["first"] - request["start"]) if request.get("first") else None,
        "prompt_processing_ms": timings.get("prompt_ms"),
        "total_seconds": request["end"] - request["start"],
        "evidence": "provider usage/timings; client monotonic timing",
    }


def assess_reuse(eligible, total, cached, new, *, status, reason):
    """A conservative eligible-prefix bound, never a raw cache-count ratio."""
    counts = (eligible, total, cached, new)
    if any(type(value) is not int or not 0 <= value <= 10**12 for value in counts):
        return {"outcome": "UNVERIFIED", "reason": "missing_or_invalid_measured_counts"}
    if (eligible <= 0 or total < eligible or cached > total or cached + new != total):
        return {"outcome": "UNVERIFIED", "reason": "contradictory_input_accounting"}
    if reason != "provider_reported_current_request_cache_tokens" or status not in ("reused", "partial"):
        return {"outcome": "UNVERIFIED", "reason": "inherited_structural_boundary_not_confirmed"}
    if (status == "reused" and new != 0) or (status == "partial" and not (cached > 0 and new > 0)):
        return {"outcome": "UNVERIFIED", "reason": "contradictory_cache_status"}
    # Aggregate cache counts need not identify which input blocks were served.
    # Give the entire noneligible suffix to that count first; only the remainder
    # is defensible evidence for the inherited portion. This deliberately
    # undercounts providers with documented contiguous-prefix accounting.
    inherited_cached_minimum = max(0, cached - (total - eligible))
    percent = 100 * inherited_cached_minimum / eligible
    return {"outcome": "PASS" if percent >= 95 else "BELOW_TARGET",
            "reason": "compatible_boundary_and_conservative_provider_usage_bound",
            "eligible_cached_tokens_lower_bound": inherited_cached_minimum,
            "eligible_prefix_reuse_percent_lower_bound": percent}


def evidence_text(target, nonce):
    return "Synthetic qualification " + nonce + "\n" + "".join(
        f"Record {i:05d}: Cedar Lighthouse signal is violet; retain this evidence.\n"
        for i in range(max(1, target // 17))) + "\nReply OK."


def inputs(provider, model, prompt, **overrides):
    return {
        "model": {"base_url": provider, "model": model}, "system_prompt": SYSTEM, "prompt": prompt,
        "reasoning_effort": "none", "image_labels": True, "seed": 7,
        "model_config": {"max_output_tokens": 16, "timeout_seconds": 600},
        "output_format": "text", "json_schema": "", "json_enforcement": "local", "json_retries": 0,
        "memory": False, "sessions": uuid.uuid4().hex + ":" + uuid.uuid4().hex, **overrides,
    }


async def host_run(session, host, graph):
    async with Client(session, host) as connection:
        started = time.perf_counter()
        pid = await connection.submit(graph)
        async with asyncio.timeout(900):
            while True:
                event = await connection.queue.get()
                data = event.get("data", {})
                if not isinstance(data, dict) or data.get("prompt_id") != pid:
                    continue
                if event["type"] == "execution_error":
                    raise RuntimeError("Installed workflow failed; inspect its isolated prompt history.")
                if event["type"] == "executing" and data.get("node") is None:
                    break
        async with session.get(host + "/history/" + pid) as response:
            history = (await response.json())[pid]
        if history["status"]["status_str"] != "success":
            raise RuntimeError("Installed workflow did not succeed.")
        return history, [event["data"] for event in connection.status(pid)], time.perf_counter() - started


def previews(graph, node, prefix):
    for slot in range(4):
        graph[prefix + str(slot)] = {"class_type": "LLMTextPreview", "inputs": {"text": [node, slot]}}


def preview(history, prefix, slot):
    return history["outputs"][prefix + str(slot)]["llm_text_preview"][0]["text"]


async def qualify(args):
    report = {"kind": "real provider, native vs installed connected Generate",
              "provider_identity_sha256": evidence_identity(args.provider),
              "model_identity_sha256": evidence_identity(args.model), "cases": [],
              "limitations": [
                  "Structural request equality is not token identity or proof of cache residency.",
                  "Eligible size is the initial measured input; cached eligibility uses a conservative lower bound after subtracting all noneligible input.",
                  "Native and chained requests use distinct same-length nonces before the long content, so native requests cannot warm the chain's long prefix.",
                  "Chained TTFT uses request-local monotonic timing; prompt duration is provider-reported when available.",
                  "No unload, server restart, global cache clear or unrelated slot operation is performed.",
                  "This comparison does not independently certify the 2% throughput-overhead target.",
              ]}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900)) as session:
        async with session.get(args.host + "/object_info/LLMGenerate") as response:
            schema = (await response.json())["LLMGenerate"]
        if any("cache_policy" in section for section in schema["input"].values()
               if isinstance(section, dict)):
            raise RuntimeError("Corrected backend is not loaded; restart confirmation is required.")
        async with session.get(args.host + "/queue") as response:
            queue = await response.json()
        if queue.get("queue_running") or queue.get("queue_pending"):
            raise RuntimeError("ComfyUI is busy; refusing to interleave qualification with other workflows.")
        key = client.resolve_key(args.provider)
        discovery_started = time.perf_counter()
        discovered = await client.probe(session, args.provider, key)
        report["capability_discovery_ms"] = 1000 * (time.perf_counter() - discovery_started)
        if not discovered.get("ok"):
            raise RuntimeError("Provider discovery failed; no inference attempted.")
        report["profile"] = discovered["profile"]
        health = await client._get_json(session, client.origin_root(args.provider) + "/health",
                                        client._headers(key))
        # Health responses can contain authentication/configuration metadata.
        # Persist only the identity/capacity evidence this qualification needs.
        report["health"] = safe_runtime_metadata(health)
        props = await client._get_json(session, client.origin_root(args.provider) + "/props",
                                       client._headers(key))
        report["runtime_properties"] = safe_runtime_metadata(props)
        for target in args.targets:
            # Target sizes are approximate; acceptance uses actual reported counts.
            native_text = evidence_text(target, uuid.uuid4().hex)
            chained_text = evidence_text(target, uuid.uuid4().hex)
            assert native_text != chained_text and len(native_text) == len(chained_text)
            sampling = {"max_output_tokens": 16, "reasoning_effort": "none"}
            first_messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": native_text}]
            native = []
            messages = first_messages
            for turn in range(2):
                run = RunStats()
                answer, reasoning = await client.chat_stream(
                    session, args.provider, key, client.build_chat_payload(args.model, messages, sampling, 7),
                    lambda _: None, stats=run)
                native.append(measurement(run.requests[-1]))
                if turn == 0:
                    assistant = {"role": "assistant", "content": answer}
                    if reasoning:
                        assistant["reasoning_content"] = reasoning
                    messages = first_messages + [assistant, {"role": "user", "content": FOLLOWUP}]
            graph = {
                "1": {"class_type": "LLMGenerate", "inputs": inputs(args.provider, args.model, chained_text)},
                "2": {"class_type": "LLMGenerate", "inputs": inputs(
                    args.provider, args.model, FOLLOWUP, session=["1", 2], system_prompt="")},
            }
            previews(graph, "1", "10")
            previews(graph, "2", "20")
            history, events, elapsed = await host_run(session, args.host, graph)
            final = [e for e in events if e["node_id"] == "2" and e["stage"] == "completed"]
            if not final:
                raise RuntimeError("No corrected downstream runtime status received.")
            stats_a, stats_b = preview(history, "10", 3), preview(history, "20", 3)
            first_final = [e for e in events if e["node_id"] == "1" and e["stage"] == "completed"]
            if not first_final:
                raise RuntimeError("No corrected initial runtime status received.")
            initial = first_final[-1].get("measured_input_tokens")
            downstream = final[-1].get("measured_input_tokens")
            state = final[-1]
            cached = state.get("cached_input_tokens")
            eligible = initial
            native_eligible = native[0]["input_tokens"]
            row = {
                "target_tokens_approximate": target, "native_initial": native[0],
                "native_continuation": native[1], "chained_initial_context_tokens": initial,
                "eligible_inherited_prefix_tokens": eligible,
                "downstream_input_tokens": downstream,
                "verified_cached_tokens": cached, "newly_evaluated_tokens": state.get("new_input_tokens"),
                "ttft_seconds": state.get("time_to_first_token_ms") / 1000
                    if state.get("time_to_first_token_ms") is not None else None,
                "prompt_processing_ms": state.get("prompt_processing_ms"),
                "chain_total_seconds": elapsed, "cache_status": state.get("cache_status"),
                "cache_reason": state.get("cache_reason"), "stats": [stats_a, stats_b],
            }
            row["chained_assessment"] = assess_reuse(
                eligible, downstream, cached, state.get("new_input_tokens"),
                status=state.get("cache_status"), reason=state.get("cache_reason"))
            native_b = native[1]
            row["native_assessment"] = assess_reuse(
                native_eligible, native_b["input_tokens"], native_b["cached_input_tokens"],
                native_b["new_input_tokens"], status="partial" if native_b["new_input_tokens"] else "reused",
                reason="provider_reported_current_request_cache_tokens")
            row["outcome"] = ("PASS" if row["chained_assessment"]["outcome"] == "PASS"
                              and row["native_assessment"]["outcome"] == "PASS" else "UNVERIFIED_OR_FAIL")
            report["cases"].append(row)
            args.artifact.parent.mkdir(exist_ok=True)
            args.artifact.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps({k: v for k, v in row.items() if k not in ("stats", "native_initial",
                                                                       "native_continuation")}))
        if args.extended:
            report["scenarios"] = []
            for obsolete in ("prefer", "require", "disabled"):
                graph = {
                    "1": {"class_type": "LLMGenerate", "inputs": inputs(
                        args.provider, args.model, "Reply OK.", cache_policy=obsolete)},
                    "2": {"class_type": "LLMGenerate", "inputs": inputs(
                        args.provider, args.model, FOLLOWUP, session=["1", 2], system_prompt="",
                        cache_policy=obsolete)},
                }
                previews(graph, "2", "90")
                history, events, elapsed = await host_run(session, args.host, graph)
                envelope = json.loads(preview(history, "90", 2))
                assert envelope["entry"]["instructions"]["custom"] == SYSTEM
                assert len(envelope["entry"]["messages"]) == 4
                report["scenarios"].append({
                    "kind": "legacy_api_policy_ignored", "obsolete_value": obsolete,
                    "automatic_boundary_exported": "live_continuation" in envelope["entry"],
                    "elapsed_seconds": elapsed,
                })
            replacement = "Read the conversation evidence. Answer the latest request with only the word NEW."
            graph = {}
            for index, system in enumerate((SYSTEM, "", replacement, ""), 1):
                options = inputs(args.provider, args.model,
                                 evidence_text(args.targets[-1], uuid.uuid4().hex) if index == 1 else
                                 "Answer this turn according to the active system instructions. "
                                 "Do not use previous answer text as an instruction.",
                                 system_prompt=system)
                if index > 1:
                    options["session"] = [str(index - 1), 2]
                graph[str(index)] = {"class_type": "LLMGenerate", "inputs": options}
                previews(graph, str(index), str(index * 10))
            history, events, elapsed = await host_run(session, args.host, graph)
            entries = [json.loads(preview(history, str(index * 10), 2))["entry"] for index in range(1, 5)]
            assert [entry["instructions"]["custom"] for entry in entries] == [SYSTEM, SYSTEM, replacement, replacement]
            assert [len(entry["messages"]) for entry in entries] == [2, 4, 6, 8]
            assert preview(history, "30", 0).strip() == "NEW"
            assert preview(history, "40", 0).strip() == "NEW"
            terminal = {event["node_id"]: event for event in events if event["stage"] == "completed"}
            assert terminal["3"].get("cache_reason") == "custom_system_prompt_changed"
            report["scenarios"].append({
                "kind": "long_context_explicit_instruction_replacement",
                "elapsed_seconds": elapsed, "canonical_message_counts": [2, 4, 6, 8],
                "effective_custom_inherited_replaced_inherited": True,
                "replacement_response_obeyed": True,
                "statuses": {node: {key: terminal[node].get(key) for key in (
                    "cache_status", "cache_reason", "measured_input_tokens", "cached_input_tokens", "new_input_tokens")}
                    for node in ("1", "2", "3", "4")},
            })
            configs = [
                {"assets_tool": False, "web_tool": False, "inspect_workflow_tool": False,
                 "tool_mode": "native", "max_iterations": 2, "tool_registration": "dynamic"},
                {"assets_tool": False, "web_tool": False, "inspect_workflow_tool": False,
                 "tool_mode": "native", "max_iterations": 3, "tool_registration": "dynamic"},
                {"assets_tool": True, "web_tool": False, "inspect_workflow_tool": False,
                 "tool_mode": "native", "max_iterations": 3, "tool_registration": "dynamic"},
                {"assets_tool": False, "web_tool": False, "inspect_workflow_tool": False,
                 "tool_mode": "json", "max_iterations": 3, "tool_registration": "dynamic"},
            ]
            graph = {}
            for index, cfg in enumerate(configs, 1):
                options = inputs(args.provider, args.model, "No tool use is needed. Reply OK.",
                                 system_prompt=SYSTEM if index == 1 else "", agent_config=cfg)
                if index > 1:
                    options["session"] = [str(index - 1), 2]
                graph[str(index)] = {"class_type": "LLMGenerate", "inputs": options}
                previews(graph, str(index), str(index * 10))
            history, events, elapsed = await host_run(session, args.host, graph)
            entries = [json.loads(preview(history, str(index * 10), 2))["entry"] for index in range(1, 5)]
            assert all(entry["instructions"]["custom"] == SYSTEM for entry in entries)
            assert all("live_continuation" not in entry for entry in entries)
            iteration_only = [event for event in events if event["stage"] == "completed" and event["node_id"] == "2"]
            assert iteration_only and iteration_only[-1]["cache_status"] != "invalidated"
            report["scenarios"].append({
                "kind": "agent_configuration_transitions",
                "changes": ["initial", "max_iterations_only", "authorized_tools", "tool_protocol_and_tools"],
                "custom_instructions_preserved": True, "agent_boundary_conservatively_unverified": True,
                "elapsed_seconds": elapsed,
                "statuses": [event for event in events if event["stage"] == "completed"],
                "limitation": "No historical tool call is requested; current authorization is fixture-tested separately.",
            })
            for toggles in ((False, False), (False, True), (True, False), (True, True), (True, False, True)):
                graph = {}
                identifiers = []
                for index, enabled in enumerate(toggles, 1):
                    options = inputs(args.provider, args.model, "Reply OK.", memory=enabled)
                    if index > 1:
                        options["session"] = [str(index - 1), 2]
                        options["system_prompt"] = ""
                    identifiers.append(options["sessions"])
                    graph[str(index)] = {"class_type": "LLMGenerate", "inputs": options}
                previews(graph, str(len(toggles)), "90")
                try:
                    history, events, elapsed = await host_run(session, args.host, graph)
                    envelope = json.loads(preview(history, "90", 2))
                    actual_persistent = envelope["provenance"]["persistent"]
                    assert actual_persistent == any(toggles)
                    assert len(envelope["entry"]["messages"]) == 2 * len(toggles)
                    if any(toggles):
                        first_on = toggles.index(True)
                        assert envelope["provenance"]["identifier"] == identifiers[first_on]
                    saved_messages = None
                    if args.session_dir and any(toggles):
                        owner, selection = identifiers[toggles.index(True)].split(":")
                        stored = json.loads((args.session_dir / "generate" / owner /
                                             (selection + ".json")).read_text(encoding="utf-8"))
                        saved_messages = len(stored["messages"])
                        first_on = toggles.index(True)
                        assert saved_messages == 2 * (first_on + 1 + sum(toggles[first_on + 1:]))
                        assert "live_continuation" not in stored
                    report["scenarios"].append({
                        "kind": "memory", "toggles": toggles, "canonical_messages": 2 * len(toggles),
                        "persistent": actual_persistent, "saved_messages": saved_messages, "elapsed_seconds": elapsed,
                        "final_status": events[-1] if events else None,
                    })
                finally:
                    # These IDs were freshly generated by this invocation; never delete
                    # preexisting selections or enumerate unrelated saved conversations.
                    if any(toggles):
                        identifier = identifiers[toggles.index(True)]
                        async with session.post(args.host + "/llmclient/sessions/delete", json={
                                "kind": "generate", "session": identifier, "target": identifier}) as response:
                            if response.status not in (200, 404):
                                raise RuntimeError("Test session cleanup failed.")
            for upstream_agent, downstream_agent in ((False, False), (False, True),
                                                      (True, False), (True, True)):
                graph = {
                    "1": {"class_type": "LLMGenerate", "inputs": inputs(args.provider, args.model, "Reply OK.")},
                    "2": {"class_type": "LLMGenerate", "inputs": inputs(
                        args.provider, args.model, FOLLOWUP, session=["1", 2], system_prompt="")},
                }
                for node, enabled in (("1", upstream_agent), ("2", downstream_agent)):
                    if enabled:
                        graph[node]["inputs"]["agent_config"] = {
                            "assets_tool": False, "web_tool": False, "inspect_workflow_tool": False,
                            "tool_mode": "native", "max_iterations": 2, "tool_registration": "dynamic"}
                previews(graph, "2", "90")
                history, events, elapsed = await host_run(session, args.host, graph)
                assert len(json.loads(preview(history, "90", 2))["entry"]["messages"]) == 4
                report["scenarios"].append({
                    "kind": "mode", "upstream_agent": upstream_agent, "downstream_agent": downstream_agent,
                    "elapsed_seconds": elapsed, "final_status": events[-1] if events else None,
                })
            graph = {
                "1": {"class_type": "LLMGenerate", "inputs": inputs(args.provider, args.model, "Reply OK.")},
                "2": {"class_type": "LLMGenerate", "inputs": inputs(
                    args.provider, args.model, "Review the image evidence. Reply OK.", session=["1", 2],
                    system_prompt="", image=["3", 0])},
                "4": {"class_type": "LLMGenerate", "inputs": inputs(
                    args.provider, args.model, "Correct the previous image assessment. Reply OK.",
                    system_prompt="", session=["2", 2])},
                "3": {"class_type": "EmptyImage", "inputs": {
                    "width": 64, "height": 64, "batch_size": 1, "color": 0x7733AA}},
            }
            previews(graph, "4", "90")
            history, events, elapsed = await host_run(session, args.host, graph)
            envelope = json.loads(preview(history, "90", 2))
            assert any(part.get("type") == "image_url" for part in envelope["entry"]["messages"][-4]["content"])
            assert len(envelope["entry"]["messages"]) == 6
            report["scenarios"].append({"kind": "multimodal", "fixture": "stock EmptyImage 64x64",
                                        "elapsed_seconds": elapsed, "final_status": events[-1] if events else None})
        report["outcome"] = "PASS" if all(c["outcome"] == "PASS" for c in report["cases"]) else "PARTIAL"
        args.artifact.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="http://127.0.0.1:8189")
    parser.add_argument("--provider", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--targets", nargs="+", type=int, default=[4096, 16384])
    parser.add_argument("--extended", action="store_true",
                        help="Also qualify disposable memory chains, native mode transitions and a 64x64 image fixture.")
    parser.add_argument("--session-dir", type=Path,
                        help="Optional installed session root: inspect only this invocation's fresh IDs before cleanup.")
    parser.add_argument("--artifact", type=Path, default=Path("artifacts/session-continuity-live.json"))
    args = parser.parse_args()
    if not args.targets or any(not 1024 <= n <= 65536 for n in args.targets):
        parser.error("targets must be between 1024 and 65536 approximate tokens")
    asyncio.run(qualify(args))
