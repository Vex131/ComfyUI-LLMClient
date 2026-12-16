"""Paced synthetic provider for opt-in installed-host status acceptance.

Synthetic token counts deliberately do not equal SSE chunk counts. This is
transport/UI qualification, not tokenizer accuracy or real inference performance.
"""
import asyncio
import base64
import dataclasses
import json
import time
from pathlib import Path

from aiohttp import web


class StatusProvider:
    def __init__(self):
        self.records = []

    def register(self, host, extension):
        @host.routes.get("/acceptance/execution-status-browser.js")
        async def browser_helper(request):
            return web.FileResponse(Path(__file__).parent / "fixtures" / "execution_status_browser.js")

        @host.routes.get("/acceptance/status-provider")
        async def records(request):
            return web.json_response(self.records)

        # Delay only the synthetic fixture's read-only inspection implementation.
        # The real dispatcher still performs all permission and argument checks.
        from importlib import import_module
        registry = import_module(extension.__name__ + ".tools.registry")
        # Exercise the optional-metric boundary without changing production
        # estimation policy or pretending a fabricated count is measured.
        stats = import_module(extension.__name__ + ".core.stats")
        update_payload = stats.RunStats.update_payload

        def optional_estimate(run_stats, stats_request, payload):
            update_payload(run_stats, stats_request, payload)
            if (self.options(payload) or {}).get("missing_input"):
                stats_request["estimate"] = None

        stats.RunStats.update_payload = optional_estimate
        definitions = []
        for definition in registry._DEFINITIONS:
            if definition.name == "inspect_workflow":
                original = definition.handler

                async def delayed(registry, args, session, original=original):
                    await asyncio.sleep(2.5)
                    return original(registry, args, session)

                definition = dataclasses.replace(
                    definition, handler=delayed,
                    properties=definition.schema()["function"]["parameters"]["properties"])
            definitions.append(definition)
        registry._DEFINITIONS = tuple(definitions)

    @staticmethod
    def options(body):
        for message in reversed(body.get("messages", [])):
            content = message.get("content")
            if isinstance(content, list):
                content = next((part.get("text") for part in content if isinstance(part, dict)
                                and isinstance(part.get("text"), str)
                                and part["text"].startswith("STATUS_CASE:")), None)
            if isinstance(content, str) and content.startswith("STATUS_CASE:"):
                return json.loads(content.removeprefix("STATUS_CASE:"))
        return None

    async def respond(self, request, body):
        options = self.options(body)
        if options is None:
            return None
        case = options.get("case", "success")
        record = {"case": case, "id": options.get("id"), "started": time.monotonic(),
                  "finished": None, "chunks": 0}
        # Bounded independent payload oracle for opt-in media acceptance. Retain
        # lengths/dimensions only, never prompts, encoded payloads or raw pixels.
        media = {"images": [], "video_frames": []}
        current = next((message.get("content") for message in reversed(body.get("messages", []))
                        if message.get("role") == "user"), None)
        video = False
        for part in current if isinstance(current, list) else ():
            if not isinstance(part, dict):
                continue
            if str(part.get("text", "")).startswith("Sampled video segment"):
                video = True
            url = (part.get("image_url") or {}).get("url") if isinstance(part.get("image_url"), dict) else None
            if isinstance(url, str) and url.startswith("data:image/png;base64,"):
                encoded = url.split(",", 1)[1]
                header = base64.b64decode(encoded[:32])
                media["video_frames" if video else "images"].append({
                    "encoded_bytes": len(encoded),
                    "resolution": [int.from_bytes(header[16:20], "big"), int.from_bytes(header[20:24], "big")]})
        record["media"] = media
        record["tool_names"] = [tool.get("function", {}).get("name") for tool in body.get("tools", [])]
        record["tool_outcomes"] = []
        for message in body.get("messages", []):
            if message.get("role") == "tool":
                try:
                    value = json.loads(message.get("content", ""))
                    record["tool_outcomes"].append(value.get("status") if isinstance(value, dict) else None)
                except (ValueError, TypeError):
                    record["tool_outcomes"].append("non-json")
        self.records.append(record)
        await asyncio.sleep(options.get("wait", 0.55))
        if case == "failure":
            record["finished"] = time.monotonic()
            return web.Response(status=503, text="synthetic provider unavailable")
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        # Headers, role-only chunks and keepalives are not generation or proof
        # of prefill. Optional early usage exercises reported input accounting.
        await response.write(b': keepalive\n\ndata: {"choices":[{"delta":{"role":"assistant"}}]}\n\n')
        if options.get("input_tokens") is not None:
            usage = {"prompt_tokens": options["input_tokens"]}
            if options.get("cached_tokens") is not None:
                usage["prompt_tokens_details"] = {"cached_tokens": options["cached_tokens"]}
            await response.write(("data: " + json.dumps({"choices": [], "usage": usage}) + "\n\n").encode())
        if options.get("prefill"):
            # Documented NInfer wire shape, synthetic application handling only.
            # No production request options are enabled to obtain this telemetry.
            await response.write(("data: " + json.dumps({
                "prompt_progress": {"total": 103521, "cache": 90000,
                                    "processed": 92200, "time_ms": 1000},
                "timings": {"prompt_per_second": 2200, "predicted_n": 0},
            }) + "\n\n").encode())
        await asyncio.sleep(options.get("header_wait", 0))

        async def emit(delta, tokens=None):
            chunk = {"choices": [{"delta": delta}]}
            if tokens is not None and case != "missing_usage" and not options.get("final_only_usage"):
                chunk["usage"] = {"completion_tokens": tokens}
            await response.write(("data: " + json.dumps(chunk) + "\n\n").encode())
            record["chunks"] += 1
            await asyncio.sleep(options.get("delay", 0.045))

        messages = body["messages"]
        summary = any(str(m.get("content", "")).startswith("Summarize the earlier conversation")
                      for m in messages)
        record["summary"] = summary
        result_seen = any(m.get("role") == "tool" or str(m.get("content", "")).startswith("TOOL_RESULT(")
                          for m in messages)
        tool_request = bool(body.get("tools")) and not result_seen
        try:
            if tool_request:
                for index in range(6 if options.get("paced_tool_reasoning") else 1):
                    await emit({"reasoning_content": "synthetic tool reasoning"}, (index + 1) * 2)
                discovery = any(t["function"]["name"] == "execute_tool" for t in body["tools"])
                name = "execute_tool" if discovery else "inspect_workflow"
                args = {"name": "inspect_workflow", "arguments": {"section": "summary"}} if discovery else {
                    "section": "summary"}
                await emit({"tool_calls": [{"index": 0, "id": "status-call", "type": "function",
                                            "function": {"name": name, "arguments": json.dumps(args)}}]},
                           20 if options.get("paced_tool_reasoning") else 8)
                final_tokens = 20 if options.get("paced_tool_reasoning") else 8
            else:
                count = options.get("chunks", 24)
                for i in range(6):
                    await emit({"reasoning_content": "synthetic reasoning "}, (i + 1) * 2)
                repaired = any("Correct the previous response" in str(m.get("content", "")) for m in messages)
                answer = "invalid JSON" if case == "repair" and not repaired else json.dumps({
                    "answer": "synthetic answer " + "x" * (count * 8)})
                if options.get("unsuitable"):
                    answer = "\ud800" * (count * 8)
                if summary:
                    answer = "Synthetic compact conversation summary."
                # JSON protocol agents need a final envelope; native finalization
                # requests deliberately return plain JSON for local validation.
                react = not body.get("tools") and any(
                    "plain-text tool protocol" in str(m.get("content", "")) for m in messages)
                if react and not body.get("response_format"):
                    answer = json.dumps({"final": answer})
                width = max(1, (len(answer) + count - 1) // count)
                for i, offset in enumerate(range(0, len(answer), width)):
                    await emit({"content": answer[offset:offset + width]}, 12 + (i + 1) * 2)
                final_tokens = 12 + record["chunks"] * 2
            if case != "missing_usage":
                # Authoritative final usage replaces, rather than adds to, the
                # provisional cumulative snapshots above.
                prompt_tokens = (max(1, len(json.dumps(messages)) // 4) if case == "compaction"
                                 else options.get("input_tokens", 12))
                usage = {
                    "prompt_tokens": prompt_tokens, "completion_tokens": final_tokens,
                    "total_tokens": prompt_tokens + final_tokens}
                if options.get("cached_tokens") is not None:
                    usage["prompt_tokens_details"] = {"cached_tokens": options["cached_tokens"]}
                await response.write(("data: " + json.dumps({"choices": [], "usage": usage}) + "\n\n").encode())
            await response.write(b"data: [DONE]\n\n")
            await response.write_eof()
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        finally:
            record["finished"] = time.monotonic()
        return response
