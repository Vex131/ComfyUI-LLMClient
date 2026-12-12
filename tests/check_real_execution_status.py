"""Opt-in real-provider status check through the isolated installed HTTP host.

Uses existing credential resolution on the host. Never prints keys, prompts,
generated content, transcripts, or provider errors.
"""
import argparse
import asyncio
import hashlib
import json
import os
import tempfile
from contextlib import AsyncExitStack
from pathlib import Path

import aiohttp

from check_execution_status_http import Client, graph


async def check(host, provider, model, artifact, embedding=None, extended=False):
    report = {"provider": provider, "model": model, "kind": "real provider through installed queue", "runs": []}
    async with aiohttp.ClientSession() as session, AsyncExitStack() as stack:
        temporary = stack.enter_context(tempfile.TemporaryDirectory(
            prefix="llmclient-status-documents-", dir=Path(os.environ["LOCALAPPDATA"]) / "Temp" / "opencode"))
        reference = Path(temporary) / "reference.txt"
        reference.write_text("Mira guards Cedar Lighthouse. Its signal color is violet.", encoding="utf-8")
        async with session.post(host + "/llmclient/test", json={"base_url": provider}) as response:
            discovered = await response.json()
            assert response.status == 200 and discovered.get("ok"), "Provider discovery failed"
        report["profile"] = discovered["profile"]
        async with Client(session, host) as client:
            scenarios = [("direct", "none", False), ("reasoning", "default", False),
                         ("agent", "none", True), ("documents", "none", False)]
            if extended:
                scenarios.extend([("large_context", "none", False), ("structured", "none", False)])
            if embedding and embedding.is_dir():
                scenarios.append(("rag", "none", True))
            for label, effort, agent in scenarios:
                prompt = graph(host, agent=agent)
                inputs = prompt["1"]["inputs"]
                inputs.update(model={"base_url": provider, "model": model},
                              reasoning_effort=effort,
                              model_config={"max_output_tokens": 1024, "timeout_seconds": 180},
                              prompt=("Use inspect_workflow to inspect this workflow, then give one short sentence."
                                      if agent else "Give a concise explanation of why the sky appears blue."))
                if label == "reasoning" and extended:
                    inputs["prompt"] = ("Reason carefully through designing a fair task scheduler with "
                                        "priorities, cancellation and bounded queues, then explain the design.")
                    inputs["model_config"]["max_output_tokens"] = 2048
                if label == "large_context":
                    inputs["prompt"] = ("Synthetic context record: Cedar Lighthouse signal is violet.\n" * 1200
                                        + "\nWhat is the signal color? Answer with one word.")
                if label == "structured":
                    inputs.update(output_format="json", json_enforcement="local", json_retries=1,
                                  prompt='Return JSON with keys "ok" (true) and "color" ("violet").')
                if label in ("documents", "rag"):
                    inputs["files"] = {"file_path": str(reference)}
                    inputs["prompt"] = "What is the signal color at Cedar Lighthouse, according to the reference?"
                    if label == "rag":
                        inputs["prompt"] += " Use search_documents before answering."
                        inputs["agent_config"].update(
                            inspect_workflow_tool=False, tool_registration="dynamic",
                            rag_config={"embedding_model_path": str(embedding), "top_k": 3, "device": "CPU"})
                pid = await client.submit(prompt)
                # Real providers can take longer than the deliberately tiny mock.
                async with asyncio.timeout(240):
                    while True:
                        event = await client.queue.get()
                        data = event.get("data", {})
                        if isinstance(data, dict) and data.get("prompt_id") == pid:
                            if event["type"] == "executing" and data.get("node") is None:
                                break
                events = client.status(pid)
                assert events and events[-1]["data"]["stage"] == "completed", (
                    label, events[-1]["data"]["stage"] if events else "missing status")
                async with session.get(host + "/history/" + pid) as response:
                    history = (await response.json())[pid]
                output = history["outputs"]
                texts = [output[str(index + 2)]["llm_text_preview"][0]["text"] for index in range(4)]
                assert texts[0] or texts[1], "Provider generated no observable content"
                if label in ("documents", "rag"):
                    assert "violet" in texts[0].lower(), "Document evidence was not retained"
                final = events[-1]["data"]
                assert final["generated_tokens"] is not None, "No provider token usage received"
                report["runs"].append({
                    "label": label, "reasoning_effort": effort,
                    "stages": list(dict.fromkeys(e["data"]["stage"] for e in events)),
                    "requests": final["request_index"], "events": len(events), "final": final,
                    "output_characters": len(texts[0]), "reasoning_characters": len(texts[1]),
                    "output_sha256": hashlib.sha256(texts[0].encode()).hexdigest(),
                    "session_valid": isinstance(json.loads(texts[2])["entry"]["messages"], list), "stats": texts[3],
                    "live_samples": [e["data"] for e in events if e["data"]["stage"] in (
                        "reasoning", "response", "tool_call")],
                })
    report["limitations"] = [
        "Provider-side logs were not available; final usage is the existing provider stream's reported usage.",
        "Token arrival throughput is not proof of exact provider-internal decode throughput.",
    ]
    artifact.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"passed": len(report["runs"]), "profile": report["profile"],
                      "runs": [{"label": r["label"], "requests": r["requests"],
                                "tokens": r["final"]["generated_tokens"], "stages": r["stages"]}
                               for r in report["runs"]], "artifact": str(artifact)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="http://127.0.0.1:8198")
    parser.add_argument("--provider", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--artifact", type=Path, default=Path("artifacts/execution-status-real.json"))
    parser.add_argument("--embedding", type=Path, default=None,
                         help="Optional already installed embedding directory; no download is performed.")
    parser.add_argument("--extended", action="store_true",
                        help="Also exercise substantial context and local structured output.")
    args = parser.parse_args()
    asyncio.run(check(args.host.rstrip("/"), args.provider.rstrip("/"), args.model, args.artifact,
                      args.embedding, args.extended))
