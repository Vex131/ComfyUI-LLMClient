"""Unified direct and tool-enabled LLM generation node."""
from comfy_api.latest import io

from ..core import context, memory, stats, execution_events, session_transport, continuation, instructions
from ..core.generation import agent, direct, preparation
from urllib.parse import urlsplit
from ..services import structured_output
from .agent_config import LLMAgentConfigType
from .config import LLMModelConfigType
from .context import LLMContextManagementType
from .provider import LLMProviderType
from .rag import LLMDocumentsType
from .debug_config import LLMDebugConfigType, resolve_debug


class LLMGenerate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LLMGenerate", display_name="LLM Generate", category="LLM Client",
            inputs=[
                LLMProviderType.Input("model"),
                LLMModelConfigType.Input("model_config", optional=True),
                LLMAgentConfigType.Input("agent_config", optional=True),
                LLMContextManagementType.Input("context_management", optional=True),
                io.String.Input("system_prompt", multiline=True, default="", socketless=True),
                io.String.Input("prompt", multiline=True, default="", socketless=True),
                io.Image.Input("image", optional=True),
                LLMDocumentsType.Input("files", optional=True),
                io.String.Input("system_prompt_input", display_name="system_prompt", optional=True, force_input=True,
                                tooltip="Connected system prompt overrides the local editor."),
                io.String.Input("prompt_input", display_name="prompt", optional=True, force_input=True,
                                tooltip="Connected prompt overrides the local editor."),
                io.String.Input("session", optional=True, force_input=True,
                                tooltip="Inherit conversation history and session identity from another LLM Generate node."),
                io.String.Input("reasoning_effort", default="default",
                                tooltip="Default leaves reasoning effort to the provider; custom provider values are accepted."),
                io.Int.Input("seed", default=-1, min=-1, max=2147483647,
                             control_after_generate=True, advanced=True),
                io.Boolean.Input("image_labels", default=True,
                                 tooltip="Label images in multi-image batches as Image 1, Image 2, etc."),
                io.Combo.Input("output_format", options=["text", "json"], default="text"),
                io.String.Input("json_schema", multiline=True, default=""),
                io.Combo.Input("json_enforcement", options=["auto", "native", "local"], default="auto"),
                io.Int.Input("json_retries", default=1, min=0, max=3),
                io.Boolean.Input("memory", default=False),
                io.String.Input("sessions", default="", advanced=True),
                io.Boolean.Input("live_stats", default=True, optional=True, socketless=True),
                LLMDebugConfigType.Input("debug", optional=True),
                io.Video.Input("video", optional=True),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt, io.Hidden.dynprompt, io.Hidden.extra_pnginfo],
            outputs=[io.String.Output("output"), io.String.Output("reasoning"),
                     io.String.Output("session"), io.String.Output("stats")],
        )

    @classmethod
    @execution_events.tracked
    async def execute(cls, model, model_config=None, context_management=None, agent_config=None,
                      system_prompt="", prompt="", image=None, files=None, output_format="text",
                      json_schema="", json_enforcement="auto", json_retries=1,
                      seed=-1, memory=False, sessions="", reasoning_effort="default", image_labels=True,
                      system_prompt_input=None, prompt_input=None, session=None,
                      live_stats=True, debug=None, video=None, **legacy):
        if set(legacy) - {"cache_policy", "console_logs"}:
            raise TypeError("Unexpected Generate inputs: " + ", ".join(sorted(set(legacy) - {"cache_policy", "console_logs"})))
        debug = resolve_debug(debug)
        console_logs = bool(debug and debug["console_logs"])
        inherited = session is not None
        if inherited:
            with execution_events.profile("session_unpack"):
                inherited_entry, provenance = session_transport.unpack(session)
        else:
            inherited_entry, provenance = session_transport.empty(), {
                "persistent": False, "turns": [], "omitted": False}
        inherited_persistent = inherited and provenance.get("persistent") is True
        if system_prompt_input is not None:
            system_prompt = system_prompt_input
        if prompt_input is not None:
            prompt = prompt_input
        if agent_config is not None and not isinstance(agent_config, dict):
            raise ValueError("Invalid LLM Agent Config.")
        prior_instructions = inherited_entry.get("instructions") if inherited else None
        prior_custom = prior_instructions.get("custom", "") if prior_instructions else ""
        if inherited and not system_prompt and prior_instructions:
            system_prompt = prior_custom
            instruction_outcome = "inherited"
        elif prior_instructions:
            instruction_outcome = "unchanged" if system_prompt == prior_custom else "replaced"
        else:
            instruction_outcome = "established" if system_prompt else "empty"
        with execution_events.profile("instructions"):
            instruction_metadata = instructions.build(system_prompt)
        reporter = execution_events.current()
        if reporter:
            reporter.output_format = output_format
        if reporter and reporter.console_logs and reporter.debug_config and reporter.debug_config["effective_prompt_trace"]:
            reporter.trace_components = instruction_metadata
        sampling, management = preparation.settings(model_config, context_management)
        schema = structured_output.settings(output_format, json_schema, json_enforcement, json_retries)
        reasoning = (reasoning_effort or "").strip() or "default"
        if console_logs:
            try:
                provider_name = urlsplit(model.get("base_url", "")).hostname or "provider"
            except (TypeError, ValueError):
                provider_name = "provider"
            execution_events.call("generation_start", "direct" if agent_config is None else "agent",
                                  model.get("model"), provider_name, inherited, bool(memory))
            execution_events.call("instructions", instruction_outcome)
        sampling["reasoning_effort"] = reasoning
        sampling["image_labels"] = image_labels
        run_stats = stats.RunStats(sampling["max_context"], context.model_scope(model, reasoning))
        sig = preparation.signature(model, sampling, management, agent_config, system_prompt,
                                    output_format, json_schema, json_enforcement, json_retries)
        hidden = getattr(cls, "hidden", None)

        async def run(entry):
            previous_agent_signature = entry.get("agent_representation_signature")
            previous_agent_authorization = entry.get("agent_authorization_signature")
            entry["instructions"] = instruction_metadata
            preparation.invalidate_incompatible(entry, sig)
            if agent_config is None:
                result = await direct.run(
                    model, system_prompt, prompt, image, sampling, sampling.get("vision", "auto"),
                    reasoning, seed, entry, management, run_stats,
                    management.get("include_workflow_context", False), files=files, schema=schema,
                     json_enforcement=json_enforcement, json_retries=json_retries, hidden=hidden,
                     session_output=True, video=video)
            else:
                cfg = dict(agent_config)
                cfg["_previous_representation_signature"] = previous_agent_signature
                cfg["_previous_authorization_signature"] = previous_agent_authorization
                cfg.update(system_prompt=system_prompt, output_format=output_format, json_schema=json_schema,
                           json_enforcement=json_enforcement, json_retries=json_retries,
                           include_workflow_context=management.get("include_workflow_context", False))
                result = await agent.run(
                    model, prompt, cfg, sampling, reasoning, seed, image,
                     sampling.get("vision", "auto"), entry, files, management, run_stats, hidden=hidden,
                     session_output=True, video=video)
            if entry is not None:
                entry["generate_signature"] = sig
            return result

        async def execute_turn(entry):
            before_messages = len(entry["messages"])
            before_runs = len(entry.get("runs", []))
            scope = continuation.Scope(entry.pop("live_continuation", None),
                                       "direct" if agent_config is None else "agent")
            with continuation.active(scope):
                result = await run(entry)
            if scope.reason in ("structural_prefix_changed", "effective_system_instructions_changed") and instruction_outcome == "replaced":
                scope.reason = "custom_system_prompt_changed"
            if scope.request_count > 1 and scope.status != "invalidated":
                scope.status, scope.reason = "unavailable", "multiple_request_boundary"
            elif agent_config is not None and scope.status != "invalidated" and scope.request_count:
                scope.status, scope.reason = "unavailable", "agent_boundary_unverified"
            if (scope.status == "unverified" and scope.request_count == 1
                    and agent_config is None and len(run_stats.requests) == 1):
                request = run_stats.requests[0]
                raw = request.get("raw_usage") or {}
                usage = request.get("usage") or {}
                details = usage.get("prompt_tokens_details")
                prompt_tokens = stats._number(raw.get("prompt_tokens"))
                cached = stats._number(details.get("cached_tokens")) if isinstance(details, dict) else None
                _, inclusive, _, _, compatible = stats._input_accounting(request)
                if (request.get("end") is not None and compatible and prompt_tokens is not None
                        and 0 < prompt_tokens <= 10**12 and inclusive == prompt_tokens
                        and cached is not None and cached <= prompt_tokens):
                    scope.status = ("miss" if cached == 0 else
                                    "reused" if cached == prompt_tokens else "partial")
                    scope.reason = "provider_reported_current_request_cache_tokens"
            assistant = entry["messages"][-1] if len(entry["messages"]) > before_messages else None
            live = (scope.finish(assistant, direct=agent_config is None)
                    if isinstance(assistant, dict) and assistant.get("role") == "assistant" else None)
            if live:
                entry["live_continuation"] = live
            values = result.result if hasattr(result, "result") else result
            result = (values[0], values[1], values[2], values[3])
            execution_events.call("cache_status", scope.status, scope.reason)
            return result, {
                "id": session_transport.turn_id(),
                "message_start": before_messages, "message_end": len(entry["messages"]),
                "run_start": before_runs, "run_end": len(entry.get("runs", [])),
            }

        if memory:
            persistent = provenance.get("persistent") is True
            # Headless/API workflows have no frontend to initialize a local
            # promotion target. An omitted selection creates a fresh owner;
            # malformed nonempty identifiers still fail normal validation.
            identifier = provenance["identifier"] if persistent else (sessions or memory_module_new_session())
            options = {"expected_revision": provenance["revision"],
                       "expected_digest": provenance["digest"]} if persistent else {}
            async with memory_module_conversation(identifier, **options) as stored:
                if persistent:
                    entry = inherited_entry
                else:
                    entry = session_transport.snapshot(stored)
                    # A complete temporary history promoted into an empty target
                    # keeps its context work. The ordinary receiving-request
                    # compatibility checks below still decide whether it is usable.
                    empty_target = not entry["messages"] and not entry.get("runs")
                    full_promotion = inherited and empty_target and not stored.get("_session_turn_ids")
                    if full_promotion:
                        entry = session_transport.snapshot(inherited_entry)
                        entry["created_at"] = stored["created_at"]
                    seen = stored.setdefault("_session_turn_ids", [])
                    for turn in provenance.get("turns", []):
                        if turn["id"] not in seen:
                            if not full_promotion:
                                entry["messages"].extend(inherited_entry["messages"][
                                    turn["message_start"]:turn["message_end"]])
                                entry.setdefault("runs", []).extend(inherited_entry.get("runs", [])[
                                    turn["run_start"]:turn["run_end"]])
                            seen.append(turn["id"])
                    stored["messages"] = list(entry["messages"])
                    stored["runs"] = list(entry.get("runs", []))
                result, turn = await execute_turn(entry)
                stored["messages"].extend(entry["messages"][turn["message_start"]:turn["message_end"]])
                stored.setdefault("runs", []).extend(entry.get("runs", [])[turn["run_start"]:turn["run_end"]])
                stored.setdefault("_session_turn_ids", []).append(turn["id"])
                clean = session_transport.snapshot(entry)
                stored["instructions"] = clean["instructions"]
                for key in ("generate_signature", "chat_schema_signature", "context_checkpoint",
                            "context_usage_anchor", "workflow_history_version",
                            "agent_representation_signature", "agent_authorization_signature"):
                    if provenance.get("omitted"):
                        stored.pop(key, None)
                    elif key in clean:
                        stored[key] = clean[key]
                    else:
                        stored.pop(key, None)
                revision = session_transport.turn_id()
                stored["_session_revision"] = revision
                provenance = {"persistent": True, "identifier": identifier, "revision": revision,
                              "digest": session_transport.memory.entry_digest(stored),
                              "turns": [], "omitted": bool(provenance.get("omitted"))}
                with execution_events.profile("session_pack"):
                    encoded = session_transport.pack(entry, provenance)
            execution_events.call("memory_committed")
        else:
            entry = inherited_entry
            result, turn = await execute_turn(entry)
            if provenance.get("persistent"):
                provenance["omitted"] = True
            else:
                provenance.setdefault("turns", []).append(turn)
            with execution_events.profile("session_pack"):
                encoded = session_transport.pack(entry, provenance)
        values = result.result if hasattr(result, "result") else result
        ui = {"llm_session": [{"version": 1,
                               "persistent": provenance.get("persistent") is True,
                               "created_at": entry.get("created_at"),
                               "inherited": inherited_persistent}]}
        if not live_stats:
            ui["llm_monitoring"] = [{"version": 1, "live_stats": False,
                                     "console_logs": bool(console_logs), "stage": "completed"}]
        return io.NodeOutput(values[0], values[1], encoded, values[3], ui=ui)

    @classmethod
    async def fingerprint_inputs(cls, memory=False, seed=-1, files=None, agent_config=None,
                                 context_management=None, **kwargs):
        # The host does not expose downstream links during fingerprinting. Even
        # a disconnected, fixed-seed root may supply a fresh session snapshot
        # to a persistent consumer, so reusing its cached output is unsafe.
        return float("nan")


def memory_module_conversation(sessions, **options):
    return memory.conversation("generate", sessions, **options)


def memory_module_new_session():
    return memory.new_session()
