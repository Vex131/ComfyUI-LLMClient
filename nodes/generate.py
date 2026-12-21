"""Unified direct and tool-enabled LLM generation node."""
from collections import OrderedDict
import asyncio
import hashlib
import weakref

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


class _VideoReuse:
    """Bounded process-local provenance; never retains a source or its pixels."""
    records = OrderedDict()

    @staticmethod
    def identity(video, sampling):
        from comfy_api.latest._input_impl.video_types import VideoFromComponents
        if type(video) is not VideoFromComponents:
            return None
        try:
            components = video._VideoFromComponents__components
            tensors = (components.images, components.alpha)
            refs = tuple(weakref.ref(item) if item is not None else None for item in (video,) + tensors)
            fingerprints = []
            for item in tensors:
                if item is None:
                    fingerprints.append(None)
                    continue
                if item.device.type != "cpu" or not item.is_contiguous():
                    return None
                array = item.detach().numpy()
                fingerprints.append((tuple(item.shape), str(item.dtype),
                                     hashlib.sha256(memoryview(array).cast("B")).digest()))
            settings = preparation.resolve_video_config(sampling.get("video_config")).as_dict()
            return refs, (str(components.frame_rate), video._VideoFromComponents__color_space,
                          settings, tuple(fingerprints))
        except (AttributeError, TypeError, RuntimeError, ValueError, BufferError):
            return None

    @staticmethod
    def same(left, right):
        if left is None or right is None or left[1:] != right[1:]:
            return False
        return all(a is None and b is None or
                   a is not None and b is not None and a() is not None and a() is b()
                   for a, b in zip(left[0], right[0]))

    @classmethod
    def lookup(cls, identifier, revision, source, entry):
        record = cls.records.get(identifier)
        if not record or record[0] != revision or not cls.same(record[1], source):
            return None
        index = record[2]
        messages = entry.get("messages", [])
        if not isinstance(index, int) or not 0 <= index < len(messages):
            return None
        message = messages[index]
        content = message.get("content") if message.get("role") == "user" else None
        if not isinstance(content, list):
            return None
        if memory.entry_digest(message) != record[3]:
            return None
        for pos in range(len(content) - 1, 0, -1):
            part = content[pos]
            if (isinstance(part, dict) and part.get("type") == "text"
                    and str(part.get("text", "")).startswith("Sampled video segment ")
                    and any(p.get("type") == "image_url" for p in content[pos + 1:] if isinstance(p, dict))):
                return cls(message, content[pos:], index)
        return None

    @classmethod
    def commit(cls, identifier, revision, source, index, messages):
        if source is None or index is None:
            cls.records.pop(identifier, None)
            return
        cls.records[identifier] = (revision, source, index, memory.entry_digest(messages[index]))
        cls.records.move_to_end(identifier)
        while len(cls.records) > 128:
            cls.records.popitem(last=False)

    def __init__(self, historical, parts, index):
        self.historical, self.parts, self.index = historical, parts, index
        self.attached = False

    def apply(self, projected, current):
        if not self.attached and any(message == self.historical for message in projected):
            return projected
        matches = [message for message in projected if message == current]
        if not matches:
            raise ValueError("Cannot preserve connected video in the projected current turn.")
        self.attached = True
        for message in [current] + ([matches[-1]] if matches[-1] is not current else []):
            content = message["content"]
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            if content[-len(self.parts):] != self.parts:
                message["content"] = list(content) + self.parts
        return projected


class LLMGenerate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LLMGenerate", display_name="LLM Generate", category="LLM Client",
            inputs=[
                LLMProviderType.Input("model", tooltip="Connect LLM Provider to choose the server and model that receive this request."),
                LLMModelConfigType.Input("model_config", optional=True,
                                         tooltip="Optional sampling, output length, timeout, image and video settings from LLM Model Config. Leave disconnected to use defaults."),
                LLMAgentConfigType.Input("agent_config", optional=True,
                                         tooltip="Connect LLM Agent Config to let the model use its enabled tools. Without it, Generate answers directly without tools."),
                LLMContextManagementType.Input("context_management", optional=True,
                                                 tooltip="Optional context limit, workflow context and conversation compaction settings from LLM Context Management."),
                io.String.Input("system_prompt", multiline=True, default="", socketless=True,
                                tooltip="Instructions for how the model should behave, such as its role, style or rules. A connected system_prompt input overrides this editor."),
                io.String.Input("prompt", multiline=True, default="", socketless=True,
                                tooltip="Your request for this turn, including questions about attached images, video or files. A connected prompt input overrides this editor."),
                io.Image.Input("image", optional=True,
                               tooltip="Optional image or image batch to send with this turn. Requires a vision-capable model; LLM Image Config controls image sizing and labels."),
                LLMDocumentsType.Input("files", optional=True,
                                       tooltip="Connect Load Files to include documents. Full extracted text is sent to the provider unless Agent Config enables document search with RAG."),
                io.String.Input("system_prompt_input", display_name="system_prompt", optional=True, force_input=True,
                                tooltip="Instructions supplied by another node. When connected, replaces this node's system_prompt editor."),
                io.String.Input("prompt_input", display_name="prompt", optional=True, force_input=True,
                                tooltip="Request supplied by another node. When connected, replaces this node's prompt editor."),
                io.String.Input("session", optional=True, force_input=True,
                                tooltip="Connect another Generate node's session output to continue its conversation, including prior media. Memory controls whether this turn is also saved persistently."),
                io.String.Input("reasoning_effort", default="default",
                                tooltip="Choose how much reasoning the model should use, if supported. default leaves the choice to the provider; custom provider values are accepted."),
                io.Int.Input("seed", default=-1, min=-1, max=2147483647,
                             control_after_generate=True, advanced=True,
                             tooltip="Random seed sent to the provider. -1 omits the seed; a fixed nonnegative value requests repeatability, but identical output is not guaranteed."),
                io.Combo.Input("output_format", options=["text", "json"], default="text",
                               tooltip="text returns a normal answer. json requires a JSON object that passes the configured schema and validation."),
                io.String.Input("json_schema", multiline=True, default="",
                                tooltip="Optional JSON Schema describing the required JSON object, such as its fields and types. Leave blank to require only a valid JSON object; used only in json mode."),
                io.Combo.Input("json_enforcement", options=["auto", "native", "local"], default="auto",
                               tooltip="auto uses provider-enforced JSON when available, with local fallback. native requires provider support. local relies on instructions and local validation. All modes validate the result locally."),
                io.Int.Input("json_retries", default=1, min=0, max=3,
                             tooltip="Maximum extra requests to repair invalid JSON after the first answer. 0 disables repair requests; retries may add time and provider cost."),
                io.Boolean.Input("memory", default=False,
                                 tooltip="Save successful turns to the selected conversation on the ComfyUI server and load it on later runs. OFF does not save this turn; connected session history can still be used."),
                io.String.Input("sessions", default="", advanced=True,
                                tooltip="Identifier of this node's saved conversation, managed by the session menu. Choose a conversation or create a new one there instead of entering an ID manually."),
                io.Boolean.Input("live_stats", default=True, optional=True, socketless=True,
                                 tooltip="Show execution progress and available token, speed and cache measurements below the node. OFF hides live monitoring; the final stats output remains available."),
                LLMDebugConfigType.Input("debug", optional=True,
                                         tooltip="Optional console logging and monitoring settings from LLM Debug Config. Leave disconnected for default logging and update frequency."),
                io.Video.Input("video", optional=True,
                               tooltip="Optional video to sample into image frames for a vision-capable model. LLM Video Config controls frame selection and sizing. Audio is not sent."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt, io.Hidden.dynprompt, io.Hidden.extra_pnginfo],
            outputs=[io.String.Output("output", tooltip="The model's final answer, or the validated JSON object as text in json mode."),
                     io.String.Output("reasoning", tooltip="Reasoning text separately exposed by the provider, when available. Empty if the provider does not return it."),
                     io.String.Output("session", tooltip="Conversation snapshot for another Generate node to continue, including prior messages and media. It is not a provider cache handle."),
                     io.String.Output("stats", tooltip="Final request usage, timings and media details. Only available provider measurements are reported as measured values.")],
        )

    @classmethod
    @execution_events.tracked
    async def execute(cls, model, model_config=None, context_management=None, agent_config=None,
                      system_prompt="", prompt="", image=None, files=None, output_format="text",
                      json_schema="", json_enforcement="auto", json_retries=1,
                      seed=-1, memory=False, sessions="", reasoning_effort="default",
                      system_prompt_input=None, prompt_input=None, session=None,
                      live_stats=True, debug=None, video=None):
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
        run_stats = stats.RunStats(sampling["max_context"], context.model_scope(model, reasoning))
        sig = preparation.signature(model, sampling, management, agent_config, system_prompt,
                                    output_format, json_schema, json_enforcement, json_retries)
        hidden = getattr(cls, "hidden", None)
        reuse = None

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
                     session_output=True, video=None if reuse else video, video_reuse=reuse)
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
                      session_output=True, video=None if reuse else video, video_reuse=reuse)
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
                source_identity = (await asyncio.to_thread(_VideoReuse.identity, video, sampling)
                                   if not inherited and video is not None else None)
                if source_identity is not None:
                    reuse = _VideoReuse.lookup(identifier, stored.get("_session_revision"), source_identity, entry)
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
                video_index = None
                final_identity = (await asyncio.to_thread(_VideoReuse.identity, video, sampling)
                                  if source_identity is not None else None)
                if source_identity is not None and _VideoReuse.same(source_identity, final_identity):
                    if reuse and not reuse.attached:
                        video_index = reuse.index
                    else:
                        for index in range(turn["message_start"], turn["message_end"]):
                            message = entry["messages"][index]
                            content = message.get("content")
                            if message.get("role") == "user" and isinstance(content, list) and any(
                                    isinstance(part, dict) and part.get("type") == "text"
                                    and str(part.get("text", "")).startswith("Sampled video segment ")
                                    for part in content):
                                video_index = index
                                break
                else:
                    source_identity = None
            _VideoReuse.commit(identifier, revision, source_identity, video_index, entry["messages"])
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
