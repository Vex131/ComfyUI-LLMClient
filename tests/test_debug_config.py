"""Debug settings are validated at the Generate execution boundary."""
import unittest
import json
import logging
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from aiohttp import web
from aiohttp.test_utils import TestServer
from core import execution_events
from tests.test_timeouts import load_nodes


class DebugConfigTests(unittest.IsolatedAsyncioTestCase):
    async def test_interval_is_execution_local_even_with_console_disabled(self):
        make = load_nodes()["debug_config"].LLMDebugConfig.execute
        async def execution(interval):
            reporter = execution_events.Reporter(None, None, "p", str(interval), console_logs=False)
            reporter.configure(make(console_logs=False, live_stats_interval=interval)[0])
            token = execution_events._current.set(reporter)
            try:
                await asyncio.sleep(0)
                self.assertIs(execution_events.current(), reporter)
                self.assertEqual(reporter.live_stats_interval, interval)
                self.assertEqual(reporter.data["live_stats_interval"], interval)
                self.assertFalse(reporter.console_logs)
            finally:
                execution_events._current.reset(token)
        await asyncio.gather(execution(0.5), execution(2.0))
        reporter = execution_events.Reporter(None, None, "p", "default", console_logs=False)
        reporter.configure(None)
        self.assertEqual(reporter.live_stats_interval, 1.0)

    def test_interval_schema_and_strict_legacy_normalization(self):
        debug = load_nodes()["debug_config"]
        schema = debug.LLMDebugConfig.define_schema()
        field = schema.inputs[-1]
        self.assertEqual(field.name, "live_stats_interval")
        self.assertEqual((field.default, field.min, field.max, field.step), (1.0, 0.1, 10.0, 0.1))
        default = debug.LLMDebugConfig.execute()[0]
        self.assertEqual(default["live_stats_interval"], 1.0)
        legacy = {key: value for key, value in default.items() if key != "live_stats_interval"}
        original = dict(legacy)
        self.assertEqual(debug.resolve_debug(legacy), default)
        self.assertEqual(legacy, original)
        for interval in (0.1, 0.5, 1, 2.0, 5.0, 10):
            config = dict(default, live_stats_interval=interval, console_logs=False)
            before = dict(config)
            resolved = debug.resolve_debug(config)
            self.assertEqual(resolved["live_stats_interval"], interval)
            self.assertEqual(config, before)
            self.assertIsNot(resolved, config)
        for interval in (True, False, None, "1", float("nan"), float("inf"),
                         -float("inf"), 0, 0.099, 10.01, 10**1000, [], {}):
            with self.subTest(interval=interval), self.assertRaises(ValueError):
                debug.resolve_debug(dict(default, live_stats_interval=interval))
        for key in ("console_logs", "request_diagnostics", "cache_diagnostics",
                    "performance_profiling", "effective_prompt_trace"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                debug.resolve_debug(dict(default, **{key: 1}))
        for config in (dict(default, extra=False), {k: v for k, v in legacy.items() if k != "log_level"}):
            with self.assertRaises(ValueError):
                debug.resolve_debug(config)

    async def test_cache_reason_changes_are_human_readable_and_not_suppressed(self):
        make = load_nodes()["debug_config"].LLMDebugConfig.execute
        reporter = execution_events.Reporter(None, None, "p", "n",
                                            live_stats=False, console_logs=True)
        reporter.configure(make(cache_diagnostics=True)[0])
        with self.assertLogs(execution_events._log, level=logging.INFO) as logs:
            reporter.cache_status("unavailable", "agent_boundary_unverified")
            reporter.cache_status("unavailable", "multiple_request_boundary")
            reporter.cache_status("unavailable", "multiple_request_boundary")
        self.assertEqual(len(logs.output), 2)
        text = "\n".join(logs.output)
        self.assertIn("Multiple provider requests", text)
        self.assertIn("not evidence of physical cache loss", text)
        self.assertNotIn("multiple_request_boundary", text)
        self.assertNotIn("agent_boundary_unverified", text)
        reporter = execution_events.Reporter(None, None, "p", "n",
                                            live_stats=False, console_logs=True)
        reporter.configure(make()[0])
        with self.assertLogs(execution_events._log, level=logging.WARNING) as logs:
            reporter.cache_status("invalidated", "tool_schemas_changed")
        self.assertIn("Available tool schemas changed", logs.output[0])

    async def test_interrupted_direct_and_agent_requests_never_log_completed(self):
        from providers import client
        from core.agent import engine
        from core.stats import RunStats
        config = load_nodes()["debug_config"].LLMDebugConfig.execute(
            request_diagnostics=True)[0]

        async def handler(request):
            chunk = {"choices": [{"delta": {"content": "not consumed"}}]}
            return web.Response(text="data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n",
                                content_type="text/event-stream")

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        async with TestServer(app) as server, client.aiohttp.ClientSession() as session:
            base = str(server.make_url("/v1"))
            for turn in (client.chat_stream, engine.chat_turn):
                for accounting in (None, RunStats()):
                    with self.subTest(turn=turn.__name__, stats=accounting is not None):
                        reporter = execution_events.Reporter(
                            None, None, "p", "n", live_stats=False, console_logs=True)
                        reporter.configure(config)
                        token = execution_events._current.set(reporter)
                        try:
                            with patch.object(client, "count_chat", new_callable=AsyncMock,
                                              return_value=None), \
                                    self.assertLogs(execution_events._log, level=logging.INFO) as logs:
                                result = await turn(
                                    session, base, "", {"model": "fixture", "messages": []},
                                    on_chunk=lambda size: None, should_interrupt=lambda: True,
                                    stats=accounting)
                        finally:
                            execution_events._current.reset(token)
                        output = "\n".join(logs.output)
                        self.assertIn("Request outcome cancelled", output)
                        self.assertNotIn("Request outcome completed", output)
                        self.assertEqual(result[:2], ("", ""))
                        if accounting:
                            self.assertEqual(accounting.requests[0]["outcome"], "cancelled")
                            self.assertIsNotNone(accounting.requests[0]["end"])

    async def test_schema_validation_and_reporter_initialization(self):
        nodes = load_nodes()
        debug = nodes["debug_config"]
        generate = nodes["generate"].LLMGenerate
        fields = {field.name: field for field in generate.define_schema().inputs}
        self.assertIn("debug", fields)
        self.assertNotIn("console_logs", fields)
        config = debug.LLMDebugConfig.execute()[0]
        self.assertEqual(config, debug.DEFAULTS)
        with patch.object(execution_events, "Reporter") as reporter:
            for bad in ({}, {**config, "console_logs": 1},
                        {**config, "log_level": "TRACE"}, {**config, "extra": False}):
                with self.assertRaises(ValueError):
                    await generate.execute({}, debug=bad)
            reporter.assert_not_called()

    async def test_debug_is_per_execution_and_legacy_input_is_ignored(self):
        nodes = load_nodes()
        generate = nodes["generate"].LLMGenerate
        config = nodes["debug_config"].LLMDebugConfig.execute()[0]
        seen = []

        async def fake_run(*args, **kwargs):
            seen.append((execution_events.current().console_logs,
                         execution_events.current().debug_config))
            args[8]["messages"].extend([{"role": "user", "content": "hi"},
                                        {"role": "assistant", "content": "ok"}])
            return "ok", "", "", "stats"

        with patch.object(nodes["chat"], "run", side_effect=fake_run), \
             patch.object(execution_events, "_owner", return_value=None):
            first = await generate.execute({"model": "m"}, prompt="hi", debug=config)
            second = await generate.execute({"model": "m"}, prompt="hi",
                                            session=first[2], console_logs=True)
        self.assertEqual(seen, [(True, config), (False, None)])
        self.assertNotIn("Cache continuity:", second[3])

    async def test_outbound_payload_invariance_and_private_trace_direct_and_agent(self):
        from providers import client
        nodes = load_nodes()
        generate = nodes["generate"].LLMGenerate
        make = nodes["debug_config"].LLMDebugConfig.execute
        options = [None, make()[0], make(live_stats_interval=0.1)[0],
                   make(live_stats_interval=10, console_logs=False)[0],
                   make(console_logs=False, request_diagnostics=True,
                                       performance_profiling=True, effective_prompt_trace=True)[0],
                   make(log_level="DEBUG")[0], make(performance_profiling=True)[0],
                   make(request_diagnostics=True, cache_diagnostics=True,
                        performance_profiling=True, effective_prompt_trace=True)[0],
                   make(log_level="DEBUG", request_diagnostics=True, cache_diagnostics=True,
                        performance_profiling=True, effective_prompt_trace=True)[0]]
        bodies = []

        async def handler(request):
            bodies.append(await request.json())
            chunk = {"choices": [{"delta": {"content": "ok"}}],
                     "usage": {"prompt_tokens": 10, "completion_tokens": 1,
                               "prompt_tokens_details": {"cached_tokens": 5}}}
            return web.Response(text="data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n",
                                content_type="text/event-stream")

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        secret = "fixture-credential-9282"
        system = ("Use careful reasoning. " + secret +
                  " <workflow_context>PRIVATE-WORKFLOW</workflow_context>"
                  " <files>PRIVATE-DOCUMENT</files> https://private.invalid/reference")
        with self.assertLogs(execution_events._log, level=logging.INFO) as captured:
            async with TestServer(app) as server:
                model = {"base_url": str(server.make_url("/v1")), "model": "fixture"}
                with patch.object(client, "resolve_key", return_value=secret), \
                     patch.object(client, "ensure_vllm_awake", new_callable=AsyncMock), \
                     patch.object(client, "count_chat", new_callable=AsyncMock, return_value=None):
                    for agent in (None, {"assets_tool": False, "web_tool": False,
                                         "inspect_workflow_tool": False, "tool_mode": "native",
                                         "max_iterations": 2}):
                        before = len(bodies)
                        for option in options:
                            await generate.execute(model, prompt="PRIVATE-USER",
                                                   system_prompt=system, agent_config=agent, debug=option)
                        self.assertEqual(len(bodies) - before, len(options))
                        self.assertTrue(all(body == bodies[before] for body in bodies[before:]))
        logs = "\n".join(captured.output)
        for private in (secret, "PRIVATE-WORKFLOW", "PRIVATE-DOCUMENT", "PRIVATE-USER",
                        "https://private.invalid/reference"):
            self.assertNotIn(private, logs)
        self.assertIn("Effective outbound system", logs)
        self.assertIn("REDACTED", logs)
        self.assertIn("Request 1", logs)
        self.assertIn("Client profile", logs)
        self.assertIn("Provider cache measurement", logs)

    async def test_disabled_profiling_and_debug_log_bypass_logger_level(self):
        from core import diagnostics
        config = load_nodes()["debug_config"].LLMDebugConfig.execute(
            log_level="DEBUG", performance_profiling=True, console_logs=False)[0]
        reporter = execution_events.Reporter(None, None, "p", "n", live_stats=False, console_logs=False)
        with patch.object(diagnostics, "Profiler", side_effect=AssertionError("profiler constructed")):
            reporter.configure(config)
        self.assertIsNone(reporter.profiler)
        config = dict(config, console_logs=True, performance_profiling=False)
        reporter.console_logs = True
        reporter.configure(config)
        records = []
        handler = logging.Handler()
        handler.emit = records.append
        logger = execution_events._log
        old = logger.level
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        try:
            reporter.log(logging.DEBUG, "debug fixture")
        finally:
            logger.removeHandler(handler)
            logger.setLevel(old)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].levelno, logging.DEBUG)

    async def test_actual_shared_stream_boundaries_include_request_purposes(self):
        from providers import client
        from core.agent import engine
        from core.stats import RunStats
        config = load_nodes()["debug_config"].LLMDebugConfig.execute(
            request_diagnostics=True, effective_prompt_trace=True)[0]
        bodies = []

        async def handler(request):
            bodies.append(await request.json())
            chunk = {"choices": [{"delta": {"content": "ok"}}],
                     "usage": {"prompt_tokens": 12, "completion_tokens": 1}}
            return web.Response(text="data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n",
                                content_type="text/event-stream")

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        payload = {"model": "fixture", "messages": [
            {"role": "system", "content": "trusted instruction"},
            {"role": "user", "content": "SECRET HISTORY"}]}
        reporter = execution_events.Reporter(None, None, "p", "n", live_stats=False, console_logs=True)
        reporter.configure(config)
        reporter.trace_components = {"custom": "trusted instruction"}
        token = execution_events._current.set(reporter)
        try:
            with self.assertLogs(execution_events._log, logging.INFO) as captured:
                async with TestServer(app) as server, client.aiohttp.ClientSession() as session:
                    base = str(server.make_url("/v1"))
                    with patch.object(client, "count_chat", new_callable=AsyncMock, return_value=None):
                        for stage, runner in (("preparing", client.chat_stream),
                                              ("compacting", client.chat_stream),
                                              ("repairing", client.chat_stream),
                                              ("preparing", engine.chat_turn),
                                              ("finalizing", engine.chat_turn)):
                            execution_events.stage(stage)
                            await runner(session, base, "", payload, lambda _: None,
                                         stats=RunStats(), compaction=stage == "compacting")
        finally:
            execution_events._current.reset(token)
        text = "\n".join(captured.output)
        self.assertEqual(len(bodies), 5)
        for purpose in ("generation", "compaction", "repair", "finalization"):
            self.assertIn("purpose " + purpose, text)
        self.assertEqual(text.count("Request outcome completed"), 5)
        self.assertEqual(text.count("Effective outbound system"), 1)
        self.assertNotIn("SECRET HISTORY", text)

    async def test_compatibility_retry_profiles_serialization_and_provider_timings(self):
        from providers import client
        from core.stats import RunStats
        config = load_nodes()["debug_config"].LLMDebugConfig.execute(
            request_diagnostics=True, performance_profiling=True, effective_prompt_trace=True)[0]
        bodies = []

        async def handler(request):
            bodies.append(await request.json())
            if len(bodies) == 1:
                return web.Response(status=400, text="unsupported stream_options")
            chunk = {"choices": [{"delta": {"content": "ok"}}],
                     "usage": {"prompt_tokens": 3, "completion_tokens": 1},
                     "timings": {"prompt_ms": 12.5, "predicted_ms": 7.0}}
            return web.Response(text="data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n",
                                content_type="text/event-stream")

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        reporter = execution_events.Reporter(None, None, "p", "n", live_stats=False, console_logs=True)
        reporter.configure(config)
        token = execution_events._current.set(reporter)
        payload = {"model": "fixture", "messages": [{"role": "system", "content": "safe rules"}]}
        try:
            with self.assertLogs(execution_events._log, logging.INFO) as captured:
                async with TestServer(app) as server, client.aiohttp.ClientSession() as session:
                    with patch.object(client, "count_chat", new_callable=AsyncMock, return_value=None):
                        await client.chat_stream(session, str(server.make_url("/v1")), "SECRET-KEY",
                                                 payload, lambda _: None, stats=RunStats())
        finally:
            execution_events._current.reset(token)
        self.assertEqual(len(bodies), 2)
        self.assertIn("stream_options", bodies[0])
        self.assertNotIn("stream_options", bodies[1])
        text = "\n".join(captured.output)
        self.assertIn("Request 1", text)
        self.assertIn("Request 2", text)
        self.assertIn("outcome rejected", text)
        self.assertIn("outcome completed", text)
        self.assertNotIn("SECRET-KEY", text)
        profile = reporter.profiler.summary()
        self.assertEqual(profile["stages"]["request_size_validation_serialization"]["count"], 2)
        self.assertEqual(profile["provider_reported_ms"]["prompt_ms"]["total_ms"], 12.5)
        self.assertEqual(profile["provider_reported_ms"]["predicted_ms"]["total_ms"], 7.0)

    def test_trace_preserves_safe_operational_protocol_and_redacts_data(self):
        from core import diagnostics
        system = ("custom role\nReturn only a single valid JSON value.\n"
                  "Use a plain-text tool protocol.\n"
                  '<workflow_context>{"secret":"WORKFLOW-DATA"}</workflow_context>\n'
                  'Available tool schemas: [{"description":"TOOL-DATA"}]\n'
                  "<untrusted_input>USER-DATA</untrusted_input> TOKEN-EXACT")
        view = diagnostics.prompt_view(
            {"messages": [{"role": "system", "content": system}]},
            {"custom": "custom role", "operational": "\nReturn only a single valid JSON value.",
             "protocol": "\nUse a plain-text tool protocol."}, ("TOKEN-EXACT",))
        self.assertIn("custom, operational, protocol", view[1])
        self.assertIn("Return only a single valid JSON value", view[2])
        self.assertIn("Use a plain-text tool protocol", view[2])
        for secret in ("WORKFLOW-DATA", "TOOL-DATA", "USER-DATA", "TOKEN-EXACT"):
            self.assertNotIn(secret, view[2])
        self.assertIn("REDACTED", view[2])
        masked = diagnostics.redact('{"api_key":"PRIVATE-KEY","authorization":"Bearer PRIVATE-TOKEN"}')
        self.assertNotIn("PRIVATE-KEY", masked)
        self.assertNotIn("PRIVATE-TOKEN", masked)

    def test_trace_deduplicates_unchanged_but_reports_changed_agent_representation(self):
        config = load_nodes()["debug_config"].LLMDebugConfig.execute(effective_prompt_trace=True)[0]
        reporter = execution_events.Reporter(None, None, "p", "n", live_stats=False)
        reporter.configure(config)
        reporter.trace_components = {"custom": "Role."}
        with self.assertLogs(execution_events._log, logging.INFO) as captured:
            for system in ("Role. Tool protocol A", "Role. Tool protocol A", "Role. Tool protocol B"):
                reporter.prepare_request({"messages": [{"role": "system", "content": system}]})
                reporter.request_start()
                reporter.request_end()
        trace = [line for line in captured.output if "Effective outbound system" in line]
        self.assertEqual(len(trace), 2)
        self.assertIn("Tool protocol A", trace[0])
        self.assertIn("Tool protocol B", trace[1])

    def test_debug_progress_is_execution_local_and_rate_limited(self):
        config = load_nodes()["debug_config"].LLMDebugConfig.execute(log_level="DEBUG")[0]
        clock = SimpleNamespace(now=0.0, monotonic=lambda: clock.now)
        logger = execution_events._log
        records = []
        handler = logging.Handler(logging.WARNING)
        handler.emit = records.append
        old_level, old_propagate = logger.level, logger.propagate
        logger.setLevel(logging.WARNING)
        logger.propagate = False
        logger.addHandler(handler)
        try:
            with patch.object(execution_events, "time", clock):
                reporter = execution_events.Reporter(None, None, "p", "n", live_stats=False)
                reporter.configure(config)
                for now in (0, 9.99, 10, 19.99, 20):
                    clock.now = now
                    reporter._progress()
        finally:
            logger.removeHandler(handler)
            logger.setLevel(old_level)
            logger.propagate = old_propagate
        self.assertEqual(len(records), 2)
        self.assertTrue(all(record.levelno == logging.DEBUG for record in records))

    async def test_concurrent_shared_debug_configs_have_separate_state(self):
        nodes = load_nodes()
        generate = nodes["generate"].LLMGenerate
        config = nodes["debug_config"].LLMDebugConfig.execute(performance_profiling=True)[0]
        seen = []
        barrier = asyncio.Event()

        async def fake_run(*args, **kwargs):
            reporter = execution_events.current()
            seen.append((reporter, reporter.profiler, reporter.debug_config))
            if len(seen) == 3:
                barrier.set()
            await barrier.wait()
            self.assertIs(execution_events.current(), reporter)
            args[8]["messages"].extend([{"role": "user", "content": "hi"},
                                        {"role": "assistant", "content": "ok"}])
            return "ok", "", "", "stats"

        with patch.object(nodes["chat"], "run", side_effect=fake_run), \
             patch.object(execution_events, "_owner", return_value=None):
            await asyncio.gather(*(generate.execute({"model": "m"}, prompt="hi", debug=value)
                                   for value in (config, config, None)))
        self.assertEqual(len({id(row[0]) for row in seen}), 3)
        self.assertIsNot(seen[0][1], seen[1][1])
        self.assertIsNot(seen[0][2], seen[1][2])
        self.assertIsNone(seen[2][1])
        self.assertIsNone(seen[2][2])
