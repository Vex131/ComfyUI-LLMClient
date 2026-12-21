import asyncio
import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from aiohttp import web
from aiohttp.test_utils import TestServer

from core import execution_events as events


class ReporterTests(unittest.IsolatedAsyncioTestCase):
    async def test_every_state_excludes_heuristic_input_and_context_fields(self):
        from core.context import TokenCount
        async def send(*args):
            pass
        server = SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send)
        for stage in sorted(events.STAGES):
            with self.subTest(stage=stage):
                reporter = events.Reporter(server, "sid", "p", "n", console_logs=False)
                reporter.context_input(TokenCount(500670, "generic estimate"), 262144)
                reporter.request_start(estimate=500670, capacity=262144)
                self.assertEqual(reporter.data["stage"], "preparing")
                self.assertIsNone(reporter.active["started"])
                reporter.stage(stage)
                snapshot = reporter.pending
                self.assertEqual(snapshot["stage"], stage)
                self.assertIsNone(snapshot["input_tokens"])
                self.assertIsNone(snapshot["input_token_source"])
                self.assertIsNone(snapshot["context_tokens"])
                self.assertIsNone(snapshot["context_count_source"])
                self.assertEqual(snapshot["context_capacity"], 262144)
                self.assertNotIn("500670", str(snapshot))
                reporter._cancel_metric()

    async def test_request_states_follow_real_dispatch_and_provider_evidence(self):
        async def send(*args):
            pass
        reporter = events.Reporter(SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send),
                                   "sid", "p", "n")
        reporter.stage("counting")
        self.assertEqual(reporter.data["stage"], "preparing")
        reporter.request_start(estimate=500670, capacity=262144)
        self.assertEqual(reporter.data["stage"], "preparing")
        reporter.request_sent()
        self.assertEqual(reporter.data["stage"], "waiting")
        reporter.chunk({"choices": [{"delta": {"role": "assistant"}}]}, None)
        self.assertEqual(reporter.data["stage"], "waiting")
        reporter.chunk({"prompt_progress": {
            "total": 131439, "cache": 0, "processed": 100, "time_ms": 10}}, None)
        self.assertEqual(reporter.data["stage"], "prefill")
        self.assertEqual(reporter.data["context_tokens"], 131439)
        reporter.chunk({"choices": [{"delta": {"reasoning_content": "thinking"}}]}, None)
        self.assertEqual(reporter.data["stage"], "reasoning")
        reporter.chunk({"choices": [{"delta": {"content": "answer"}}]}, None)
        self.assertEqual(reporter.data["stage"], "response")
        reporter.chunk({"choices": [{"delta": {"reasoning_content": "late"}}]}, None)
        self.assertEqual(reporter.data["stage"], "response")
        self.assertEqual((reporter.data["context_tokens"], reporter.data["context_count_source"],
                          reporter.data["context_label"]), (131439, "reported", "input"))
        reporter.request_end()
        reporter.stage("completed")

    async def test_stage_specific_fields_do_not_leak_into_other_states(self):
        async def send(*args):
            pass
        reporter = events.Reporter(SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send),
                                   "sid", "p", "n")
        reporter.stage("video", video_progress={"analyzed_count": 362},
                       video_submitted_frames=362, video_summary={"estimated_tokens": 500670})
        self.assertEqual(reporter.data["video_submitted_frames"], 362)
        self.assertNotIn("video_summary", reporter.data)
        reporter.stage("retrieving", tool_name="search_documents")
        self.assertEqual(reporter.data["tool_name"], "search_documents")
        self.assertIsNone(reporter.data["video_progress"])
        self.assertIsNone(reporter.data["video_submitted_frames"])
        reporter.stage("validating", repair_attempt=1, repair_limit=2)
        self.assertIsNone(reporter.data["tool_name"])
        reporter.stage("preparing", tool_name="stale", video_submitted_frames=999,
                       unknown_field="private")
        self.assertIsNone(reporter.data["tool_name"])
        self.assertIsNone(reporter.data["repair_attempt"])
        self.assertIsNone(reporter.data["repair_limit"])
        self.assertIsNone(reporter.data["video_submitted_frames"])
        self.assertNotIn("unknown_field", reporter.data)
        sequence = reporter.data["sequence"]
        reporter.stage("not_a_real_state")
        self.assertEqual(reporter.data["sequence"], sequence)

    async def test_memory_states_match_successful_atomic_commit_boundaries(self):
        import tempfile
        from pathlib import Path
        from core import memory
        async def send(*args):
            pass
        reporter = events.Reporter(SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send),
                                   "sid", "p", "n")
        token = events._current.set(reporter)
        try:
            with tempfile.TemporaryDirectory() as directory, \
                    patch.object(memory, "session_directory", return_value=Path(directory)):
                identifier = memory.new_session()
                path = memory._session_path("generate", identifier)
                async with memory.conversation("generate", identifier) as entry:
                    self.assertEqual(reporter.data["stage"], "loading_session")
                    self.assertFalse(path.exists())
                    entry["messages"].append({"role": "user", "content": "synthetic"})
                self.assertEqual(reporter.data["stage"], "saving_session")
                saved = path.read_bytes()
                with self.assertRaisesRegex(RuntimeError, "fixture failure"):
                    async with memory.conversation("generate", identifier) as entry:
                        self.assertEqual(reporter.data["stage"], "loading_session")
                        entry["messages"].clear()
                        raise RuntimeError("fixture failure")
                self.assertEqual(reporter.data["stage"], "loading_session")
                self.assertEqual(path.read_bytes(), saved)
        finally:
            events._current.reset(token)

    async def test_runstats_fresh_usage_reconciles_provisional_suffix(self):
        from core.stats import RunStats
        async def send(*args):
            pass
        reporter = events.Reporter(SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send),
                                   "sid", "p", "n")
        token = events._current.set(reporter)
        try:
            stats = RunStats()
            request = stats.start({"messages": []})
            reporter.request_start(estimate=100)
            stats.chunk(request, {"usage": {"completion_tokens": 0}})
            for _ in range(4):
                stats.chunk(request, {"choices": [{"delta": {"content": "abcdefgh"}}]})
            reporter.emit(True)
            self.assertEqual((reporter.data["generated_tokens"], reporter.data["context_tokens"],
                              reporter.data["token_count_source"]), (8, None, "estimated"))
            stats.chunk(request, {"usage": {"prompt_tokens": 120}})
            reporter.emit(True)
            self.assertEqual((reporter.data["generated_tokens"], reporter.data["context_tokens"]), (8, 120))
            stats.chunk(request, {"usage": {"completion_tokens": 3}})
            stats.chunk(request, {"choices": [{"delta": {"content": "abcdefgh"}}]})
            reporter.emit(True)
            self.assertEqual((reporter.data["generated_tokens"], reporter.data["context_tokens"]), (5, 120))
            stats.chunk(request, {"usage": {"output_tokens": 4}})
            reporter.emit(True)
            self.assertEqual((reporter.data["generated_tokens"], reporter.data["context_tokens"],
                              reporter.data["token_count_source"]), (4, 120, "reported"))
            reporter.request_end()
            reporter.request_start(estimate=200)
            second = stats.start({"messages": []})
            stats.chunk(second, {"usage": {"completion_tokens": 1}})
            stats.chunk(second, {"choices": [{"delta": {"content": "abcdefgh"}}]})
            reporter.emit(True)
            self.assertEqual((reporter.data["generated_tokens"], reporter.data["context_tokens"],
                              reporter.data["token_count_source"]), (7, 120, "estimated"))
            reporter.request_end()
            self.assertEqual((reporter.data["generated_tokens"], reporter.data["token_count_source"]),
                             (7, "estimated"))
        finally:
            events._current.reset(token)

    async def test_runstats_interleaved_usage_keeps_measured_speed_samples(self):
        from core.stats import RunStats
        async def send(*args):
            pass
        clock = SimpleNamespace(now=10.0)
        with patch.object(events, "time", SimpleNamespace(monotonic=lambda: clock.now)):
            reporter = events.Reporter(SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send),
                                       "sid", "p", "n")
            token = events._current.set(reporter)
            try:
                stats = RunStats()
                request = stats.start({"messages": []})
                reporter.request_start(estimate=10)
                def chunk(usage=None):
                    value = {"choices": [{"delta": {"content": "abcdefgh"}}]}
                    if usage is not None:
                        value["usage"] = {"completion_tokens": usage}
                    stats.chunk(request, value)
                chunk(2)
                clock.now += .15
                chunk()
                clock.now += .15
                chunk(8)
                reporter.emit(True)
                self.assertEqual(reporter.data["speed_source"], "measured")
                self.assertEqual(reporter.data["generation_speed"], 20.0)
            finally:
                events._current.reset(token)

    async def test_reported_prefix_with_unsuitable_suffix_keeps_input_label(self):
        async def send(*args):
            pass
        reporter = events.Reporter(SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send),
                                   "sid", "p", "n")
        reporter.request_start({"status": "ok", "authoritative": True, "equivalent": True, "tokens": 100})
        reporter.chunk({"choices": [{"delta": {"content": "hello"}}]}, {"completion_tokens": 2})
        reporter.chunk({"choices": [{"delta": {"content": "文" * 16}}]}, None, False)
        reporter.emit(True)
        self.assertEqual((reporter.data["context_tokens"], reporter.data["context_label"]), (100, "input"))
        self.assertEqual(reporter.data["token_count_source"], "partial")
        self.assertIsNone(reporter.data["generation_speed"])

    async def test_compactor_publishes_only_primary_and_accepted_context(self):
        from core.context import Compactor
        async def send(*args):
            pass
        reporter = events.Reporter(SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send),
                                   "sid", "p", "n")
        token = events._current.set(reporter)
        messages = [{"role": "system", "content": "rules"},
                    {"role": "user", "content": "old " * 200},
                    {"role": "assistant", "content": "answer"},
                    {"role": "user", "content": "current"}]
        try:
            for candidate in (100, 950):
                compactor = Compactor({"buffer": "15%", "keep_recent_tokens": 0}, {"max_context": 1000})
                counts = iter((900, 30, candidate))
                async def count(*args):
                    return {"status": "ok", "authoritative": True, "equivalent": True,
                            "tokens": next(counts)}
                compactor.count_request = count
                async def summarize(*args):
                    self.assertEqual((reporter.data["context_tokens"], reporter.data["context_count_source"],
                                      reporter.data["context_capacity"]), (900, "reported", 1000))
                    reporter.stage("compacting")
                    reporter.request_start(estimate=33, capacity=1000)
                    reporter.chunk({"choices": [{"delta": {"content": "summary"}}]}, {"completion_tokens": 2})
                    self.assertEqual(reporter.data["context_tokens"], 900)
                    reporter.request_end()
                    return "summary"
                result = await compactor.prepare(messages, summarize)
                self.assertEqual(reporter.data["context_tokens"], 100 if candidate == 100 else 900)
                self.assertEqual(compactor.checkpoint is not None, candidate == 100)
                self.assertEqual(result == messages, candidate != 100)
        finally:
            events._current.reset(token)

    async def test_context_usage_provenance_and_reasoning(self):
        async def send(*args):
            pass
        reporter = events.Reporter(SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send),
                                   "sid", "p", "n")
        native = {"status": "ok", "authoritative": True, "equivalent": True, "tokens": 100}
        text_only = {"reasoning_tokens": 0, "audio_tokens": 0, "rejected_prediction_tokens": 0}
        reporter.request_start(native)
        reporter.chunk({"choices": [{"delta": {"content": "abcdefgh"}}]}, None)
        self.assertEqual(reporter.data["context_tokens"], 100)
        reporter.chunk({"choices": []}, {"completion_tokens": 7, "completion_tokens_details": text_only})
        reporter.emit(True)
        self.assertEqual((reporter.data["context_tokens"], reporter.data["context_count_source"]),
                         (107, "reported"))
        reporter.request_start(estimate=20)
        reporter.chunk({"choices": [{"delta": {"content": "abcdefghijkl"}}]}, None)
        reporter.chunk({"choices": []}, {"completion_tokens": 8, "completion_tokens_details": text_only})
        reporter.emit(True)
        self.assertEqual((reporter.data["context_tokens"], reporter.data["context_count_source"]),
                         (107, "reported"))
        self.assertEqual(reporter.data["context_label"], "last_known")
        self.assertIsNone(reporter.data["input_tokens"])
        reporter.request_start(native)
        reporter.chunk({"choices": [{"delta": {"reasoning_content": "abcdefgh"}}]}, None)
        self.assertEqual((reporter.data["context_tokens"], reporter.data["context_label"]), (100, "input"))
        reporter.chunk({"choices": []}, {"completion_tokens": 12, "completion_tokens_details": text_only})
        reporter.emit(True)
        self.assertEqual((reporter.data["context_tokens"], reporter.data["context_count_source"]),
                         (100, "reported"))
        reporter.request_start(native)
        reporter.chunk({"choices": [{"delta": {"content": "abcdefghijkl"}}]}, None)
        reporter.chunk({"choices": []}, {"completion_tokens": 1})
        reporter.emit(True)
        self.assertEqual((reporter.data["context_tokens"], reporter.data["context_count_source"]),
                           (100, "reported"))

    async def test_unsuitable_does_not_produce_estimated_speed_and_retry_clears_speed(self):
        async def send(*args):
            pass
        clock = SimpleNamespace(now=10.0)
        with patch.object(events, "time", SimpleNamespace(monotonic=lambda: clock.now)):
            reporter = events.Reporter(SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send),
                                       "sid", "p", "n")
            reporter.request_start({"status": "ok", "authoritative": True, "equivalent": True, "tokens": 20})
            reporter.chunk({"choices": [{"delta": {"content": "abcdefgh"}}]}, None)
            clock.now += .3
            reporter.chunk({"choices": [{"delta": {"content": "abcdefgh"}}]}, None)
            reporter.emit(True)
            self.assertEqual(reporter.data["speed_source"], "estimated")
            clock.now += .3
            reporter.chunk({"choices": [{"delta": {"content": "\ud800"}}]}, None)
            reporter.emit(True)
            self.assertIsNone(reporter.data["generation_speed"])
            self.assertEqual((reporter.data["context_tokens"], reporter.data["context_label"]), (20, "input"))
            clock.now += .3
            reporter.chunk({"choices": [{"delta": {"content": "abcdefgh"}}]}, None)
            self.assertIsNone(reporter.data["generation_speed"])
            reporter.data.update(stage="waiting", generation_speed=123, speed_source="estimated")
            reporter.request_start(estimate=25)
            self.assertIsNone(reporter.data["generation_speed"])
            self.assertIsNone(reporter.data["speed_source"])

    async def test_dense_generation_falls_back_to_input_and_characters(self):
        async def send(*args):
            pass
        clock = SimpleNamespace(now=10.0)
        with patch.object(events, "time", SimpleNamespace(monotonic=lambda: clock.now)):
            reporter = events.Reporter(SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send),
                                       "sid", "p", "n")
            reporter.request_start({"status": "ok", "authoritative": True, "equivalent": True, "tokens": 20})
            reporter.chunk({"choices": [{"delta": {"content": "abcdefgh"}}]}, None)
            clock.now += .3
            reporter.chunk({"choices": [{"delta": {"content": "abcdefgh"}}]}, None)
            reporter.emit(True)
            self.assertEqual(reporter.data["speed_source"], "estimated")
            clock.now += .3
            reporter.chunk({"choices": [{"delta": {"content": "文" * 16}}]}, None)
            reporter.emit(True)
            self.assertEqual((reporter.data["context_tokens"], reporter.data["context_label"]),
                             (20, "input"))
            self.assertEqual(reporter.data["token_count_source"], "characters")
            self.assertIsNone(reporter.data["generated_tokens"])
            self.assertIsNone(reporter.data["generation_speed"])

    async def test_context_reconciliation_compaction_and_unsuitable(self):
        async def send(*args):
            pass
        reporter = events.Reporter(SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send),
                                   "sid", "p", "n")
        native = {"status": "ok", "authoritative": True, "equivalent": True, "tokens": 100}
        reporter.request_start(native, 120, 1024)
        self.assertEqual((reporter.data["context_tokens"], reporter.data["context_label"],
                          reporter.data["context_count_source"], reporter.data["context_capacity"]),
                         (100, "input", "reported", 1024))
        reporter.chunk({"choices": [{"delta": {"content": "abcdefgh",
                                               "reasoning_content": "secret thought"}}]}, None)
        self.assertEqual((reporter.data["context_tokens"], reporter.data["context_label"]), (100, "input"))
        self.assertEqual(reporter.data["context_count_source"], "reported")
        reporter.chunk({"choices": []}, {"prompt_tokens": 110, "completion_tokens": 50,
                                        "completion_tokens_details": {"reasoning_tokens": 40}})
        reporter.emit(True)
        self.assertEqual(reporter.data["context_tokens"], 110)
        self.assertEqual(reporter.data["generated_tokens"], 50)
        reporter.stage("compacting")
        reporter.request_start(estimate=500, capacity=2048)
        reporter.chunk({"choices": [{"delta": {"content": "compact"}}]}, {"completion_tokens": 3})
        self.assertEqual((reporter.data["context_tokens"], reporter.data["context_capacity"]), (110, 1024))
        reporter.stage("preparing")
        reporter.request_start()
        self.assertEqual((reporter.data["context_tokens"], reporter.data["context_label"]), (110, "last_known"))
        reporter.chunk({"choices": [{"delta": {"content": "\ud800"}}]}, None)
        self.assertEqual(reporter.data["token_count_source"], "partial")
        self.assertIsNone(reporter.data["current_request_generated_tokens"])
        reporter.chunk({"choices": []}, {"prompt_tokens": 12})
        reporter.emit(True)
        self.assertEqual((reporter.data["context_tokens"], reporter.data["context_label"]), (12, "input"))

    async def test_estimated_speed_uses_generation_windows(self):
        async def send(*args):
            pass
        clock = SimpleNamespace(now=10.0)
        with patch.object(events, "time", SimpleNamespace(monotonic=lambda: clock.now)):
            reporter = events.Reporter(SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send),
                                       "sid", "p", "n")
            reporter.request_start(estimate=5)
            chunk = {"choices": [{"delta": {"content": "abcdefgh"}}]}
            reporter.chunk(chunk, None)
            clock.now += .3
            reporter.chunk(chunk, None)
            reporter.emit(True)
            self.assertEqual(reporter.data["speed_source"], "estimated")
            reporter.stage("tool")
            clock.now += .3
            reporter.chunk(chunk, None)
            self.assertIsNone(reporter.data["generation_speed"])
            clock.now += .3
            reporter.chunk(chunk, {"completion_tokens": 12})
            self.assertIsNone(reporter.data["generation_speed"])
            clock.now += .3
            reporter.chunk(chunk, {"completion_tokens": 16})
            reporter.emit(True)
            self.assertEqual(reporter.data["speed_source"], "measured")

    def test_estimator_fragment_invariance_and_bounds(self):
        from core.token_estimation import StreamingTokenEstimator
        for text in ("ordinary prose with spaces", '{"code":[1,2,3]}', "中文日本語", "def f(x):\n return x+1"):
            whole, split = StreamingTokenEstimator(), StreamingTokenEstimator()
            whole.feed(text)
            for char in text:
                split.feed(char)
            self.assertEqual(whole.tokens, split.tokens)
            self.assertTrue(1 <= whole.tokens <= len(text))
            self.assertEqual(set(vars(whole)), {"units", "suitable", "characters", "non_ascii",
                                               "commas", "structured"})
        whole.feed("\ud800")
        self.assertFalse(whole.suitable)

    def test_estimator_suitability_is_sticky_and_chunk_invariant(self):
        from core.token_estimation import StreamingTokenEstimator
        samples = [
            ("sunset, detailed, vivid, intricate, dramatic, bokeh, cinematic, colorful, sharp", False),
            ("中文日本語한국어中文日本語한국어中文日本語한국어", False),
            ('{"tags":["one","two","three","four","five","six","seven","eight","nine"]}', True),
            ('def f(x):\n    return {"result": [x, x + 1]}', True),
            ("A normal English paragraph, with a few commas, and sparse emoji 🙂.", True),
        ]
        for text, suitable in samples:
            with self.subTest(text=text):
                whole, split = StreamingTokenEstimator(), StreamingTokenEstimator()
                whole.feed(text)
                for char in text:
                    split.feed(char)
                self.assertEqual((whole.suitable, split.suitable), (suitable, suitable))
                self.assertEqual(whole.tokens, split.tokens)
        dense = StreamingTokenEstimator()
        dense.feed("文" * 16)
        dense.feed(" ordinary English " * 100)
        self.assertFalse(dense.suitable)

    async def test_terminal_reuses_existing_stats_speed_without_extra_events(self):
        from core.stats import RunStats
        sent = []

        async def send(event, data, sid):
            sent.append(data)

        reporter = events.Reporter(SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send),
                                   "owner", "prompt", "node")
        token = events._current.set(reporter)
        try:
            stats = RunStats()
            # Generation windows total 5 seconds, excluding the long provider waits
            # and application-only interval between the two requests.
            stats.requests = [
                dict(start=0, first=20, end=22, usage={"completion_tokens": 20},
                     compaction=False, timings=None, output_bytes=1, reasoning_bytes=0,
                     response_seen=True, estimate=1),
                dict(start=50, first=80, end=83, usage={"completion_tokens": 40},
                     compaction=True, timings=None, output_bytes=1, reasoning_bytes=0,
                     response_seen=True, estimate=1),
            ]
            sequence = reporter.data["sequence"]
            self.assertIn("TPS:        12.0 tok/s", stats.render())
            self.assertEqual(reporter.data["final_generation_speed"], 12)
            self.assertEqual(reporter.data["sequence"], sequence)
            self.assertFalse(reporter.scheduled)
            reporter.stage("completed")
            for _ in range(5):
                await asyncio.sleep(0)
            self.assertEqual(len(sent), 1)
            self.assertEqual(sent[0]["final_generation_speed"], 12)
            self.assertIsNone(sent[0]["generation_speed"])
            reporter.final_speed(999)
            self.assertEqual(reporter.data["final_generation_speed"], 12)

            reporter.terminal = False
            stats.requests[1]["usage"] = {}
            stats.render()
            self.assertIsNone(reporter.data["final_generation_speed"])
        finally:
            events._current.reset(token)

    async def test_generate_entrypoint_reports_configuration_failure(self):
        from tests.test_timeouts import load_nodes
        node = load_nodes()["generate"].LLMGenerate
        sent = []
        async def send(event, data, sid):
            sent.append((event, data, sid))
        server = SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send)
        with patch.object(events, "_owner", return_value=(server, "sid", "p", "n")):
            with self.assertRaises(ValueError):
                await node.execute({}, agent_config="invalid")
            for _ in range(5):
                await asyncio.sleep(0)
        self.assertEqual(sent[-1][1]["stage"], "failed")
        self.assertEqual(sent[-1][2], "sid")

    async def test_owner_only_matches_running_prompt_client(self):
        context = SimpleNamespace(prompt_id="p", node_id="7")
        server = SimpleNamespace(prompt_queue=SimpleNamespace(
            get_current_queue_volatile=lambda: ([(0, "other", {}, {"client_id": "wrong"}),
                                                (1, "p", {}, {"client_id": "right"})], [])))
        utils = SimpleNamespace(get_executing_context=lambda: context)
        host = SimpleNamespace(PromptServer=SimpleNamespace(instance=server))
        with patch.dict(sys.modules, {"comfy_execution.utils": utils, "server": host}):
            self.assertEqual(events._owner(), (server, "right", "p", "7"))
            server.prompt_queue.get_current_queue_volatile = lambda: ([(1, "p", {}, {})], [])
            self.assertIsNone(events._owner())

    async def test_bounded_targeted_delivery_and_terminal(self):
        entered, release = asyncio.Event(), asyncio.Event()
        sent = []

        async def send(event, data, sid):
            sent.append((event, data, sid))
            if len(sent) == 1:
                entered.set()
                await release.wait()

        reporter = events.Reporter(SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send),
                                   "owner", "prompt", "node")
        reporter.emit(True)
        await entered.wait()
        for _ in range(100):
            reporter.stage("waiting")
        reporter.stage("completed")
        self.assertEqual(reporter.pending["stage"], "completed")
        release.set()
        for _ in range(5):
            await asyncio.sleep(0)
        self.assertEqual(len(sent), 2)
        self.assertEqual([item[2] for item in sent], ["owner", "owner"])
        self.assertEqual(sent[-1][1]["stage"], "completed")
        self.assertGreater(sent[-1][1]["sequence"], sent[0][1]["sequence"])

    async def test_usage_replacement_partial_and_fragments(self):
        async def send(*args):
            pass
        reporter = events.Reporter(SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send),
                                   "owner", "prompt", "node")
        reporter.request_start()
        reporter.chunk({"choices": [{"delta": {"reasoning_content": "abc", "content": "xy",
                                               "tool_calls": [{"function": {"name": "fn", "arguments": "{}"}}]}}]},
                       {"completion_tokens": 3})
        reporter.chunk({"choices": []}, {"completion_tokens": 5})
        reporter.emit(True)
        self.assertEqual(reporter.data["generated_characters"], 9)
        self.assertEqual(reporter.data["generated_tokens"], 5)
        reporter.request_start()
        reporter.chunk({"choices": [{"delta": {"content": "z"}}]}, None)
        reporter.emit(True)
        self.assertEqual(reporter.data["token_count_source"], "estimated")
        self.assertEqual(reporter.data["generated_tokens"], 6)
        self.assertEqual(reporter.data["generated_characters"], 10)
        reporter.chunk({"choices": []}, {"completion_tokens": 2})
        reporter.emit(True)
        self.assertEqual(reporter.data["generated_tokens"], 7)
        self.assertEqual(reporter.data["token_count_source"], "reported")

    async def test_tool_metadata_is_not_generation_or_first_token(self):
        from core.stats import RunStats
        async def send(*args):
            pass
        reporter = events.Reporter(SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send),
                                   "owner", "prompt", "node")
        token = events._current.set(reporter)
        try:
            stats = RunStats()
            request = stats.start({"messages": []})
            reporter.request_start()
            reporter.request_sent()
            stats.chunk(request, {"choices": [{"delta": {"role": "assistant", "tool_calls": [
                {"index": 0, "id": "call", "function": {"name": "", "arguments": ""}}]}}]})
            self.assertEqual(reporter.data["stage"], "waiting")
            self.assertIsNone(request["first"])
            # Final-statistics presence detection is unchanged; timing and
            # live generation still require actual content.
            self.assertTrue(request["response_seen"])
            stats.chunk(request, {"choices": [{"delta": {"tool_calls": [
                {"index": 0, "function": {"arguments": "{"}}]}}]})
            self.assertEqual(reporter.data["stage"], "tool_call")
            self.assertIsNotNone(request["first"])
        finally:
            events._current.reset(token)

    async def test_documented_prefill_progress_requires_actual_uncached_work(self):
        async def send(*args):
            pass
        reporter = events.Reporter(SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send),
                                   "owner", "prompt", "node")
        reporter.request_start()
        reporter.request_sent()
        def progress(**changes):
            data = {"total": 100, "cache": 40, "processed": 40, "time_ms": 12}
            data.update(changes)
            return {"prompt_progress": data, "timings": {"predicted_n": 0, "prompt_per_second": 500}}
        reporter.chunk(progress(), None)
        self.assertEqual(reporter.data["stage"], "waiting")
        for changes in ({"processed": True}, {"processed": 101}, {"time_ms": -1}, {"cache": -1}):
            reporter.chunk(progress(**changes), None)
            self.assertEqual(reporter.data["stage"], "waiting")
        reporter.chunk(progress(processed=50), None)
        self.assertEqual(reporter.data["stage"], "prefill")
        self.assertEqual((reporter.data["input_tokens"], reporter.data["input_token_source"]), (100, "reported"))
        self.assertEqual(reporter.data["prefill_speed"], 500)
        malformed = progress(processed=60)
        malformed["timings"]["predicted_n"] = False
        reporter.chunk(malformed, None)
        self.assertEqual(reporter.data["prefill_speed"], 500)
        reporter.chunk({"choices": [{"delta": {"content": "x"}}]}, None)
        self.assertEqual(reporter.data["stage"], "response")
        self.assertEqual(reporter.data["prefill_speed"], 500)
        reporter.chunk(progress(processed=100), None)
        self.assertEqual(reporter.data["stage"], "response")
        reporter.request_start()
        reporter.request_sent()
        reporter.chunk({"timings": {"prompt_per_second": 999}}, None)
        self.assertEqual(reporter.data["stage"], "waiting")
        # Provider throughput is useful independently of live stage telemetry.
        self.assertEqual(reporter.data["prefill_speed"], 999)

    async def test_role_only_chunk_does_not_consume_metric_update_budget(self):
        async def send(*args):
            pass
        reporter = events.Reporter(SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send),
                                   "owner", "prompt", "node")
        reporter.request_start(estimate=100)
        reporter.request_sent()
        sequence = reporter.data["sequence"]
        with patch.object(events.time, "monotonic", return_value=reporter.last_emit + 1.1):
            reporter.chunk({"choices": [{"delta": {"role": "assistant"}}]}, None)
            self.assertEqual(reporter.data["sequence"], sequence)
            reporter.chunk({"choices": []}, {"prompt_tokens": 120})
            self.assertGreater(reporter.data["sequence"], sequence)
            self.assertEqual(reporter.pending["input_tokens"], 120)
            self.assertEqual(reporter.pending["stage"], "waiting")

    async def test_sparse_prompt_usage_flushes_within_throttle_and_cleans_up(self):
        sent = []
        async def send(event, data, sid):
            sent.append(data)
        reporter = events.Reporter(SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send),
                                   "owner", "prompt", "node")
        reporter.live_stats_interval = .1
        reporter.request_start(estimate=100)
        reporter.request_sent()
        reporter.chunk({"usage": {"prompt_tokens": 120}}, {"prompt_tokens": 120})
        await asyncio.sleep(.15)
        self.assertEqual(sent[-1]["input_tokens"], 120)
        self.assertEqual(sent[-1]["stage"], "waiting")
        self.assertGreaterEqual(sent[-1]["elapsed_ms"] - sent[0]["elapsed_ms"], 90)
        reporter.chunk({"usage": {"prompt_tokens": 130}}, {"prompt_tokens": 130})
        reporter.stage("cancelled")
        await asyncio.sleep(0)
        self.assertIsNone(reporter.metric_timer)
        self.assertFalse(reporter.metric_scheduled)

    async def test_tracked_failure_and_headless(self):
        sent = []
        async def send(event, data, sid):
            sent.append(data)
        server = SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send)
        @events.tracked
        async def fail():
            raise ValueError("private")
        with patch.object(events, "_owner", return_value=(server, "sid", "p", "n")):
            with self.assertRaises(ValueError):
                await fail()
            for _ in range(5):
                await asyncio.sleep(0)
        self.assertEqual(sent[-1]["stage"], "failed")
        self.assertNotIn("private", str(sent))
        with patch.object(events, "_owner", return_value=None):
            with self.assertRaises(ValueError):
                await fail()

    async def test_throttle_and_cancellation(self):
        sent = []
        async def send(event, data, sid):
            sent.append(data)
        server = SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send)
        reporter = events.Reporter(server, "sid", "p", "n")
        with patch.object(events.time, "monotonic", side_effect=[100, 100.1, 101.1]):
            reporter.emit(True)
            reporter.emit()
            reporter.emit()
        self.assertEqual(reporter.data["sequence"], 2)
        @events.tracked
        async def cancel():
            raise asyncio.CancelledError()
        with patch.object(events, "_owner", return_value=(server, "sid", "p", "n")):
            with self.assertRaises(asyncio.CancelledError):
                await cancel()
            for _ in range(5):
                await asyncio.sleep(0)
        self.assertTrue(any(item["stage"] == "cancelled" for item in sent))

    async def test_constant_state_reconcile_and_terminal_deduplication(self):
        async def send(*args):
            pass
        reporter = events.Reporter(SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send),
                                   "sid", "p", "n")
        for _ in range(1000):
            reporter.request_start()
            reporter.chunk({"choices": [{"delta": {"content": "a"}}]}, {"completion_tokens": 1})
            reporter.chunk({"choices": []}, {"completion_tokens": 2})
            reporter.request_end()
        self.assertFalse(hasattr(reporter, "requests"))
        self.assertIsNone(reporter.active)
        self.assertEqual(reporter.data["generated_tokens"], 2000)
        self.assertEqual(reporter.data["generated_characters"], 1000)
        reporter.stage("waiting")
        sequence = reporter.data["sequence"]
        reporter.stage("waiting")
        self.assertEqual(reporter.data["sequence"], sequence)
        reporter.stage("completed")
        sequence = reporter.data["sequence"]
        reporter.stage("failed")
        reporter.emit(True)
        self.assertEqual(reporter.data["sequence"], sequence)
        self.assertEqual(reporter.data["stage"], "completed")

    async def test_response_is_sticky_and_final_only_usage_has_no_speed(self):
        async def send(*args):
            pass
        reporter = events.Reporter(SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send),
                                   "sid", "p", "n")
        reporter.request_start()
        reporter.chunk({"choices": [{"delta": {"reasoning_content": "x"}}]}, None)
        reporter.chunk({"choices": [{"delta": {"content": "y"}}]}, None)
        sequence = reporter.data["sequence"]
        reporter.chunk({"choices": [{"delta": {"reasoning_content": "z"}}]}, None)
        self.assertEqual(reporter.data["stage"], "response")
        self.assertEqual(reporter.data["sequence"], sequence)
        reporter.chunk({"choices": [], "usage": {"completion_tokens": 5}}, {"completion_tokens": 5})
        self.assertIsNone(reporter.data["generation_speed"])
        reporter.request_end()
        self.assertIsNone(reporter.data["speed_source"])

    async def test_sample_speed_discards_long_idle_gap(self):
        async def send(*args):
            pass
        clock = SimpleNamespace(now=100.0)
        with patch.object(events, "time", SimpleNamespace(monotonic=lambda: clock.now)):
            reporter = events.Reporter(SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send),
                                       "sid", "p", "n")
            reporter.request_start()
            chunk = {"choices": [{"delta": {"content": "x"}}]}
            reporter.chunk(chunk, {"completion_tokens": 1})
            clock.now = 100.3
            reporter.chunk(chunk, {"completion_tokens": 4})
            reporter.emit(True)
            self.assertEqual(reporter.data["speed_source"], "measured")
            clock.now = 100.6
            reporter.chunk(chunk, {"completion_tokens": 4})
            reporter.emit(True)
            self.assertIsNone(reporter.data["generation_speed"])
            clock.now = 101.8
            reporter.chunk(chunk, {"completion_tokens": 5})
            reporter.emit(True)
            self.assertIsNone(reporter.data["generation_speed"])
            self.assertIsNone(reporter.data["speed_source"])
            clock.now = 102.1
            reporter.chunk(chunk, {"completion_tokens": 8})
            reporter.emit(True)
            self.assertEqual(reporter.data["speed_source"], "measured")
            reporter.request_end()
            self.assertIsNone(reporter.data["generation_speed"])

    async def test_alternating_fragment_phase_delivery_is_immediate(self):
        sent = []
        async def send(event, data, sid):
            sent.append(data)
        clock = SimpleNamespace(now=100.0)
        with patch.object(events, "time", SimpleNamespace(monotonic=lambda: clock.now)):
            reporter = events.Reporter(SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send),
                                       "sid", "p", "n")
            reporter.request_start()
            for _ in range(5):
                await asyncio.sleep(0)
            sent.clear()
            for index in range(100):
                clock.now = 100.0 + index / 100
                delta = ({"content": "x"} if index % 3 == 0 else
                         {"tool_calls": [{"function": {"arguments": "x"}}]} if index % 3 == 1 else
                         {"reasoning_content": "x"})
                reporter.chunk({"choices": [{"delta": delta}]}, None)
                for _ in range(4):
                    await asyncio.sleep(0)
            for _ in range(5):
                await asyncio.sleep(0)
            self.assertEqual(len(sent), 67)
            self.assertTrue(any(item["stage"] in ("response", "tool_call") for item in sent))
            self.assertEqual(reporter.data["generated_characters"], 100)

    async def test_execution_start_is_present_and_orders_repeated_execution(self):
        async def send(*args):
            pass
        server = SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send)
        clock = SimpleNamespace(now=100.0)
        with patch.object(events, "time", SimpleNamespace(monotonic=lambda: clock.now)):
            first = events.Reporter(server, "sid", "p", "n")
            clock.now += .001
            second = events.Reporter(server, "sid", "p", "n")
            first.stage("completed")
            second.stage("response")
            self.assertLess(first.pending["execution_started_ms"], second.pending["execution_started_ms"])
            self.assertEqual(second.pending["execution_started_ms"], second.started * 1000)

    async def test_instrumentation_failure_is_inert(self):
        @events.tracked
        async def run():
            events.stage("waiting")
            events.call("chunk", {}, {})
            return "ok"
        with patch.object(events, "_owner", side_effect=RuntimeError("failure")):
            self.assertEqual(await run(), "ok")
        bad = SimpleNamespace(stage=lambda *a, **k: 1 / 0, chunk=lambda *a: 1 / 0)
        token = events._current.set(bad)
        try:
            self.assertEqual(await run(), "ok")
        finally:
            events._current.reset(token)

    async def test_generate_direct_and_nine_agent_streams(self):
        from tests.test_timeouts import load_nodes
        from providers import client
        node = load_nodes()["generate"].LLMGenerate
        posts = []

        async def handler(request):
            body = await request.json()
            posts.append(body)
            react = not body.get("tools") and any(
                "plain-text tool protocol" in str(m.get("content")) for m in body["messages"])
            text = '{"final":"answer"}' if react else "answer"
            chunks = [{"choices": [{"delta": {"reasoning_content": "think"}}]},
                      {"choices": [{"delta": {"content": text}}]},
                      {"choices": [], "usage": {"completion_tokens": 7}}]
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            for chunk in chunks:
                await response.write(("data: " + json.dumps(chunk) + "\n\n").encode())
                await asyncio.sleep(.01)
            await response.write(b"data: [DONE]\n\n")
            return response

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        async with TestServer(app) as http:
            sent = []
            async def send(event, data, sid):
                sent.append((event, data, sid))
            host = SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send)
            model = {"base_url": str(http.make_url("/v1")).rstrip("/"), "model": "m"}
            configs = [None] + [{"tool_registration": registration, "tool_mode": mode}
                                for registration in ("dynamic", "static", "discovery")
                                for mode in ("auto", "native", "json")]
            with patch.object(events, "_owner", return_value=(host, "sid", "p", "n")), \
                 patch.object(client, "resolve_key", return_value=""), \
                 patch.object(client, "ensure_vllm_awake", new_callable=AsyncMock), \
                 patch.object(client, "count_chat", new_callable=AsyncMock, return_value=None):
                for cfg in configs:
                    sent.clear()
                    output = await node.execute(model, prompt="hello", agent_config=cfg)
                    for _ in range(5):
                        await asyncio.sleep(0)
                    self.assertEqual(output[0], "answer", cfg)
                    snapshots = [data for _, data, sid in sent if sid == "sid"]
                    self.assertTrue(snapshots, cfg)
                    self.assertEqual(snapshots[-1]["stage"], "completed", cfg)
                    self.assertEqual(snapshots[-1]["request_index"], 1, cfg)
                    self.assertEqual(snapshots[-1]["generated_tokens"], 7, cfg)
                    self.assertEqual(snapshots[-1]["token_count_source"], "reported", cfg)
                    self.assertTrue(any(s["stage"] in ("reasoning", "response") for s in snapshots), cfg)
                    self.assertTrue(all("hello" not in str(s) and "answer" not in str(s)
                                        and "think" not in str(s) for s in snapshots), cfg)
            self.assertEqual(len(posts), 10)

    async def test_actual_stream_retry_and_interruption_accounting(self):
        import aiohttp
        from providers import client
        from core.stats import RunStats
        posts = []

        async def handler(request):
            body = await request.json()
            posts.append(body)
            if len(posts) == 1:
                return web.json_response({"error": "stream_options unsupported"}, status=400)
            chunks = [{"choices": [{"delta": {"content": "abc"}}]},
                      {"choices": [], "usage": {"completion_tokens": 4}}]
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            for chunk in chunks:
                await response.write(("data: " + json.dumps(chunk) + "\n\n").encode())
                await asyncio.sleep(.01)
            try:
                await response.write(b"data: [DONE]\n\n")
            except ConnectionResetError:
                pass
            return response

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        async with TestServer(app) as http:
            sent = []
            async def send(event, data, sid):
                sent.append(data)
            reporter = events.Reporter(SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send),
                                       "sid", "p", "n")
            token = events._current.set(reporter)
            try:
                reporter.stage("compacting")
                async with aiohttp.ClientSession() as session, \
                           AsyncMockContext(client, "count_chat", None):
                    base = str(http.make_url("/v1")).rstrip("/")
                    text, _ = await client.chat_stream(session, base, "", {"model": "m", "messages": []},
                                                       lambda _: None, stats=RunStats(), compaction=True)
                    self.assertEqual(text, "abc")
                    self.assertEqual(reporter.data["request_index"], 2)
                    self.assertEqual(reporter.data["request_kind"], "compaction")
                    self.assertEqual(reporter.data["generated_tokens"], 4)
                    self.assertEqual(reporter.data["token_count_source"], "reported")
                    self.assertEqual(reporter.data["generated_characters"], 3)
                    self.assertTrue(any(s["request_kind"] == "compaction" and s["request_index"] == 2
                                         and s["stage"] in ("waiting", "response") for s in sent))
                    seen = []
                    await client.chat_stream(session, base, "", {"model": "m", "messages": []},
                                             seen.append, should_interrupt=lambda: bool(seen), stats=RunStats())
                    self.assertEqual(reporter.data["request_index"], 3)
                    self.assertEqual(reporter.data["generated_characters"], 6)
                    self.assertEqual(reporter.data["generated_tokens"], 5)
                    self.assertEqual(reporter.data["token_count_source"], "estimated")
                    self.assertIsNone(reporter.data["generation_speed"])
            finally:
                events._current.reset(token)

    async def test_waiting_input_counts_follow_actual_retry_payload(self):
        import aiohttp
        from core.stats import RunStats
        from providers import client
        posts, waiting = [], []
        reporter = None

        async def handler(request):
            body = await request.json()
            posts.append(body)
            waiting.append(dict(reporter.data))
            if len(posts) == 1:
                return web.json_response({"error": "reasoning_content unsupported"}, status=400)
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(('data: ' + json.dumps({"prompt_progress": {
                "total": 37, "cache": 10, "processed": 20, "time_ms": 15},
                "timings": {"predicted_n": 0, "prompt_per_second": 250}}) + '\n\n').encode())
            await asyncio.sleep(.01)
            await response.write(('data: ' + json.dumps({"choices": [], "usage": {
                "prompt_tokens": 37}}) + '\n\n').encode())
            await asyncio.sleep(.01)
            await response.write(b'data: [DONE]\n\n')
            return response

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        async with TestServer(app) as http:
            async def send(*args):
                sent.append(args[1])
            sent = []
            reporter = events.Reporter(SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send),
                                       "sid", "p", "n")
            token = events._current.set(reporter)
            counts = [{"status": "ok", "authoritative": True, "equivalent": True, "tokens": 81},
                      {"status": "ok", "authoritative": True, "equivalent": False, "tokens": 99}]
            try:
                reporter.stage("repairing", iteration=3, repair_attempt=1)
                payload = {"model": "m", "messages": [{"role": "assistant", "content": "x",
                           "reasoning_content": "removed"}], "tools": [{"name": "tool"}],
                           "response_format": {"type": "json_object"}}
                with patch.object(client, "count_chat", new_callable=AsyncMock, side_effect=counts), \
                     patch.object(client, "reliable_context", return_value=2048):
                    async with aiohttp.ClientSession() as session:
                        await client.chat_stream(session, str(http.make_url("/v1")).rstrip("/"), "",
                                                 payload, lambda _: None, stats=RunStats(), context_target=1024)
                self.assertEqual(len(posts), 2)
                self.assertEqual([(s["stage"], s["request_kind"], s["iteration"]) for s in waiting],
                                 [("waiting", "repair", 3)] * 2)
                self.assertEqual((waiting[0]["input_tokens"], waiting[0]["input_token_source"]),
                                 (81, "reported"))
                self.assertEqual((waiting[0]["context_tokens"], waiting[0]["context_capacity"],
                                  waiting[0]["context_count_source"]), (81, 1024, "reported"))
                self.assertEqual((waiting[1]["input_tokens"], waiting[1]["input_token_source"]),
                                  (None, None))
                self.assertNotIn("reasoning_content", posts[1]["messages"][0])
                self.assertEqual((reporter.data["input_tokens"], reporter.data["input_token_source"]),
                                 (37, "reported"))
                self.assertEqual(reporter.data["stage"], "prefill")
                self.assertTrue(any(s["stage"] == "prefill" and s["prefill_speed"] == 250 for s in sent))
            finally:
                events._current.reset(token)

    async def test_generate_json_repair_request_purpose_and_totals(self):
        from tests.test_timeouts import load_nodes
        from providers import client
        node = load_nodes()["generate"].LLMGenerate
        calls = []
        async def handler(request):
            calls.append(await request.json())
            text = "invalid" if len(calls) == 1 else '{"ok":true}'
            chunks = [{"choices": [{"delta": {"content": text}}]},
                      {"choices": [], "usage": {"completion_tokens": len(calls) + 2}}]
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            for chunk in chunks:
                await response.write(("data: " + json.dumps(chunk) + "\n\n").encode())
                await asyncio.sleep(.01)
            await response.write(b"data: [DONE]\n\n")
            return response
        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        async with TestServer(app) as http:
            sent = []
            async def send(event, data, sid):
                sent.append(data)
            host = SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send)
            model = {"base_url": str(http.make_url("/v1")).rstrip("/"), "model": "m"}
            with patch.object(events, "_owner", return_value=(host, "sid", "p", "n")), \
                 patch.object(client, "resolve_key", return_value=""), \
                 patch.object(client, "ensure_vllm_awake", new_callable=AsyncMock), \
                 patch.object(client, "count_chat", new_callable=AsyncMock, return_value=None):
                output = await node.execute(model, prompt="hi", output_format="json", json_enforcement="local")
                for _ in range(5):
                    await asyncio.sleep(0)
            self.assertEqual(output[0], '{"ok":true}')
            self.assertEqual(len(calls), 2)
            self.assertTrue(any(s["request_kind"] == "repair" and s["request_index"] == 2 for s in sent))
            self.assertEqual(sent[-1]["generated_tokens"], 7)
            self.assertEqual(sent[-1]["stage"], "completed")

    async def test_tool_dispatch_only_reports_authorized_valid_name(self):
        from tools import ToolContext, ToolDefinition, ToolRegistry
        sent = []
        async def send(event, data, sid):
            sent.append(data)
        reporter = events.Reporter(SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send),
                                   "sid", "p", "n")
        definition = ToolDefinition("safe_tool", "tool", {"input": {"type": "string"}},
                                    ("input",), lambda registry, args, session: "private result")
        registry = ToolRegistry(ToolContext(allowed={"safe_tool"}), definitions=[definition])
        token = events._current.set(reporter)
        try:
            await registry.dispatch("unknown_secret", {})
            await registry.dispatch("safe_tool", {})
            self.assertEqual(reporter.data["stage"], "preparing")
            await registry.dispatch("safe_tool", {"input": "private input"})
            self.assertEqual(reporter.data["stage"], "tool")
            self.assertEqual(reporter.data["tool_name"], "safe_tool")
            for _ in range(5):
                await asyncio.sleep(0)
            self.assertNotIn("private", str(sent))
            self.assertNotIn("unknown_secret", str(sent))
        finally:
            events._current.reset(token)

    async def test_agent_tool_fragments_and_finalization_stream(self):
        import aiohttp
        from core.agent import engine
        from core.stats import RunStats
        from providers import client
        from tools import ToolContext, ToolDefinition, ToolRegistry
        calls = []
        async def handler(request):
            calls.append(await request.json())
            if len(calls) == 1:
                chunks = [
                    {"choices": [{"delta": {"tool_calls": [
                        {"index": 0, "id": "call", "function": {"name": "safe_", "arguments": "{"}}]}}]},
                    {"choices": [{"delta": {"tool_calls": [
                        {"index": 0, "function": {"name": "tool", "arguments": "}"}}]}}]},
                    {"choices": [], "usage": {"completion_tokens": 3}}]
            else:
                chunks = [{"choices": [{"delta": {"content": "done"}}]},
                          {"choices": [], "usage": {"completion_tokens": 2}}]
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            for chunk in chunks:
                await response.write(("data: " + json.dumps(chunk) + "\n\n").encode())
                await asyncio.sleep(.01)
            await response.write(b"data: [DONE]\n\n")
            return response
        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        async with TestServer(app) as http:
            sent = []
            async def send(event, data, sid):
                sent.append(data)
            reporter = events.Reporter(SimpleNamespace(loop=asyncio.get_running_loop(), send_json=send),
                                       "sid", "p", "n")
            async def tool_handler(registry, args, session):
                await asyncio.sleep(.01)
                return "private result"
            definition = ToolDefinition("safe_tool", "tool", {}, (), tool_handler)
            registry = ToolRegistry(ToolContext(allowed={"safe_tool"}), definitions=[definition])
            token = events._current.set(reporter)
            try:
                async with aiohttp.ClientSession() as session, AsyncMockContext(client, "count_chat", None):
                    result = await engine.run_loop(
                        session, str(http.make_url("/v1")).rstrip("/"), "", "m",
                        [{"role": "user", "content": "private prompt"}], max_iterations=1,
                        tool_mode="native", dispatcher=registry.dispatch,
                        registered_tools=registry.schemas(("safe_tool",)), stats=RunStats())
                    for _ in range(5):
                        await asyncio.sleep(0)
                self.assertEqual(result["final"], "done")
                self.assertEqual(reporter.data["generated_tokens"], 5)
                self.assertEqual(reporter.data["generated_characters"], len("safe_tool{}done"))
                self.assertTrue(any(s["stage"] == "tool" and s["tool_name"] == "safe_tool" for s in sent))
                self.assertTrue(any(s["request_kind"] == "finalization" and s["request_index"] == 2
                                     and s["stage"] in ("waiting", "response") for s in sent))
                self.assertNotIn("private", str(sent))
            finally:
                events._current.reset(token)


class AsyncMockContext:
    """Patch an async function while keeping the surrounding async-with concise."""
    def __init__(self, obj, name, result):
        self.patcher = patch.object(obj, name, new_callable=AsyncMock, return_value=result)

    async def __aenter__(self):
        return self.patcher.__enter__()

    async def __aexit__(self, *args):
        self.patcher.__exit__(*args)
