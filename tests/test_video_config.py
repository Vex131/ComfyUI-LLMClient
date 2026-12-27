"""Video configuration isolation and unchanged text/image request contracts."""

import asyncio
import copy
import hashlib
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from unittest.mock import AsyncMock, patch

import numpy as np
from aiohttp import web
from aiohttp.test_utils import TestServer

from providers import client
from core import continuation
from services.video_config import DEFAULT_SETTINGS, VideoSettings, resolve_video_config
from tests.test_timeouts import load_nodes


class VideoConfigTests(unittest.TestCase):
    def test_defaults_and_public_append_only_schema(self):
        nodes = load_nodes()
        node = nodes["video_config"].LLMVideoConfig
        schema = node.define_schema()
        defaults = DEFAULT_SETTINGS.as_dict()
        self.assertNotIn("config_version", defaults)
        self.assertEqual(defaults["sampling"], "fixed_fps")
        self.assertEqual(defaults["context_overflow"], "reduce_frames")
        self.assertNotIn("max_frames", defaults)
        self.assertEqual((schema.node_id, schema.display_name, schema.category),
                         ("LLMVideoConfig", "LLM Video Config", "LLM Client"))
        self.assertEqual({field.name for field in schema.inputs}, set(defaults) - {"config_version", "max_frames"})
        fields = {field.name: field for field in schema.inputs}
        ordered = [field.name for field in schema.inputs]
        self.assertEqual(ordered[ordered.index("frame_timestamps") + 1], "calibrate_frame_tokens")
        calibration = fields["calibrate_frame_tokens"]
        self.assertIsNone(getattr(calibration, "display_name", None))
        for text in ("frames from the connected video", "separate sample requests when needed",
                     "reuses compatible saved results", "No video input means no calibration requests"):
            self.assertIn(text, calibration.tooltip)
        for name in ("sample_fps", "interval_seconds"):
            self.assertGreater(fields[name].min, 0.0)
            self.assertEqual(fields[name].min, float.fromhex("0x0.0000000000001p-1022"))
        self.assertEqual(fields["max_megapixels"].min, 0)
        self.assertEqual(fields["min_megapixels"].min, 1e-6)
        self.assertEqual(fields["max_megapixels"].display_name, "Max megapixels")
        self.assertEqual(fields["min_megapixels"].display_name, "Min megapixels")
        self.assertEqual([field.name for field in schema.outputs], ["video_config"])
        self.assertEqual(node.execute()[0], resolve_video_config().as_dict())
        self.assertFalse(resolve_video_config().remove_duplicates)
        self.assertFalse(resolve_video_config().calibrate_frame_tokens)
        self.assertFalse(resolve_video_config(
            {k: v for k, v in defaults.items() if k != "calibrate_frame_tokens"}).calibrate_frame_tokens)
        model = nodes["config"].LLMModelConfig
        self.assertEqual([field.name for field in model.define_schema().inputs[-2:]],
                         ["video_config", "audio_config"])
        self.assertTrue(model.define_schema().inputs[-1].optional)
        self.assertEqual(model.execute()[0], {
            "temperature": -1, "top_p": -1, "top_k": -1,
            "min_p": 0.05, "repetition_penalty": 1.0,
            "frequency_penalty": 0.0, "presence_penalty": 0.0,
            "sampling_defaults": ["temperature", "top_p", "top_k", "min_p",
                                  "repetition_penalty", "frequency_penalty", "presence_penalty"],
            "max_output_tokens": -1, "timeout_seconds": 300,
        })
        generate = nodes["generate"].LLMGenerate.define_schema()
        self.assertEqual([field.name for field in generate.inputs[-2:]], ["video", "audio"])
        self.assertTrue(generate.inputs[-1].optional)
        self.assertNotIn("video_config", [field.name for field in generate.inputs])
        self.assertEqual([field.name for field in generate.outputs],
                         ["output", "reasoning", "session", "stats"])

    def test_strict_validation_and_numeric_boundaries(self):
        defaults = dict(DEFAULT_SETTINGS.as_dict(), sampling="fixed_fps")
        for field, good in {
            "mode": ["auto", "native", "sampled_frames"],
            "sample_fps": [0.001, 30, 60], "max_megapixels": [0, 1e-6, .5, 2],
            "start_time": [0, 100], "end_time": [-1, 0.001, 100],
            "frame_timestamps": [True, False],
        }.items():
            for value in good:
                with self.subTest(field=field, value=value):
                    self.assertEqual(getattr(resolve_video_config(dict(defaults, **{field: value})), field), value)
        for field, bad in {
            "mode": ["AUTO", "", None, 1, []],
            "sampling": ["uniform", "scene", "", None, 1, []],
            "sample_fps": [0, -1, "2", True, None, float("nan"), float("inf"), 10**1000],
            "max_megapixels": [-1, 1e-7, False, None, float("inf"), float("nan")],
            "start_time": [-0.1, True, "0", None],
            "end_time": [-2, -0.5, 0, True, None],
            "frame_timestamps": [0, 1, "true", None],
            "calibrate_frame_tokens": [0, 1, "true", None],
            "include_audio": [0, 1, "true", None],
        }.items():
            for value in bad:
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    resolve_video_config(dict(defaults, **{field: value}))
        for field in defaults.keys() - {"remove_duplicates", "calibrate_frame_tokens", "include_audio"}:
            with self.subTest(missing=field), self.assertRaises(ValueError):
                resolve_video_config({k: v for k, v in defaults.items() if k != field})
        for value in ({}, [], "auto", dict(defaults, extra=1), dict(defaults, max_frames=32),
                      dict(defaults, config_version=2), dict(defaults, start_time=1, end_time=1),
                      dict(defaults, start_time=2, end_time=1)):
            with self.assertRaises(ValueError):
                resolve_video_config(value)
        for old in ("max_resolution", "min_resolution"):
            with self.assertRaisesRegex(ValueError, "Recreate"):
                resolve_video_config(dict(defaults, **{old: 64}))
        for value in (0, 1e-7, True, float("nan"), .6):
            with self.assertRaises(ValueError):
                resolve_video_config(dict(defaults, context_overflow="balanced", min_megapixels=value))
        self.assertEqual(resolve_video_config(dict(defaults, min_megapixels=False)).min_megapixels, .05)
        with self.assertRaises(FrozenInstanceError):
            resolve_video_config().mode = "native"

    def test_node_and_consumption_boundaries_validate(self):
        nodes = load_nodes()
        bad = dict(DEFAULT_SETTINGS.as_dict(), sampling="fixed_fps", sample_fps=True)
        for boundary in (
            lambda: nodes["video_config"].LLMVideoConfig.execute(**{k: v for k, v in bad.items() if k not in ("config_version", "max_frames")}),
            lambda: nodes["config"].LLMModelConfig.execute(video_config=bad),
            lambda: nodes["preparation"].prepare(
                {"base_url": "local", "model": "m"}, "", None,
                {"video_config": bad}, "auto", "default", None, None, None, False, video=object()),
            lambda: nodes["preparation"].prepare(
                {"base_url": "local", "model": "m"}, "", None,
                {"video_config": None}, "auto", "default", None, None, None, False, video=object()),
        ):
            with self.assertRaises(ValueError):
                boundary()

    def test_shared_config_and_concurrent_execution_local_resolution(self):
        nodes = load_nodes()
        make = nodes["config"].LLMModelConfig.execute
        original = nodes["video_config"].LLMVideoConfig.execute()[0]
        left, right = make(video_config=original)[0], make(video_config=original)[0]
        self.assertIsNot(left["video_config"], right["video_config"])
        left["video_config"]["target_frames"] = 1
        self.assertEqual(original["target_frames"], 128)
        self.assertEqual(right["video_config"]["target_frames"], 128)
        before = copy.deepcopy(right)

        def resolve(index):
            local, _ = nodes["preparation"].settings(right, None)
            prepared = nodes["preparation"].prepare(
                {"base_url": "local", "model": "m"}, "hello", None, local, "auto",
                "default", None, None, None, False)
            prepared.sampling["video_config"]["target_frames"] = index + 1
            self.assertEqual(local["video_config"]["target_frames"], 128)
            local["video_config"]["mode"] = "native"
            return prepared.sampling["video_config"]

        with ThreadPoolExecutor(max_workers=4) as executor:
            results = list(executor.map(resolve, range(16)))
        self.assertEqual([r["target_frames"] for r in results], list(range(1, 17)))
        self.assertEqual(right, before)
        self.assertEqual(original, resolve_video_config().as_dict())

    def test_exact_historical_signature_and_checkpoint_compatibility(self):
        prep = load_nodes()["preparation"]
        model = {"base_url": "local", "model": "fixture"}
        base, management = prep.settings({
            "temperature": 0.5, "max_output_tokens": 200,
        }, {"max_context": 5000})
        for agent in (None, {}):
            args = (management, agent, "system", "text", "", "auto", 1)
            before = prep.signature(model, base, *args)
            structural = {k: v for k, v in base.items() if k not in (
                "temperature", "top_p", "top_k", "seed", "max_tokens", "timeout_seconds", "max_context")}
            historical = json.dumps([model, structural, management, agent is not None, "system",
                                     "text", "", None, None],
                                    sort_keys=True, ensure_ascii=True, default=str)
            self.assertEqual(before, hashlib.sha256(historical.encode()).hexdigest())
            alternatives = {"mode": "native", "sampling": "fixed_fps", "sample_fps": 10.0,
                            "target_frames": 4, "max_megapixels": 16.777216, "start_time": 1.0,
                            "end_time": 3.0, "frame_timestamps": False}
            for name, value in alternatives.items():
                settings = dict(base, video_config=dict(DEFAULT_SETTINGS.as_dict(), **{name: value}))
                self.assertEqual(prep.signature(model, settings, *args), before, name)
                entry = {"generate_signature": before, "context_checkpoint": {"end": 1},
                         "context_usage_anchor": {"count": 1},
                         "chat_schema_signature": "chat", "agent_representation_signature": "agent",
                         "agent_authorization_signature": "auth",
                         "live_continuation": {"descriptor": "unchanged"}}
                saved = copy.deepcopy(entry)
                prep.invalidate_incompatible(entry, prep.signature(model, settings, *args))
                self.assertEqual(entry, saved)
            image_config = {"max_megapixels": 1.9, "image_labels": False}
            self.assertEqual(prep.signature(model, dict(base, image_config=image_config), *args), before)
            self.assertNotEqual(prep.signature(model, dict(base, max_output_tokens=201), *args), before)


class VideoProviderSeparationTests(unittest.IsolatedAsyncioTestCase):
    async def test_video_changes_preserve_live_continuation_and_execution_checkpoints(self):
        nodes = load_nodes()
        node = nodes["generate"].LLMGenerate
        model = {"base_url": "http://localhost", "model": "fixture"}
        observed = []
        checkpoint = {"end": 1, "summary": "prior"}
        anchor = {"count": 1, "digest": "prior", "tokens": 10}

        async def direct(*args, **kwargs):
            entry = args[8]
            if entry["messages"]:
                self.assertEqual(entry["context_checkpoint"], checkpoint)
                self.assertEqual(entry["context_usage_anchor"], anchor)
                self.assertEqual(entry["chat_schema_signature"], "chat")
                self.assertEqual(entry["agent_representation_signature"], "agent")
            messages = [{"role": "system", "content": args[1]}] + list(entry["messages"])
            messages.append({"role": "user", "content": args[2]})
            payload = client.build_chat_payload("fixture", messages, args[4], 1)
            scope = continuation.observe("http://localhost/v1/chat/completions", "", payload, 123)
            observed.append((scope.status, scope.reason))
            entry["messages"].extend([messages[-1], {"role": "assistant", "content": "ok"}])
            entry.update(context_checkpoint=dict(checkpoint), context_usage_anchor=dict(anchor),
                         chat_schema_signature="chat", agent_representation_signature="agent")
            return "ok", "", "", "stats"

        with patch.object(nodes["chat"], "run", side_effect=direct):
            result = await node.execute(model, system_prompt="system", prompt="first", seed=1)
            for name, value in {
                "mode": "native", "sampling": "fixed_fps", "sample_fps": 10.0,
                "target_frames": 4, "max_megapixels": 16.777216, "start_time": 1.0,
                "end_time": 3.0, "frame_timestamps": False,
            }.items():
                settings = dict(DEFAULT_SETTINGS.as_dict(), **{name: value})
                result = await node.execute(model, prompt="next", seed=1, session=result[2],
                                            model_config={"video_config": settings})
                self.assertEqual(observed[-1],
                                 ("unverified", "structural_prefix_matches_eviction_unknown"))

    async def test_shared_model_two_generate_nodes_text_image_and_agent_payloads(self):
        requests = []

        async def handler(request):
            requests.append(await request.json())
            return web.Response(
                text='data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n',
                content_type="text/event-stream")

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        nodes = load_nodes()
        config = nodes["config"].LLMModelConfig.execute()[0]
        video = nodes["video_config"].LLMVideoConfig.execute(mode="native")[0]
        connected = nodes["config"].LLMModelConfig.execute(video_config=video)[0]
        before = copy.deepcopy(connected)
        async with TestServer(app) as server:
            model = {"base_url": str(server.make_url("/v1")), "model": "fixture"}
            with patch.object(client, "resolve_key", return_value=""), \
                    patch.object(client, "count_chat", new_callable=AsyncMock, return_value=None):
                for agent in (None, {"assets_tool": False, "web_tool": False}):
                    for image in (None, np.zeros((1, 4, 6, 3), dtype=np.float32)):
                        requests.clear()
                        for settings in (config, connected):
                            await nodes["generate"].LLMGenerate.execute(
                                model, model_config=settings, prompt="hello", seed=1,
                                agent_config=agent, image=image, live_stats=False)
                        self.assertEqual(requests[0], requests[1])
                        self.assertNotIn("video_config", json.dumps(requests))
                requests.clear()
                await asyncio.gather(*[
                    nodes["generate"].LLMGenerate.execute(
                        model, model_config=connected, prompt="shared", seed=1, live_stats=False)
                    for _ in range(2)])
                self.assertEqual(requests[0], requests[1])
        self.assertEqual(connected, before)
        self.assertEqual(video["mode"], "native")
