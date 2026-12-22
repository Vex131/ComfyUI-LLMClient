"""Independent Phase 3 sampled-video session qualification.

Exercises the public Generate pipeline against a local HTTP endpoint. No
provider, browser, persistent user memory, or inherited test cases are used.
"""

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.environ.get("COMFYUI_ROOT", os.path.expanduser("~/ComfyUI")))

import numpy as np
from aiohttp import web
from aiohttp.test_utils import TestServer

from core import memory, session_transport
from providers import capabilities, client
from services import images, video
from comfy_api.latest._input_impl.video_types import VideoFromFile
from tests.test_timeouts import load_nodes
from tests.test_video_preparation import video_settings, tensor_video
from tests.video_fixtures import video_bytes
from tests.video_session_helpers import image_parts, media_observation, sanitized_parts


class VideoSessionQualification(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.requests = []
        self.mode = "direct"
        self.metrics = {}

        async def complete(request):
            body = await request.json()
            self.requests.append(body)
            if self.mode == "agent" and len(self.requests) == 1:
                delta = {"content": json.dumps({
                    "tool": "execute_tool",
                    "args": {"name": "inspect_workflow", "arguments": {}},
                })}
            else:
                delta = {"content": "done"}
            return web.Response(
                text="data: " + json.dumps({"choices": [{"delta": delta}]})
                + "\n\ndata: [DONE]\n\n",
                content_type="text/event-stream",
            )

        app = web.Application()
        app.router.add_post("/v1/chat/completions", complete)
        self.server = TestServer(app)
        await self.server.start_server()
        self.model = {"base_url": str(self.server.make_url("/v1")), "model": "fixture"}
        self.nodes = load_nodes()
        self.node = self.nodes["generate"].LLMGenerate
        self.key_patch = patch.object(client, "resolve_key", return_value="")
        self.key_patch.start()
        self.capacity_patch = patch.object(client, "reliable_context", return_value=50000)
        self.capacity_patch.start()

    async def asyncTearDown(self):
        report_path = os.environ.get("VIDEO_SESSION_EVIDENCE")
        if report_path:
            path = Path(report_path)
            report = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
            report.append({
                "test": self.id(),
                "request_count": len(self.requests),
                "metrics": self.metrics,
                "requests": [{
                    "request_sha256": media_observation(body["messages"])["canonical_messages_sha256"],
                    "serialized_request_bytes": len(json.dumps(
                        body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")),
                    "canonical_parts": sanitized_parts(body["messages"]),
                } for body in self.requests],
            })
            path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        self.key_patch.stop()
        self.capacity_patch.stop()
        await self.server.close()

    def agent_config(self, protocol="native"):
        return {
            "assets_tool": False, "web_tool": False,
            "inspect_workflow_tool": True, "tool_mode": protocol,
            "tool_registration": "dynamic",
        }

    async def test_memory_modes_and_exact_session_media_positions(self):
        """OFF/OFF, ON/OFF, OFF/ON, ON/ON and ON/OFF/ON histories."""
        modes = ((False, False), (True, False), (False, True),
                 (True, True), (True, False, True))
        for sequence in modes:
            with self.subTest(memory=sequence), tempfile.TemporaryDirectory() as directory, \
                    patch.object(memory, "session_directory", return_value=Path(directory)):
                self.requests.clear()
                identifier = memory.new_session()
                result = None
                requested_media = []
                for index, enabled in enumerate(sequence):
                    old_request_count = len(self.requests)
                    video_input = (
                        tensor_video(count=4) if index == 0 else
                        tensor_video(count=8) if len(sequence) == 3 and index in (1, 2) else
                        None
                    )
                    result = await self.node.execute(
                        self.model, prompt=f"turn-{index}",
                        video=video_input,
                        model_config={"video_config": video_settings()},
                        memory=enabled, sessions=identifier,
                        session=result[2] if result else None,
                    )
                    if len(self.requests) > old_request_count:
                        turn = next(message for message in reversed(self.requests[-1]["messages"])
                                    if message.get("role") == "user")
                        requested_media.append(
                            media_observation([turn])["ordered_png_sha256"])
                    else:
                        requested_media.append([])
                history = session_transport.unpack(result[2])[0]["messages"]
                expected_flight = [digest for turn in requested_media for digest in turn]
                self.assertEqual(
                    media_observation(history)["ordered_png_sha256"], expected_flight)
                matrix_result = {
                    "memory": list(sequence),
                    "video_turns": [index for index, hashes in enumerate(requested_media) if hashes],
                    "in_flight_png_sha256": expected_flight,
                    "persisted_video_turns": [],
                    "persistent_png_sha256": [],
                }
                path = memory._session_path("generate", identifier)
                if any(sequence):
                    async with memory.conversation("generate", identifier) as stored:
                        stored_messages = stored["messages"]
                    # In ON/OFF/ON, the video from OFF turn 1 is in-flight only;
                    # only the first and third video turns are committed.
                    saved_turns = ([0, 1, 2] if sequence == (True, False, True) else
                                   [0] if sequence in ((True, False), (True, True), (False, True)) else [])
                    expected = [digest for index in saved_turns for digest in requested_media[index]]
                    persistent_hashes = media_observation(stored_messages)["ordered_png_sha256"]
                    self.assertEqual(persistent_hashes, expected)
                    matrix_result["persisted_video_turns"] = saved_turns
                    matrix_result["persistent_png_sha256"] = persistent_hashes
                    self.assertTrue(path.exists())
                else:
                    self.assertFalse(path.exists())
                self.metrics.setdefault("memory_matrix", []).append(matrix_result)

    async def test_direct_agent_protocols_retries_and_inherited_media(self):
        for agent, protocol in ((False, "native"), (False, "json"),
                                (True, "native"), (True, "json")):
            with self.subTest(agent=agent, protocol=protocol):
                self.requests.clear()
                self.mode = "agent" if agent else "direct"
                options = {"agent_config": self.agent_config(protocol)} if agent else {}
                first = await self.node.execute(
                    self.model, prompt="capture", video=tensor_video(),
                    model_config={"video_config": video_settings()}, **options)
                original = media_observation(session_transport.unpack(first[2])[0]["messages"])
                before = len(self.requests)
                second = await self.node.execute(
                    self.model, prompt="inherit without new source", session=first[2], **options)
                self.assertGreaterEqual(len(self.requests), before + 1)
                self.assertEqual(
                    original["ordered_png_sha256"],
                    media_observation(session_transport.unpack(second[2])[0]["messages"])["ordered_png_sha256"],
                )
                # Every request in an Agent loop must use the same inherited bytes.
                sent_hashes = [
                    media_observation(body["messages"])["ordered_png_sha256"]
                    for body in self.requests[before:]
                ]
                self.assertTrue(all(hashes[-4:] == original["ordered_png_sha256"]
                                    for hashes in sent_hashes))

    async def test_branch_chain_new_video_and_reference_order(self):
        first = await self.node.execute(self.model, prompt="parent", video=tensor_video(),
                                        model_config={"video_config": video_settings()})
        branch_a = await self.node.execute(self.model, prompt="branch A", session=first[2])
        branch_b = await self.node.execute(self.model, prompt="branch B", session=first[2])
        a_hash = media_observation(session_transport.unpack(branch_a[2])[0]["messages"])
        b_hash = media_observation(session_transport.unpack(branch_b[2])[0]["messages"])
        self.assertEqual(a_hash["ordered_png_sha256"], b_hash["ordered_png_sha256"])
        self.assertNotEqual(branch_a[2], branch_b[2])
        reference = np.full((1, 8, 12, 3), .5, dtype=np.float32)
        follow = await self.node.execute(
            self.model, prompt="new media", image=reference, video=tensor_video(),
            session=branch_a[2], model_config={"video_config": video_settings()})
        content = self.requests[-1]["messages"][-1]["content"]
        urls = [p for p in content if p.get("type") == "image_url"]
        self.assertEqual(len(urls), 5)
        self.assertEqual(urls[0]["image_url"]["url"].split(",", 1)[0], "data:image/png;base64")
        self.assertEqual(
            media_observation(session_transport.unpack(follow[2])[0]["messages"])["ordered_png_sha256"][-4:],
            media_observation(self.requests[-1]["messages"])["ordered_png_sha256"][-4:],
        )

    async def test_authenticated_envelope_tampering_restart_and_limits(self):
        first = await self.node.execute(self.model, prompt="video", video=tensor_video(),
                                        model_config={"video_config": video_settings()})
        raw = first[2]
        packed_messages = session_transport.unpack(raw)[0]["messages"]
        self.assertEqual(len(image_parts(packed_messages)), 4)
        for mutate in (
            lambda obj: obj.update(version=999),
            lambda obj: obj["entry"].update(extra="tampered"),
            lambda obj: obj["provenance"].update(identifier="forged"),
            lambda obj: obj.update(signature="0" * 64),
            lambda obj: obj["entry"]["messages"][0]["content"][3]["image_url"].update(
                url="data:image/png;base64,AQ=="),
            lambda obj: obj["entry"]["messages"][0]["content"][2].update(
                text="Video frame at 999 seconds"),
            lambda obj: obj["provenance"]["turns"][0].update(message_end=999),
        ):
            forged = json.loads(raw)
            mutate(forged)
            with self.subTest(forged=forged.get("version")), self.assertRaises(ValueError):
                await self.node.execute(self.model, session=json.dumps(forged))
        with self.assertRaises(ValueError):
            session_transport.unpack('{"version":1,"version":1}')
        with patch.object(session_transport, "_KEY", b"different-process-key"):
            with self.assertRaisesRegex(ValueError, "server restarted"):
                await self.node.execute(self.model, session=raw)
        with patch("core.session_media.media_resources.available_memory", return_value=1):
            with self.assertRaises(ValueError):
                session_transport.unpack(raw)
        child = subprocess.run(
            [sys.executable, "-c",
             "import sys; from core import session_transport; "
             "session_transport.unpack(sys.stdin.read())"],
            input=raw, text=True, capture_output=True,
            cwd=Path(__file__).resolve().parents[1],
        )
        self.assertNotEqual(child.returncode, 0)
        self.assertIn("server restarted", child.stderr)

    async def test_persistent_reopen_after_source_removal_and_atomic_size_failure(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(memory, "session_directory", return_value=Path(directory)):
            source = tensor_video()
            first = await self.node.execute(
                self.model, prompt="persist", video=source, memory=True,
                model_config={"video_config": video_settings()})
            # The session contains canonical image parts, not a reference to source.
            del source
            reopened = await self.node.execute(
                self.model, prompt="reopen", memory=True, session=first[2])
            identifier = json.loads(first[2])["provenance"]["identifier"]
            async with memory.conversation("generate", identifier) as stored:
                stored_messages = stored["messages"]
            self.assertEqual(
                media_observation(stored_messages)["ordered_png_sha256"],
                media_observation(session_transport.unpack(reopened[2])[0]["messages"])["ordered_png_sha256"],
            )
            path = memory._session_path("generate", json.loads(first[2])["provenance"]["identifier"])
            before = path.read_bytes()
            with patch.object(memory.shutil, "disk_usage") as disk_usage:
                disk_usage.return_value.free = 1
                with self.assertRaisesRegex(ValueError, "disk space"):
                    await self.node.execute(self.model, prompt="large", video=tensor_video(),
                                            memory=True, session=reopened[2],
                                            model_config={"video_config": video_settings()})
            self.assertEqual(path.read_bytes(), before)

    async def test_persistent_file_video_reopens_after_source_deletion(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(memory, "session_directory", return_value=Path(directory)):
            source_path = Path(directory) / "fixture.mkv"
            source_path.write_bytes(video_bytes())
            first = await self.node.execute(
                self.model, prompt="file persistence", video=VideoFromFile(str(source_path)),
                memory=True, model_config={"video_config": video_settings()})
            expected = media_observation(
                session_transport.unpack(first[2])[0]["messages"])["ordered_png_sha256"]
            source_path.unlink()
            with patch.object(video, "prepare_video", side_effect=AssertionError("historical preparation")), \
                    patch.object(video, "_open", side_effect=AssertionError("historical decoder")), \
                    patch.object(video, "_encode", side_effect=AssertionError("historical encoding")):
                later = await self.node.execute(
                    self.model, prompt="continue after source deletion", memory=True,
                    session=first[2])
            actual = media_observation(
                session_transport.unpack(later[2])[0]["messages"])["ordered_png_sha256"]
            self.assertEqual(actual, expected)
            identifier = json.loads(first[2])["provenance"]["identifier"]
            script = (
                "import asyncio,json,sys; from pathlib import Path; from core import memory,session_transport; "
                "from tests.video_session_helpers import media_observation; "
                "directory,identifier=sys.argv[1:]; "
                "memory.session_directory=lambda:Path(directory)\n"
                "async def load():\n"
                " async with memory.conversation('generate',identifier) as entry: return entry\n"
                "entry=asyncio.run(load()); "
                "provenance={'persistent':True,'identifier':identifier,'revision':entry['_session_revision'],"
                "'digest':memory.entry_digest(entry),'turns':[],'omitted':False}; "
                "fresh=session_transport.pack(entry,provenance); "
                "assert session_transport.unpack(fresh)[0]['messages']==entry['messages']; "
                "print(json.dumps(media_observation(entry['messages'])['ordered_png_sha256']))"
            )
            reopened_process = subprocess.run(
                [sys.executable, "-c", script, directory, identifier],
                cwd=Path(__file__).resolve().parents[1], text=True, capture_output=True)
            self.assertEqual(reopened_process.returncode, 0, reopened_process.stderr)
            self.assertEqual(json.loads(reopened_process.stdout), expected)

    async def test_prepare_and_png_encode_once_for_agent_iterations_and_inheritance(self):
        for agent, protocol in ((False, "native"), (True, "json")):
            with self.subTest(agent=agent), patch.object(
                    video, "prepare_video", wraps=video.prepare_video) as prepare, \
                    patch.object(images, "encode_batch", wraps=images.encode_batch) as encode:
                self.requests.clear()
                self.mode = "agent" if agent else "direct"
                options = {"agent_config": self.agent_config(protocol)} if agent else {}
                encoded_count = 4
                with patch.object(video, "_encode", wraps=video._encode) as png_encode:
                    first = await self.node.execute(
                        self.model, prompt="prepare actual encoded frames",
                        video=tensor_video(), model_config={"video_config": video_settings()}, **options)
                self.assertEqual(prepare.call_count, 1)
                self.assertEqual(encode.call_count, 0)
                self.assertEqual(png_encode.call_count, encoded_count)
                self.metrics[f"{'agent' if agent else 'direct'}_preparation_calls"] = 1
                self.metrics[f"{'agent' if agent else 'direct'}_png_encode_calls"] = png_encode.call_count
                prepare.reset_mock()
                encode.reset_mock()
                with patch.object(video, "_encode", wraps=video._encode) as inherited_encode:
                    await self.node.execute(
                        self.model, prompt="reuse inherited", session=first[2], **options)
                self.assertEqual(prepare.call_count, 0)
                self.assertEqual(encode.call_count, 0)
                self.assertEqual(inherited_encode.call_count, 0)
                self.metrics[f"{'agent' if agent else 'direct'}_inherited_reprepare_calls"] = 0
                self.metrics[f"{'agent' if agent else 'direct'}_inherited_png_encode_calls"] = 0

    async def test_inherited_media_obeys_reduced_image_and_request_limits(self):
        first = await self.node.execute(self.model, prompt="source media", video=tensor_video(),
                                        model_config={"video_config": video_settings()})
        count = len(self.requests)
        with patch.object(capabilities, "model_image_limit", return_value=2):
            with self.assertRaisesRegex(ValueError, "image limit|images"):
                await self.node.execute(self.model, prompt="too many inherited frames",
                                        session=first[2])
        self.assertEqual(len(self.requests), count)
        with patch.object(client, "MAX_REQUEST_BYTES", 256):
            with self.assertRaisesRegex(ValueError, "size|bytes|128 MiB"):
                await self.node.execute(self.model, prompt="oversized inherited frames",
                                        session=first[2])
        self.assertEqual(len(self.requests), count)

    async def test_digest_conflict_and_concurrent_independent_sessions_are_atomic(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(memory, "session_directory", return_value=Path(directory)):
            identifier = memory.new_session()
            first = await self.node.execute(
                self.model, prompt="digest guarded", video=tensor_video(),
                memory=True, sessions=identifier, model_config={"video_config": video_settings()})
            path = memory._session_path("generate", identifier)
            before = path.read_bytes()
            disk = json.loads(before)
            disk["messages"].append({"role": "user", "content": "untracked external edit"})
            path.write_text(json.dumps(disk), encoding="utf-8")
            tampered_bytes = path.read_bytes()
            request_count = len(self.requests)
            with self.assertRaisesRegex(ValueError, "stale"):
                await self.node.execute(self.model, prompt="digest conflict", memory=True,
                                        session=first[2])
            self.assertEqual(len(self.requests), request_count)
            self.assertEqual(path.read_bytes(), tampered_bytes)

            ids = [memory.new_session(), memory.new_session()]
            results = await asyncio.gather(*(
                self.node.execute(self.model, prompt=f"independent-{index}",
                                  video=tensor_video(), memory=True, sessions=item,
                                  model_config={"video_config": video_settings()})
                for index, item in enumerate(ids)))
            self.assertEqual(len(results), 2)
            self.assertTrue(all(memory._session_path("generate", item).exists() for item in ids))

    async def test_revision_conflict_rejected_before_transport(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(memory, "session_directory", return_value=Path(directory)):
            identifier = memory.new_session()
            first = await self.node.execute(
                self.model, prompt="persisted video", video=tensor_video(),
                memory=True, sessions=identifier, model_config={"video_config": video_settings()})
            async with memory.conversation("generate", identifier) as stored:
                stored["messages"].append({"role": "user", "content": "external edit"})
            request_count = len(self.requests)
            with self.assertRaisesRegex(ValueError, "stale"):
                await self.node.execute(
                    self.model, prompt="must not send", memory=True, session=first[2])
            self.assertEqual(len(self.requests), request_count)

    async def test_nonempty_destination_promotion_preserves_target_identity(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(memory, "session_directory", return_value=Path(directory)):
            target = memory.new_session()
            async with memory.conversation("generate", target) as stored:
                stored["messages"] = [
                    {"role": "user", "content": "destination"},
                    {"role": "assistant", "content": "destination answer"},
                ]
            temporary = await self.node.execute(
                self.model, prompt="temporary with video", video=tensor_video(),
                model_config={"video_config": video_settings()})
            promoted = await self.node.execute(
                self.model, prompt="promote", memory=True, sessions=target,
                session=temporary[2])
            envelope = json.loads(promoted[2])
            self.assertEqual(envelope["provenance"]["identifier"], target)
            users = [message["content"] for message in envelope["entry"]["messages"]
                     if message["role"] == "user" and isinstance(message["content"], str)]
            self.assertIn("destination", users)
            self.assertEqual(len(image_parts(envelope["entry"]["messages"])), 4)

    async def test_all_cross_mode_pairs_and_timestamp_disabled_order(self):
        for upstream_agent in (False, True):
            for downstream_agent in (False, True):
                with self.subTest(upstream=upstream_agent, downstream=downstream_agent):
                    first = await self.node.execute(
                        self.model, prompt="Observe without describing the answer.",
                        video=tensor_video(),
                        model_config={"video_config": video_settings()},
                        agent_config=self.agent_config() if upstream_agent else None)
                    original, _ = session_transport.unpack(first[2])
                    with patch.object(video, "prepare_video", side_effect=AssertionError("reprepared")), \
                            patch.object(video, "_encode", side_effect=AssertionError("reencoded")):
                        second = await self.node.execute(
                            self.model, prompt="What changed?", session=first[2],
                            agent_config=self.agent_config() if downstream_agent else None)
                    self.assertEqual(session_transport.unpack(second[2])[0]["messages"][:len(original["messages"])],
                                     original["messages"])
                    self.assertEqual(session_transport.unpack(first[2])[0], original)
        labeled = await self.node.execute(self.model, video=tensor_video(), prompt="Observe.",
                                          model_config={"video_config": video_settings()})
        unlabeled = await self.node.execute(
            self.model, video=tensor_video(), prompt="Observe.",
            model_config={"video_config": video_settings(frame_timestamps=False)})
        first, second = (session_transport.unpack(r[2])[0]["messages"] for r in (labeled, unlabeled))
        self.assertEqual(media_observation(first)["ordered_png_sha256"],
                         media_observation(second)["ordered_png_sha256"])
        self.assertFalse(any(p.get("text", "").startswith("Video frame at")
                             for p in second[0]["content"]))

    async def test_actual_persistent_branch_revision_and_repeated_stale_execution(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(memory, "session_directory", return_value=Path(directory)):
            shared_config = {"video_config": video_settings()}
            identity, ignored_local = memory.new_session(), memory.new_session()
            parent = await self.node.execute(
                self.model, prompt="parent", video=tensor_video(), memory=True,
                sessions=identity, model_config=shared_config)
            winner = await self.node.execute(
                self.model, prompt="winner", video=tensor_video(count=8), memory=True,
                session=parent[2], sessions=ignored_local, model_config=shared_config)
            self.assertEqual(session_transport.unpack(winner[2])[1]["identifier"], identity)
            self.assertFalse(memory._session_path("generate", ignored_local).exists())
            path = memory._session_path("generate", identity)
            committed = path.read_bytes()
            requests = len(self.requests)
            for _ in range(2):
                with self.assertRaisesRegex(ValueError, "stale"):
                    await self.node.execute(
                        self.model, prompt="stale branch", session=parent[2],
                        memory=True, model_config=shared_config)
                self.assertEqual(path.read_bytes(), committed)
                self.assertEqual(len(self.requests), requests)
            self.assertEqual(shared_config, {"video_config": video_settings()})

    async def test_multiple_video_promotion_is_deduplicated_and_headless(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(memory, "session_directory", return_value=Path(directory)):
            first = await self.node.execute(self.model, prompt="first", video=tensor_video(),
                                            model_config={"video_config": video_settings()})
            second = await self.node.execute(self.model, prompt="second", video=tensor_video(count=8),
                                             session=first[2], model_config={"video_config": video_settings()})
            original = session_transport.unpack(second[2])[0]["messages"]
            target = memory.new_session()
            for prompt in ("promote once", "promote again"):
                promoted = await self.node.execute(self.model, prompt=prompt, memory=True,
                                                   sessions=target, session=second[2])
                actual = session_transport.unpack(promoted[2])[0]["messages"]
                self.assertEqual(actual[:len(original)], original)
                self.assertEqual(media_observation(actual)["ordered_png_sha256"],
                                 media_observation(original)["ordered_png_sha256"])
            async with memory.conversation("generate", target) as saved:
                self.assertEqual(saved["messages"], actual)
            headless = await self.node.execute(self.model, prompt="headless", memory=True, session=second[2])
            entry, provenance = session_transport.unpack(headless[2])
            memory.parse_session(provenance["identifier"])
            self.assertEqual(entry["messages"][:len(original)], original)
