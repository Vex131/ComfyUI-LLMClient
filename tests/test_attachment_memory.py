"""Captured HTTP acceptance tests for node-owned persistent attachment reuse."""
import copy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import numpy as np

from core import attachments, context, memory, session_transport
from services import images, video, video_content
from services.image_config import DEFAULT_SETTINGS
from tests import test_image_integration as integration
from tests.test_image_metadata import MetadataFixture
from tests.test_timeouts import load_nodes
from tests.test_video_preparation import tensor_video, video_settings
from tests.video_session_helpers import image_parts
from tests.video_fixtures import video_bytes


AGENT = {"assets_tool": False, "web_tool": False, "inspect_workflow_tool": False,
         "tool_mode": "native", "max_iterations": 2}


def owner(node_id, workflow_id="attachment-test-workflow"):
    return SimpleNamespace(unique_id=node_id, session_owner=memory.entry_digest(node_id)[:32],
                           extra_pnginfo={"workflow": {"id": workflow_id}})


class AttachmentMemoryIntegration(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        await integration.ImageIntegrationTests.asyncSetUp(self)
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.storage = patch.object(memory, "session_directory", return_value=self.root / "sessions")
        self.storage.start()
        self.node = self.nodes["generate"].LLMGenerate
        self.node.hidden = owner("owner-A")
        self.identifier = memory.new_session()
        self.capacity = patch.object(integration.client, "reliable_context", return_value=50000)
        self.capacity.start()
        self.document = self.root / "reference.txt"
        self.document.write_text("ATTACHMENT_FILE_ORIGINAL_726", encoding="utf-8")

    async def asyncTearDown(self):
        self.capacity.stop()
        self.storage.stop()
        self.directory.cleanup()
        await integration.ImageIntegrationTests.asyncTearDown(self)

    async def generate(self, *, image=None, video=None, files=None, agent=None, **kwargs):
        return await self.node.execute(self.model, prompt="follow", image=image, video=video, files=files,
                                       memory=kwargs.pop("memory", True),
                                       sessions=kwargs.pop("sessions", self.identifier),
                                       agent_config=agent, **kwargs)

    async def stored(self):
        async with memory.conversation("generate", self.identifier) as entry:
            return copy.deepcopy(entry)

    async def test_repeat_partial_change_revert_and_reopen_images_direct_and_agent(self):
        for agent in (None, AGENT, dict(AGENT, tool_mode="json")):
            with self.subTest(mode=agent):
                self.identifier = memory.new_session()
                await self.generate(image=self.batch, agent=agent)
                await self.generate(image=self.batch.copy(), agent=agent)
                self.assertEqual(len(image_parts(self.requests[-1]["messages"])), 3)
                self.assertFalse(image_parts(self.requests[-1]["messages"][-1:]))
                self.assertIn("Reuse earlier attachment reference: image/", str(self.requests[-1]["messages"][-1]))
                changed = self.batch.copy()
                changed[1].fill(.25)
                await self.generate(image=changed, agent=agent)
                self.assertEqual(len(image_parts(self.requests[-1]["messages"][-1:])), 1)
                self.assertEqual(len(image_parts(self.requests[-1]["messages"])), 4)
                await self.generate(image=self.batch, agent=agent)
                self.assertFalse(image_parts(self.requests[-1]["messages"][-1:]))
                self.assertEqual(len(image_parts(self.requests[-1]["messages"])), 4)
                # New node class object, same persistent owner identity: no process-local cache.
                self.node = load_nodes()["generate"].LLMGenerate
                self.node.hidden = owner("owner-A")
                await self.generate(image=self.batch.copy(), agent=agent)
                stored = await self.stored()
                self.assertEqual(len(image_parts(stored["messages"])), 4)
                self.assertEqual(len(stored["_attachment_reuse"]), 4)
                self.assertNotIn("base64", str(stored["_attachment_reuse"]))

    async def test_node_session_and_memory_isolation(self):
        await self.generate(image=self.batch)
        self.node.hidden = owner("owner-B")
        await self.generate(image=self.batch)
        self.assertEqual(len(image_parts(self.requests[-1]["messages"])), 6)
        self.assertEqual(len(image_parts(self.requests[-1]["messages"][-1:])), 3)
        await self.generate(image=self.batch, sessions=memory.new_session())
        self.assertEqual(len(image_parts(self.requests[-1]["messages"])), 3)
        prior = await self.stored()
        await self.generate(image=self.batch, memory=False)
        self.assertEqual(len(image_parts(self.requests[-1]["messages"])), 9)
        self.assertEqual((await self.stored())["messages"], prior["messages"])
        self.node.hidden = None
        await self.generate(image=self.batch)
        self.assertEqual(len(image_parts(self.requests[-1]["messages"][-1:])), 3)

    async def test_inherited_recall_without_connected_media_with_memory_on_and_off(self):
        for agent in (None, AGENT):
            for persist in (False, True):
                self.identifier = memory.new_session()
                first = await self.generate(image=self.batch, agent=agent)
                self.node.hidden = owner("receiver-B")
                with patch.object(images, "encode_batch", side_effect=AssertionError("must not encode")):
                    follow = await self.generate(session=first[2], agent=agent, memory=persist)
                self.assertEqual(len(image_parts(self.requests[-1]["messages"])), 3)
                self.assertFalse(image_parts(self.requests[-1]["messages"][-1:]))
                self.assertEqual(len(image_parts(session_transport.unpack(follow[2])[0]["messages"])), 3)
                self.node.hidden = owner("owner-A")

    async def test_same_node_off_to_on_recalls_media_and_files_without_session_socket(self):
        for agent in (None, AGENT):
            self.identifier = memory.new_session()
            runtime_owner = memory.new_session().split(":")[0]
            self.document.write_text("ATTACHMENT_FILE_ORIGINAL_726", encoding="utf-8")
            first = await self.generate(
                image=self.batch, video=tensor_video(), files={"file_path": str(self.document)},
                model_config={"video_config": video_settings()}, agent=agent, memory=False,
                session_owner=runtime_owner)
            self.assertFalse(memory._session_path("generate", self.identifier).exists())
            self.assertEqual(len(image_parts(session_transport.unpack(first[2])[0]["messages"])), 7)
            self.document.unlink()
            with patch.object(images, "encode_batch", side_effect=AssertionError("must not re-encode")), \
                    patch("services.documents.extract_documents", side_effect=AssertionError("must not reread")):
                result = await self.generate(agent=agent, session_owner=runtime_owner)
            current = self.requests[-1]["messages"]
            self.assertEqual(len(image_parts(current)), 7)
            self.assertIn("ATTACHMENT_FILE_ORIGINAL_726", str(current))
            saved = await self.stored()
            self.assertEqual(len(image_parts(saved["messages"])), 7)
            self.assertIn("ATTACHMENT_FILE_ORIGINAL_726", str(saved["messages"]))
            self.assertEqual(len(session_transport.unpack(result[2])[0]["messages"]), 4)

    async def test_files_persist_deduplicate_change_and_recall_after_disconnect(self):
        descriptor = {"file_path": str(self.document)}
        for agent in (None, AGENT):
            self.identifier = memory.new_session()
            self.document.write_text("ATTACHMENT_FILE_ORIGINAL_726", encoding="utf-8")
            await self.generate(files=descriptor, agent=agent)
            await self.generate(files=descriptor, agent=agent)
            sent = json.dumps(self.requests[-1]["messages"])
            self.assertEqual(sent.count("ATTACHMENT_FILE_ORIGINAL_726"), 1)
            self.assertNotIn("ATTACHMENT_FILE_ORIGINAL_726", str(self.requests[-1]["messages"][-1]))
            self.assertIn("Reuse earlier attachment reference: files/", str(self.requests[-1]["messages"][-1]))
            self.document.write_text("ATTACHMENT_FILE_CHANGED_982", encoding="utf-8")
            last = await self.generate(files=descriptor, agent=agent)
            self.assertEqual(json.dumps(self.requests[-1]["messages"]).count("ATTACHMENT_FILE_CHANGED_982"), 1)
            with patch("services.documents.extract_documents", side_effect=AssertionError("must not reread")):
                await self.generate(session=last[2], agent=agent)
            self.assertIn("ATTACHMENT_FILE_CHANGED_982", str(self.requests[-1]["messages"]))
            self.assertEqual(str((await self.stored())["messages"]).count("ATTACHMENT_FILE_ORIGINAL_726"), 1)

    async def test_image_metadata_is_part_of_identity_and_survives_recall(self):
        cfg = {"image_config": dict(DEFAULT_SETTINGS.as_dict(), include_metadata=True)}
        source = np.zeros((1, 2, 4, 3), np.float32)
        with MetadataFixture() as fixture:
            name = fixture.png("source.png", {"prompt": '{"seed":18446744073709551615}'})
            hidden = fixture.hidden([name])
            self.node.hidden = hidden
            first = await self.generate(image=source, model_config=cfg)
            await self.generate(image=source.copy(), model_config=cfg)
            self.assertEqual(str(self.requests[-1]["messages"]).count("18446744073709551615"), 1)
            fixture.png(name, {"prompt": '{"seed":12345678901234567890}'})
            last = await self.generate(image=source, model_config=cfg)
            self.assertEqual(len(image_parts(self.requests[-1]["messages"][-1:])), 1)
            self.assertIn("12345678901234567890", str(self.requests[-1]["messages"][-1]))
            self.node.hidden = owner("receiver-B")
            await self.generate(session=last[2], model_config=cfg)
            self.assertIn("12345678901234567890", str(self.requests[-1]["messages"]))

    async def test_mixed_images_files_and_video_repeat_and_inherited_video_recall(self):
        cfg = {"video_config": video_settings()}
        for agent in (None, AGENT):
            self.identifier = memory.new_session()
            with patch.object(video, "prepare_video", wraps=video.prepare_video) as prepare:
                first = await self.generate(image=self.batch, video=tensor_video(),
                                            files={"file_path": str(self.document)},
                                            model_config=cfg, agent=agent)
                last = await self.generate(image=self.batch.copy(), video=tensor_video(),
                                           files={"file_path": str(self.document)},
                                           model_config=cfg, agent=agent)
                self.assertEqual(prepare.call_count, 1)
                self.assertEqual(len(image_parts(self.requests[-1]["messages"])), 7)
                self.assertFalse(image_parts(self.requests[-1]["messages"][-1:]))
                self.assertEqual(str(self.requests[-1]["messages"]).count("ATTACHMENT_FILE_ORIGINAL_726"), 1)
                self.node.hidden = owner("receiver-B")
                for persist in (False, True):
                    await self.generate(session=last[2], model_config=cfg, agent=agent, memory=persist)
                    self.assertEqual(prepare.call_count, 1)
                    self.assertEqual(len(image_parts(self.requests[-1]["messages"])), 7)
                    self.assertFalse(image_parts(self.requests[-1]["messages"][-1:]))
                self.node.hidden = owner("owner-A")

    async def test_file_backed_video_clones_reuse_without_decoding_and_preserve_cursor(self):
        from comfy_api.latest._input_impl.video_types import VideoFromFile
        data = video_bytes()
        path = self.root / "source.mkv"
        path.write_bytes(data)
        cfg = {"video_config": video_settings()}
        with patch.object(video, "prepare_video", wraps=video.prepare_video) as prepare:
            await self.generate(video=VideoFromFile(str(path)), model_config=cfg)
            await self.generate(video=VideoFromFile(str(path)), model_config=cfg)
            self.assertEqual(prepare.call_count, 1)
            self.assertFalse(image_parts(self.requests[-1]["messages"][-1:]))
            buffer = io.BytesIO(data)
            buffer.seek(7)
            await self.generate(video=VideoFromFile(buffer), model_config=cfg)
            self.assertEqual(prepare.call_count, 1)
            self.assertEqual(buffer.tell(), 7)

    async def test_stable_node_owner_reuses_across_workflow_rename_and_missing_metadata(self):
        await self.generate(image=self.batch)
        for workflow_id in ("different-workflow", None, ""):
            self.node.hidden = owner("owner-A", workflow_id)
            await self.generate(image=self.batch)
            self.assertFalse(image_parts(self.requests[-1]["messages"][-1:]))
        self.node.hidden = SimpleNamespace(unique_id="owner-A")
        await self.generate(image=self.batch)
        await self.generate(image=self.batch)
        self.assertEqual(len(image_parts(self.requests[-1]["messages"][-1:])), 3)

    async def test_reordered_and_batch_to_single_images_do_not_retransmit(self):
        for agent in (None, AGENT):
            self.identifier = memory.new_session()
            await self.generate(image=self.batch, agent=agent)
            await self.generate(image=self.batch[[2, 0, 1]], agent=agent)
            self.assertFalse(image_parts(self.requests[-1]["messages"][-1:]))
            self.assertIn("(current Image 1)", str(self.requests[-1]["messages"][-1]))
            await self.generate(image=self.batch[2:], agent=agent)
            self.assertFalse(image_parts(self.requests[-1]["messages"][-1:]))
            self.assertEqual(len(image_parts(self.requests[-1]["messages"])), 3)

    async def test_metadata_identity_survives_reordered_and_single_image_labels(self):
        cfg = {"image_config": dict(DEFAULT_SETTINGS.as_dict(), include_metadata=True)}
        source = np.zeros((2, 2, 4, 3), np.float32)
        with MetadataFixture() as fixture:
            names = [fixture.png("a.png", {"prompt": '{"seed":11}'}),
                     fixture.png("b.png", {"prompt": '{"seed":22}'})]
            self.node.hidden = fixture.hidden(names)
            await self.generate(image=source, model_config=cfg)
            self.node.hidden = fixture.hidden(names[::-1])
            await self.generate(image=source, model_config=cfg)
            self.assertFalse(image_parts(self.requests[-1]["messages"][-1:]))
            self.node.hidden = fixture.hidden(names[1:])
            await self.generate(image=source[:1], model_config=cfg)
            self.assertFalse(image_parts(self.requests[-1]["messages"][-1:]))
            self.assertEqual(len(image_parts(self.requests[-1]["messages"])), 2)

    async def test_changed_unsampled_video_source_and_failed_identity_attach_again(self):
        cfg = {"video_config": video_settings(sampling="uniform_count", target_frames=2)}
        for agent in (None, AGENT):
            self.identifier = memory.new_session()
            source = tensor_video()
            await self.generate(video=source, model_config=cfg, agent=agent)
            source._VideoFromComponents__components.images[1].fill_(.123)
            await self.generate(video=source, model_config=cfg, agent=agent)
            self.assertEqual(len(image_parts(self.requests[-1]["messages"][-1:])), 2)
            with patch.object(video_content, "source_identity", return_value=None):
                await self.generate(video=source, model_config=cfg, agent=agent)
            self.assertEqual(len(image_parts(self.requests[-1]["messages"][-1:])), 2)
            with patch.object(video_content, "source_identity",
                              side_effect=["a" * 64, None, "a" * 64]):
                await self.generate(video=source, model_config=cfg, agent=agent)
            self.assertEqual(len(image_parts(self.requests[-1]["messages"][-1:])), 2)

    async def test_failed_changed_attachments_never_commit_reuse_state(self):
        await self.generate(image=self.batch, files={"file_path": str(self.document)})
        before = await self.stored()
        changed = self.batch.copy()
        changed[0].fill(.3)
        self.document.write_text("ATTACHMENT_FAILURE_NEW_421", encoding="utf-8")
        with patch.object(integration.client, "chat_stream",
                          new=AsyncMock(side_effect=RuntimeError("fixture failure"))):
            with self.assertRaisesRegex(RuntimeError, "fixture failure"):
                await self.generate(image=changed, files={"file_path": str(self.document)})
        self.assertEqual(await self.stored(), before)
        await self.generate(image=changed, files={"file_path": str(self.document)})
        self.assertEqual(len(image_parts(self.requests[-1]["messages"][-1:])), 1)
        self.assertIn("ATTACHMENT_FAILURE_NEW_421", str(self.requests[-1]["messages"][-1]))

    async def test_promoted_temporary_turn_keeps_durable_attachment_records_valid(self):
        first = await self.generate(image=self.batch[:1])
        ephemeral = await self.generate(session=first[2], memory=False)
        changed = np.ones_like(self.batch[:1]) * .25
        await self.generate(session=ephemeral[2], image=changed)
        stored = await self.stored()
        self.assertEqual(len(stored["messages"]), 6)
        self.assertEqual(sorted(r["index"] for r in stored["_attachment_reuse"]), [0, 4])
        await self.generate(image=changed.copy())
        self.assertFalse(image_parts(self.requests[-1]["messages"][-1:]))

    async def test_compaction_restores_connected_images_metadata_and_files(self):
        management = {"auto_compaction": True, "max_context": 4000, "keep_recent_tokens": 0}
        for agent in (None, AGENT):
            self.identifier = memory.new_session()
            await self.generate(image=self.batch, files={"file_path": str(self.document)},
                                agent=agent, context_management=management)
            async def count(compactor, messages, tools=None):
                return context.TokenCount(5000 if image_parts(messages) else 100, "provider-native")
            with patch.object(context.Compactor, "count", new=count):
                await self.generate(image=self.batch, files={"file_path": str(self.document)},
                                    agent=agent, context_management=management)
            current = self.requests[-1]["messages"][-1]
            self.assertEqual(len(image_parts([current])), 3)
            self.assertIn("ATTACHMENT_FILE_ORIGINAL_726", str(current))

    async def test_reordered_metadata_fallback_uses_current_labels_and_image_order(self):
        management = {"auto_compaction": True, "max_context": 4000, "keep_recent_tokens": 0}
        cfg = {"image_config": dict(DEFAULT_SETTINGS.as_dict(), include_metadata=True)}
        source = np.zeros((3, 2, 4, 3), np.float32)
        source[1].fill(.5)
        source[2].fill(1)
        with MetadataFixture() as fixture:
            names = [fixture.png("a.png", {"prompt": '{"seed":11}'}),
                     fixture.png("b.png", {"prompt": '{"seed":22}'}),
                     fixture.png("c.png", {"prompt": '{"seed":33}'})]
            for agent in (None, AGENT):
                for order in ((1, 0), (1, 2)):
                    self.identifier = memory.new_session()
                    self.node.hidden = fixture.hidden(names[:2])
                    await self.generate(image=source[:2], model_config=cfg,
                                        agent=agent, context_management=management)
                    self.node.hidden = fixture.hidden([names[index] for index in order])
                    async def count(compactor, messages, tools=None):
                        new_images = 1 if order[1] == 2 else 0
                        return context.TokenCount(
                            5000 if len(image_parts(messages)) > new_images else 100, "provider-native")
                    current_input = source[list(order)].copy()
                    with patch.object(context.Compactor, "count", new=count):
                        await self.generate(image=current_input, model_config=cfg,
                                            agent=agent, context_management=management)
                    current = self.requests[-1]["messages"][-1]
                    texts = [part["text"] for part in current["content"] if part["type"] == "text"]
                    self.assertEqual([text for text in texts if text in ("Image 1", "Image 2")],
                                     ["Image 1", "Image 2"])
                    metadata = [text for text in texts if " metadata (" in text]
                    self.assertTrue(metadata[0].startswith("Image 1 metadata"))
                    self.assertTrue(metadata[1].startswith("Image 2 metadata"))
                    self.assertEqual([json.loads(text.split("\n", 1)[1])["fields"]["prompt"]
                                      for text in metadata],
                                     ['{"seed":22}', '{"seed":11}' if order[1] == 0 else '{"seed":33}'])
                    expected, _ = images.encode_batch(current_input, cfg, hidden=self.node.hidden)
                    self.assertEqual(image_parts([current]),
                                     image_parts([{"role": "user", "content": expected}]))


class AttachmentOwnershipTests(unittest.TestCase):
    def test_more_than_256_distinct_attachment_records_keep_reusing(self):
        hidden = owner("A")
        stored = {"messages": []}
        first = attachments.AttachmentMemory(hidden, stored, stored)
        groups = [[{"type": "image_url", "image_url": {"url": "fixture/" + str(index)}}]
                  for index in range(300)]
        content = [part for group in groups for part in first.take("image", group)]
        stored["messages"].append({"role": "user", "content": content})
        first.commit(stored, stored["messages"], 0)
        self.assertEqual(len(stored["_attachment_reuse"]), 300)
        second = attachments.AttachmentMemory(hidden, stored, stored)
        repeated = [part for group in groups for part in second.take("image", group)]
        self.assertFalse(image_parts([{"role": "user", "content": repeated}]))

    def test_invalid_composed_video_container_is_not_a_reuse_hit(self):
        from comfy_api.latest._input_impl.video_types import VideoFromList
        source = VideoFromList([tensor_video()])
        settings = {"video_config": video_settings()}
        self.assertIsNotNone(video_content.source_identity(source, settings))
        source.videos = tuple(source.videos)
        self.assertIsNone(video_content.source_identity(source, settings))

    def test_fallback_does_not_mutate_equal_older_reuse_turns(self):
        hidden = owner("A")
        original = [{"type": "image_url", "image_url": {"url": "fixture"}}]
        stored = {"messages": []}
        first = attachments.AttachmentMemory(hidden, stored, stored)
        stored["messages"].append({"role": "user", "content": first.take("image", original)})
        first.commit(stored, stored["messages"], 0)
        reuse = attachments.AttachmentMemory(hidden, stored, stored)
        notes = reuse.take("image", original)
        older = {"role": "user", "content": copy.deepcopy(notes)}
        current = {"role": "user", "content": copy.deepcopy(notes)}
        before = copy.deepcopy(older)
        projected = [older, current]
        reuse.apply(projected, current)
        self.assertEqual(older, before)
        self.assertEqual(len(image_parts([current])), 1)

    def test_unknown_owner_corrupt_records_and_removed_history_fail_closed(self):
        parts = [{"type": "text", "text": "Image 1"}, {"type": "image_url", "image_url": {"url": "fixture"}}]
        stored = {"messages": []}
        first = attachments.AttachmentMemory(owner("A"), stored, stored)
        sent = first.take("image", parts)
        stored["messages"].append({"role": "user", "content": sent})
        first.commit(stored, stored["messages"], 0)
        unknown = attachments.AttachmentMemory(None, stored, stored)
        self.assertTrue(any(p.get("type") == "image_url" for p in unknown.take("image", parts)))
        stored["messages"][0]["content"][-1]["image_url"]["url"] = "changed"
        changed = attachments.AttachmentMemory(owner("A"), stored, stored)
        self.assertTrue(any(p.get("type") == "image_url" for p in changed.take("image", parts)))
        stored["_attachment_reuse"] = "invalid"
        self.assertTrue(attachments.AttachmentMemory(owner("A"), stored, stored).take("image", parts))


if __name__ == "__main__":
    unittest.main()
