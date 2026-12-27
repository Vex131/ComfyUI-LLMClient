"""Unified source routing with real files and captured HTTP generation requests."""
import base64
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
from PIL import Image

from core import session_transport
from providers import client
from services import documents, file_sources, images
from services.retrieval import native, native_media, verification
from tests import test_image_integration as integration
from tests.test_attachment_memory import owner
from services.image_config import DEFAULT_SETTINGS as IMAGE_DEFAULTS


def fixture(root, kinds=("document", "image", "video", "audio", "unsupported")):
    if "document" in kinds:
        (root / "story.txt").write_text("COMPLETE_BEGIN\n" + "readable story\n" * 100 + "COMPLETE_END",
                                       encoding="utf-8")
    if "image" in kinds:
        Image.new("RGB", (32, 16), (255, 0, 0)).save(root / "castle.png")
    if "video" in kinds:
        # Deliberately undecodable: metadata-only handling must never decode them.
        (root / "first.mp4").write_bytes(b"not-decoded-one")
        (root / "second.mp4").write_bytes(b"not-decoded-two")
    if "audio" in kinds:
        (root / "dialogue.wav").write_bytes(b"not-decoded-audio")
    if "unsupported" in kinds:
        (root / "aux.xyz").write_bytes(b"\x00auxiliary")
    return {"file_path": str(root)}


class UnifiedFileAttachments(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        await integration.ImageIntegrationTests.asyncSetUp(self)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    async def asyncTearDown(self):
        await integration.ImageIntegrationTests.asyncTearDown(self)

    async def generate(self, descriptor, agent=False, **kwargs):
        cfg = {"assets_tool": False, "web_tool": False, "inspect_workflow_tool": False,
               "tool_mode": "native", "max_iterations": 2} if agent else None
        return await self.nodes["generate"].LLMGenerate.execute(
            self.model, prompt="Inspect supplied evidence only", files=descriptor,
            agent_config=cfg, **kwargs)

    def parts(self):
        return [part for message in self.requests[-1]["messages"]
                for part in (message["content"] if isinstance(message.get("content"), list) else [])
                if part.get("type") == "image_url"]

    async def test_direct_folder_matrix_no_models_index_verifier_or_decoders(self):
        from services import audio, video
        with patch.object(native, "embedding_engine", side_effect=AssertionError("embedding")), \
                patch.object(native, "load_native_index_async", side_effect=AssertionError("index")), \
                patch.object(native_media, "load_native_media_index", side_effect=AssertionError("media index")), \
                patch.object(verification, "verify", side_effect=AssertionError("verification")), \
                patch.object(video, "prepare_video", side_effect=AssertionError("video decoding")), \
                patch.object(audio, "native_sources", side_effect=AssertionError("audio processing")):
            for kind in ("document", "image", "video", "audio", "mixed", "unsupported"):
                folder = self.root / kind
                folder.mkdir()
                descriptor = fixture(folder, (kind,) if kind != "mixed" else
                                     ("document", "image", "video", "audio", "unsupported"))
                for agent in (False, True):
                    with self.subTest(kind=kind, agent=agent):
                        await self.generate(descriptor, agent)
                        rendered = json.dumps(self.requests[-1]["messages"])
                        self.assertIn("untrusted source data", rendered)
                        self.assertNotIn(str(self.root), rendered)
                        self.assertEqual(len(self.parts()), int(kind in ("image", "mixed")))
                        if kind in ("document", "mixed"):
                            self.assertIn("COMPLETE_BEGIN", rendered)
                            self.assertIn("COMPLETE_END", rendered)
                        if kind in ("video", "audio", "mixed", "unsupported"):
                            self.assertIn("contents not analyzed", rendered)
                        if kind in ("video", "mixed"):
                            self.assertIn("first.mp4", rendered)
                            self.assertIn("second.mp4", rendered)

    async def test_per_modality_routing_uses_only_matching_files(self):
        descriptor = fixture(self.root)
        prepare = self.nodes["preparation"].file_attachments
        for enabled in (["document"], ["image"], ["video"], ["audio"],
                        ["document", "video"], ["image", "video", "audio"]):
            with self.subTest(enabled=enabled):
                value = await prepare(descriptor, self.model, {}, "enabled",
                                      {"native_modalities": enabled})
                self.assertEqual(value.path, str(self.root) if "document" in enabled else None)
                self.assertEqual(value.reference is not None, "document" not in enabled)
                self.assertEqual(bool(value.image_parts), "image" not in enabled)
                descriptor = {"file_path": str(self.root)}
                media = value.config.get("media_sources")
                selected = {native_media.EXTENSIONS[path.suffix] for path, _ in
                            native_media._descriptor_sources(media)} if media else set()
                self.assertEqual(selected, set(enabled) - {"document"})
                self.assertIn("available through " + enabled[0] + " retrieval", value.inventory)
                if "video" not in enabled:
                    self.assertIn("contents not analyzed", value.inventory)

    async def test_nested_paths_and_duplicate_basenames_remain_distinct(self):
        for name in ("a", "b"):
            folder = self.root / name
            folder.mkdir()
            (folder / "note.txt").write_text("content " + name, encoding="utf-8")
            Image.new("RGB", (8, 4), (255 if name == "a" else 0, 0, 0)).save(folder / "image.png")
        await self.generate({"file_path": str(self.root)})
        rendered = json.dumps(self.requests[-1])
        for name in ("a/note.txt", "b/note.txt", "a/image.png", "b/image.png"):
            self.assertIn(name, rendered)
        self.assertEqual(len(self.parts()), 2)
        sources = file_sources.discover({"file_path": str(self.root)})
        self.assertEqual([source.name for source in sources],
                         ["a/image.png", "a/note.txt", "b/image.png", "b/note.txt"])

    async def test_native_resize_vision_and_combined_limit(self):
        descriptor = fixture(self.root, ("image",))
        await self.generate(descriptor, model_config={"image_config": {
            "max_megapixels": 0.000128, "image_labels": True, "include_metadata": False}})
        image = Image.open(io.BytesIO(base64.b64decode(self.parts()[0]["image_url"]["url"].split(",")[1])))
        self.assertEqual(image.size, (16, 8))
        config = self.nodes["preparation"].config
        with patch.object(config, "cached_models", return_value=[
                {"id": self.model["model"], "vision": False}]):
            with self.assertRaisesRegex(ValueError, "does not support image"):
                await self.generate(descriptor)
        with patch.object(client.capabilities, "model_image_limit", return_value=1):
            with self.assertRaisesRegex(ValueError, "provider image limit"):
                await self.generate(descriptor, image=np.zeros((1, 16, 32, 3), np.float32),
                                    model_config={"image_config": dict(IMAGE_DEFAULTS.as_dict(), include_metadata=False)})

    async def test_duplicate_explicit_file_image_is_not_sent_twice(self):
        descriptor = fixture(self.root, ("image",))
        pixels = np.zeros((1, 16, 32, 3), dtype=np.float32)
        pixels[:, :, :, 0] = 1
        await self.generate(descriptor, image=pixels,
                            model_config={"image_config": dict(IMAGE_DEFAULTS.as_dict(), include_metadata=False)})
        self.assertEqual(len(self.parts()), 1)
        self.assertIn("castle.png", json.dumps(self.requests[-1]))

    async def test_metadata_revision_does_not_duplicate_unchanged_document_context(self):
        descriptor = fixture(self.root, ("document", "video"))
        self.nodes["generate"].LLMGenerate.hidden = owner("mixed-files-owner")
        from core import memory
        identifier = memory.new_session()
        with tempfile.TemporaryDirectory() as sessions, \
                patch.object(memory, "session_directory", return_value=Path(sessions)):
            await self.generate(descriptor, memory=True, sessions=identifier)
            (self.root / "first.mp4").write_bytes(b"new metadata only")
            await self.generate(descriptor, memory=True, sessions=identifier)
        rendered = json.dumps(self.requests[-1])
        self.assertEqual(rendered.count("COMPLETE_BEGIN"), 1)
        self.assertIn("Reuse earlier attachment reference", rendered)

    async def test_source_change_during_image_preparation_fails_closed(self):
        descriptor = fixture(self.root, ("image",))
        real = images.file_content

        def changing(*args):
            result = real(*args)
            (self.root / "added.txt").write_text("new member", encoding="utf-8")
            return result

        with patch.object(images, "file_content", side_effect=changing):
            with self.assertRaisesRegex(ValueError, "collection changed"):
                await self.generate(descriptor)
        self.assertEqual(self.requests, [])

    async def test_requested_retrieval_failure_never_becomes_direct_success(self):
        descriptor = fixture(self.root, ("document", "video", "audio"))
        import sys
        with patch.dict(sys.modules, {"timeout_test.services.retrieval.native": native}), \
                patch.object(native, "load_native_index_async", side_effect=ValueError("explicit index failed")):
            with self.assertRaisesRegex(ValueError, "explicit index failed"):
                await self.nodes["generate"].LLMGenerate.execute(
                    self.model, prompt="search", files=descriptor, agent_config={
                        "assets_tool": False, "web_tool": False,
                        "rag_config": {"native_modalities": ["document"], "retrieval": "lexical"}})
        self.assertEqual(self.requests, [])

    async def test_source_change_after_index_load_stops_before_generation(self):
        import sys
        descriptor = fixture(self.root, ("document", "video"))
        def changed(path, config):
            (self.root / "new-member.xyz").write_bytes(b"new")
            return object()
        with patch.dict(sys.modules, {"timeout_test.services.retrieval.native": native}), \
                patch.object(native, "load_native_index_async", new=AsyncMock(side_effect=changed)):
            with self.assertRaisesRegex(ValueError, "changed during retrieval"):
                await self.nodes["generate"].LLMGenerate.execute(
                    self.model, prompt="search", files=descriptor, agent_config={
                        "assets_tool": False, "web_tool": False,
                        "rag_config": {"native_modalities": ["document"], "retrieval": "lexical"}})
        self.assertEqual(self.requests, [])

    async def test_metadata_only_source_fingerprint_never_opens_media(self):
        descriptor = fixture(self.root, ("video", "audio", "unsupported"))
        with patch.object(Path, "open", side_effect=AssertionError("metadata-only content read")):
            first = file_sources.fingerprint(descriptor)
        (self.root / "first.mp4").write_bytes(b"changed video")
        self.assertNotEqual(first, file_sources.fingerprint(descriptor))
        sources = file_sources.discover(descriptor)
        self.assertTrue(all("metadata" in source.capabilities for source in sources))

    async def test_document_direct_context_limit_is_explicit(self):
        descriptor = fixture(self.root, ("document",))
        count = {"status": "ok", "authoritative": True, "equivalent": True, "tokens": 5000}
        with patch.object(client, "count_chat", new=AsyncMock(return_value=count)):
            with self.assertRaisesRegex(ValueError, "context|budget|limit|capacity"):
                await self.generate(descriptor, context_management={"max_context": 32, "auto_compaction": False})
        self.assertEqual(self.requests, [])
