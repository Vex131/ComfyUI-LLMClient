"""Real SQLite retrieval/selection regressions; model transport is synthetic."""
import json
import copy
import sys
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from services.retrieval import settings
from services.retrieval.storage import RetrievalStore
from services.retrieval.indexing import build_index
from services.retrieval.search import search, finalize_results
from services.retrieval.native import NativeIndex, configured_adapter, _NATIVE_OWNER
from tests.test_retrieval_native import FixtureEngine


def vectors(model, texts, **kwargs):
    return {"identity": "fixture", "data": [
        {"index": i, "embedding": [1.0, 1.0]} for i, _ in enumerate(texts)]}


class FinalSelectionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.store = RetrievalStore(Path(self.directory.name) / "disposable.sqlite3")
        self.addCleanup(self.store.close)
        self.collection = self.store.create_collection("owner", "selection")
        self.store.put_document("owner", self.collection, "rejected", [
            "apple unsupported apple unsupported apple unsupported\n\nbad context"])
        self.store.put_document("owner", self.collection, "accepted", [
            "apple valid\n\nnearby background\n\n# Boundary\n\nunrelated section"])
        self.build = build_index(
            self.store, "owner", self.collection, vectors, "fixture",
            lambda text: len(text.split()), max_tokens=3, overlap_chars=0)

    def shortlist(self):
        return search(self.store, "owner", self.collection, "apple", mode="lexical",
                      limit=8, candidate_limit=8, neighbors=2, context_bytes=0,
                      passage_limit=0, primary_only=True)

    def test_shortlist_precedes_final_budget_and_expansion(self):
        rows = self.shortlist()
        self.assertGreaterEqual(len(rows), 2)
        self.assertTrue(all("neighbors" not in row for row in rows))
        accepted = [row for row in rows if row["source"] == "accepted"]
        self.assertTrue(accepted)
        selected = finalize_results(
            self.store, "owner", self.collection, accepted, index_id=self.build,
            limit=1, neighbors=2, context_bytes=1000)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["source"], "accepted")
        self.assertTrue(selected[0]["neighbors"])
        for near in selected[0]["neighbors"]:
            self.assertEqual(near["source"], "accepted")
            self.assertEqual(near["section_id"], selected[0]["section_id"])
            self.assertEqual(near["evidence_role"], "context")
            self.assertEqual(near["verification"]["status"], "not_assessed")
            self.assertEqual(near["relationship"]["primary_id"], selected[0]["id"])
        self.assertNotIn("unrelated section", json.dumps(selected))

    def test_discarded_primary_has_no_neighbors_and_primary_first_budget(self):
        rows = self.shortlist()
        accepted = next(row for row in rows if row["source"] == "accepted")
        rejected = next(row for row in rows if row["source"] == "rejected")
        budget = len(accepted["text"].encode())
        selected = finalize_results(
            self.store, "owner", self.collection, [accepted, rejected],
            limit=1, neighbors=2, context_bytes=budget)
        self.assertEqual([row["id"] for row in selected], [accepted["id"]])
        self.assertEqual(selected[0]["neighbors"], [])
        self.assertEqual(finalize_results(
            self.store, "owner", self.collection, [], limit=1, neighbors=2), [])

    def test_independently_assessed_neighbor_keeps_its_own_classification(self):
        primary = next(row for row in self.shortlist() if row["source"] == "accepted")
        initial = finalize_results(self.store, "owner", self.collection, [primary],
                                   limit=1, neighbors=2)
        neighbor = initial[0]["neighbors"][0]
        annotation = {"index": 9, "status": "verified", "classification": "contextual", "quotes": []}
        final = finalize_results(self.store, "owner", self.collection, [primary],
                                 limit=1, neighbors=2, assessments={neighbor["id"]: annotation})
        returned = next(row for row in final[0]["neighbors"] if row["id"] == neighbor["id"])
        self.assertEqual(returned["verification"], annotation)
        self.assertTrue(returned["independently_assessed"])
        self.assertEqual(returned["evidence_role"], "context")

    def test_finalization_fences_revision_and_tampered_offsets(self):
        rows = self.shortlist()
        with self.assertRaisesRegex(RuntimeError, "source changed"):
            finalize_results(self.store, "owner", self.collection,
                             [dict(rows[0], start=999)], index_id=self.build)
        self.store.put_document("owner", self.collection, "new", ["new revision"])
        with self.assertRaisesRegex(RuntimeError, "index changed"):
            finalize_results(self.store, "owner", self.collection, rows, index_id=self.build)


class NativeFinalSelectionTests(unittest.IsolatedAsyncioTestCase):
    async def test_persistent_ordinary_and_verified_search_do_not_mutate_files_or_database(self):
        from services.retrieval import native, storage
        trusted = settings._validate_settings({})
        trusted["verification"] = {"profiles": {"fixture": {
            "resource_policy": "operator_isolated", "max_context": 32768,
            "model": {"base_url": "http://fixture.invalid/v1", "model": "fixture"},
            "model_config": {"max_output_tokens": 512}}}}
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(settings, "load_settings", return_value=trusted):
            root = Path(directory)
            source = root / "source.txt"
            source.write_text("apple valid source", encoding="utf-8")
            database = root / "collections.sqlite3"
            with patch.object(native, "storage_path", return_value=database):
                index = NativeIndex(str(source), {
                    "device": "CPU", "retrieval": "lexical",
                    "persistence": {"persistence": "collection", "collection_name": "disposable"}},
                    FixtureEngine())
            adapter = configured_adapter(index, {**index.config, "verification": {"profile": "fixture"}})
            statements = []
            class TracedStore(RetrievalStore):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    self.db.set_trace_callback(statements.append)
            def snapshot():
                return {p.name: (p.stat().st_size, p.stat().st_mtime_ns,
                                  hashlib.sha256(p.read_bytes()).hexdigest())
                        for p in root.iterdir() if p.is_file()}
            outcome = {"status": "ok", "selected_indices": [0],
                       "candidates": [{"index": 0, "status": "verified",
                                       "classification": "supporting", "quotes": ["valid"]}]}
            # Warm the reconstructable RAM lexical cache before observations.
            await index.search_async("apple", 1)
            before = snapshot()
            with patch.object(storage, "RetrievalStore", TracedStore), \
                    patch("services.retrieval.verification.verify", AsyncMock(return_value=outcome)):
                for _ in range(3):
                    await index.search_async("apple", 1)
                    await adapter.search_async("apple", 1)
            self.assertEqual(snapshot(), before)
            self.assertFalse(any(sql.lstrip().upper().startswith(
                ("INSERT", "UPDATE", "DELETE", "CREATE", "ALTER", "REPLACE")) for sql in statements))
            self.assertFalse(any("verification" in path.name for path in root.iterdir()))

    async def test_generate_agent_real_document_tool_handoff(self):
        import aiohttp
        import services.retrieval as retrieval
        from services.retrieval import native
        from providers import client
        from core.agent import engine
        from tests.test_timeouts import load_nodes
        nodes = load_nodes()
        trusted = settings._validate_settings({})
        trusted["verification"] = {"profiles": {"fixture": {
            "resource_policy": "operator_isolated", "max_context": 32768,
            "model": {"base_url": "http://fixture.invalid/v1", "model": "fixture"},
            "model_config": {"max_output_tokens": 512}}}}
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(settings, "load_settings", return_value=trusted):
            source = Path(directory, "notes.txt")
            source.write_text("apple unsupported " * 12 + "\n\napple valid\n\nnearby background",
                              encoding="utf-8")
            config = {"device": "CPU", "retrieval": "lexical", "chunk_size": 64,
                      "chunk_overlap": 0, "neighbor_count": 1, "top_k": 1,
                      "verification": {"profile": "fixture", "max_candidates": 8}}
            index = NativeIndex(str(source), config, FixtureEngine())
            self.addCleanup(index._store.close)
            session = MagicMock()
            session.__aenter__ = AsyncMock(return_value=session)
            session.__aexit__ = AsyncMock(return_value=False)
            captured = []
            selection = {"empty": False}
            async def turn(session, base, key, payload, **kwargs):
                captured.append(copy.deepcopy(payload))
                if len(captured) == 1:
                    return "", "", [{"id": "search", "name": "search_documents",
                                      "arguments": json.dumps({"query": "apple"})}]
                return "done", "", []
            async def assess(query, candidates, config, **kwargs):
                return {"status": "ok", "selected_indices": [] if selection["empty"] else [
                    row["index"] for row in candidates if "valid" in row["text"]],
                    "candidates": [{"index": row["index"], "status": "verified",
                                    "classification": "supporting" if "valid" in row["text"] else "unrelated",
                                    "quotes": []} for row in candidates]}
            aliases = {"timeout_test.services.retrieval": retrieval,
                       "timeout_test.services.retrieval.native": native}
            with patch.dict(sys.modules, aliases), \
                    patch.object(native, "load_native_index", return_value=index) as loader, \
                    patch.object(aiohttp, "ClientSession", return_value=session), \
                    patch.object(client, "resolve_key", return_value=""), \
                    patch.object(client, "ensure_vllm_awake", new_callable=AsyncMock), \
                    patch.object(client, "count_chat", new_callable=AsyncMock, return_value=None), \
                    patch.object(engine, "chat_turn", side_effect=turn), \
                    patch("services.retrieval.verification.verify", side_effect=assess) as verifier:
                result = await nodes["generate"].LLMGenerate.execute(
                    {"base_url": "http://fixture.invalid", "model": "fixture"}, prompt="Find evidence",
                    files={"file_path": str(source)}, agent_config={
                        "tool_registration": "dynamic", "tool_mode": "native",
                        "web_tool": False, "assets_tool": False, "rag_config": config})
                success_capture = copy.deepcopy(captured)
                selection["empty"] = True
                captured.clear()
                empty_result = await nodes["generate"].LLMGenerate.execute(
                    {"base_url": "http://fixture.invalid", "model": "fixture"}, prompt="Unsupported claim",
                    files={"file_path": str(source)}, agent_config={
                        "tool_registration": "dynamic", "tool_mode": "native",
                        "web_tool": False, "assets_tool": False, "rag_config": config})
            self.assertEqual(result[0], "done")
            self.assertEqual(empty_result[0], "done")
            self.assertEqual(loader.call_count, 2)
            self.assertEqual(verifier.call_count, 2)
            empty_tool = next(message for message in captured[1]["messages"] if message["role"] == "tool")
            self.assertEqual(json.loads(empty_tool["content"])["results"], [])
            self.assertNotIn("apple unsupported", empty_tool["content"])
            tool = next(message for message in success_capture[1]["messages"] if message["role"] == "tool")
            delivered = json.loads(tool["content"])
            primary = [row for row in delivered["results"] if not row["expanded"]]
            self.assertEqual(len(primary), 1)
            self.assertIn("valid", primary[0]["text"])
            self.assertEqual(primary[0]["document_id"], index._store.list_documents(
                _NATIVE_OWNER, index.collection_id)[0]["id"])
            self.assertTrue(delivered["verification"]["candidate_mapping"])
            for near in [row for row in delivered["results"] if row["expanded"]]:
                self.assertEqual(near["evidence_role"], "context")
                self.assertEqual(near["relationship"]["primary_id"], primary[0]["id"])

    async def test_real_native_async_verifies_primary_only_and_no_persistent_query_writes(self):
        trusted = settings._validate_settings({})
        trusted["verification"] = {"profiles": {"fixture": {
            "resource_policy": "operator_isolated", "max_context": 32768,
            "model": {"base_url": "http://fixture.invalid/v1", "model": "fixture"},
            "model_config": {"max_output_tokens": 512}}}}
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(settings, "load_settings", return_value=trusted):
            source = Path(directory, "notes.txt")
            source.write_text("apple unsupported " * 12 + "\n\napple valid\n\nnearby background",
                              encoding="utf-8")
            index = NativeIndex(str(source), {
                "device": "CPU", "retrieval": "lexical", "chunk_size": 64,
                "chunk_overlap": 0, "neighbor_count": 1, "context_tokens": 128,
                "verification": {"profile": "fixture", "max_candidates": 8,
                                 "evidence_policy": "strict"}}, FixtureEngine())
            try:
                calls = []
                async def assess(query, candidates, config, **kwargs):
                    calls.append(candidates)
                    return {"status": "ok", "selected_indices": [
                        row["index"] for row in candidates if "valid" in row["text"]],
                        "candidates": [
                            {"index": row["index"], "classification": (
                                "supporting" if "valid" in row["text"] else "unrelated"),
                             "status": "verified", "quotes": (
                                 ["valid"] if "valid" in row["text"] else [])}
                            for row in candidates]}
                changes = index._store.db.total_changes
                statements = []
                index._store.db.set_trace_callback(statements.append)
                with patch("services.retrieval.verification.verify", side_effect=assess):
                    result = await index.search_async("apple", 1)
                    again = await index.search_async("apple", 1)
                self.assertEqual(result, again)
                self.assertGreater(len(calls[0]), 1)
                primary = [row for row in result["results"] if not row["expanded"]]
                self.assertEqual(len(primary), 1)
                self.assertIn("valid", primary[0]["text"])
                self.assertEqual(primary[0]["verification"]["classification"], "supporting")
                for near in [row for row in result["results"] if row["expanded"]]:
                    if near.get("independently_assessed"):
                        self.assertEqual(near["verification"]["classification"], "unrelated")
                    else:
                        self.assertEqual(near["verification"]["status"], "not_assessed")
                    self.assertEqual(near["relationship"]["primary_id"], primary[0]["id"])
                self.assertEqual(index._store.db.total_changes, changes)
                self.assertFalse(any(sql.lstrip().upper().startswith(
                    ("INSERT", "UPDATE", "DELETE", "CREATE", "REPLACE")) for sql in statements))
                # Query-only settings reuse the existing payload/index representation.
                identity = index.build_id
                changed = configured_adapter(index, {**index.config, "top_k": 1,
                    "verification": {"profile": "fixture", "accepted_classes": ["contradictory"]}})
                self.assertEqual(changed.build_id, identity)
            finally:
                index._store.close()
