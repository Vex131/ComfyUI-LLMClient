"""Real native search/storage with synthetic embeddings, never model-quality evidence."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from services.retrieval import settings, verification
from services.retrieval.native import NativeIndex, configured_adapter, verify_result
from tests.test_retrieval_native import FixtureEngine


class RetrievalIndependenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_frozen_semantic_cases_exercise_shared_mapping_not_model_quality(self):
        fixture = json.loads((Path(__file__).parent / "fixtures/verification_reliability.json").read_text())
        cases = fixture["cases"]
        self.assertEqual(len({case["id"] for case in cases}), 16)
        self.assertEqual(sum(case["split"] == "heldout" for case in cases), 4)
        trusted = settings.load_settings()
        trusted["verification"] = {"profiles": {"check": {
            "resource_policy": "operator_isolated", "max_context": 8192,
            "model": {"base_url": "http://fixture", "model": "fixture"},
            "model_config": {"max_output_tokens": 512}}}}
        for case in cases:
            rows = [{"index": row["index"], "text": row["text"]} for row in case["candidates"]]
            response = json.dumps({"candidates": [
                {"index": row["index"], "classification": row["expected"][0],
                 "quotes": [row["text"]]} for row in reversed(case["candidates"])]})
            with self.subTest(case=case["id"]), \
                    patch.object(settings, "load_settings", return_value=trusted), \
                    patch.object(verification, "_generate", AsyncMock(return_value=response)) as generate:
                result = await verification.verify(case["query"], rows, {
                    **fixture["config"], "profile": "check", "instruction": "Honor the specified information need."})
                self.assertEqual(result["status"], "ok")
                self.assertEqual([r["index"] for r in result["candidates"]], [r["index"] for r in rows])
                prompt = json.loads(generate.call_args.args[2])
                self.assertEqual(prompt["candidates"], rows)
                self.assertEqual(prompt["instruction"], "Honor the specified information need.")
                self.assertNotIn("expected", json.dumps(prompt))

    async def test_hybrid_and_reranking_do_not_require_generation(self):
        class Ranker:
            def __init__(self, **kwargs):
                pass

            def rerank(self, model, query, texts, **kwargs):
                return {"results": [{"index": i, "relevance_score": .9}
                                    for i in range(len(texts))]}

        trusted = settings.load_settings()
        trusted["verification"] = {}
        for mode in ("hybrid", "hybrid_rerank"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                source = Path(directory, "notes.txt")
                source.write_text("An apple rests beside the window.", encoding="utf-8")
                engine = FixtureEngine()
                engine.registry = engine.runtime = None
                with patch.object(settings, "load_settings", return_value=trusted), \
                        patch.object(verification, "_generate", AsyncMock(
                            side_effect=AssertionError("generation is not retrieval"))) as generate, \
                        patch("services.retrieval.reranking.RerankingEngine", Ranker):
                    index = NativeIndex(str(source), {
                        "device": "CPU", "retrieval": {"retrieval": mode}}, engine)
                    try:
                        for _ in range(2):
                            result = await index.search_async("apple", 1)
                            self.assertIn("apple", result["results"][0]["text"])
                            self.assertTrue(result["results"][0]["passage_id"])
                            self.assertNotIn("verification", result)
                            self.assertNotIn("verification", result["results"][0])
                            if mode == "hybrid_rerank":
                                self.assertEqual(result["results"][0]["relevance_score"], .9)
                        generate.assert_not_awaited()
                    finally:
                        index._store.close()

    async def test_external_ids_are_not_sent_as_evidence(self):
        trusted = settings.load_settings()
        trusted["verification"] = {"profiles": {"check": {
            "resource_policy": "operator_isolated", "max_context": 8192,
            "model": {"base_url": "http://fixture", "model": "fixture"},
            "model_config": {"max_output_tokens": 512}}}}
        prompts = []

        async def generate(model, sampling, prompt, *args):
            prompts.append(json.loads(prompt))
            return json.dumps({"candidates": [
                {"index": row["index"], "classification": "supporting",
                 "quotes": [row["text"]]} for row in prompts[-1]["candidates"]]})

        with patch.object(settings, "load_settings", return_value=trusted), \
                patch.object(verification, "_generate", side_effect=generate):
            for identifiers in (("external-a", "external-b"), ("changed-9", "changed-2")):
                rows = [{"id": 10 + i, "passage_id": identifier, "text": "A brass compass."}
                        for i, identifier in enumerate(identifiers)]
                result = await verify_result("compass", {"results": rows}, {
                    "verification": {"profile": "check", "evidence_policy": "strict"}})
                self.assertEqual([row["passage_id"] for row in result["results"]], list(identifiers))
        self.assertEqual(prompts[0], prompts[1])
        self.assertNotIn("external-", json.dumps(prompts))

    async def test_explicit_strict_failure_stops_native_search(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "notes.txt")
            source.write_text("apple evidence", encoding="utf-8")
            index = NativeIndex(str(source), {"device": "CPU", "retrieval": "hybrid"}, FixtureEngine())
            trusted = settings.load_settings()
            trusted["verification"] = {"profiles": {"check": {
                "resource_policy": "operator_isolated", "max_context": 8192,
                "model": {"base_url": "http://fixture", "model": "fixture"},
                "model_config": {"max_output_tokens": 512}}}}
            try:
                with patch.object(settings, "load_settings", return_value=trusted):
                    adapter = configured_adapter(index, {
                        **index.config, "verification": {"profile": "check", "evidence_policy": "strict"}})
                    with patch.object(verification, "_generate", AsyncMock(return_value="{}")):
                        with self.assertRaisesRegex(RuntimeError, "verification failed: malformed"):
                            await adapter.search_async("apple", 1)
                    with patch.object(verification, "_generate", AsyncMock(
                            side_effect=AssertionError("ordinary retrieval must stay independent"))):
                        self.assertTrue((await index.search_async("apple", 1))["results"])
            finally:
                index._store.close()
