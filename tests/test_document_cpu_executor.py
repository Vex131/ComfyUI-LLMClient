import asyncio
import gc
import importlib.util
import subprocess
import sys
import threading
import tempfile
import unittest
import weakref
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

from services import documents as rag
from tools.features.documents import _documents


class CpuExecutorTests(unittest.TestCase):
    def test_concurrent_operations_serialize_and_exception_releases_slot(self):
        started = threading.Event()
        release = threading.Event()
        order = []
        def first():
            order.append("first-start")
            started.set()
            release.wait(5)
            order.append("first-end")
        def second():
            order.append("second")
            raise ValueError("worker error")
        async def exercise():
            one = asyncio.create_task(rag.run_cpu_task(first))
            try:
                self.assertTrue(await asyncio.to_thread(started.wait, 5))
                two = asyncio.create_task(rag.run_cpu_task(second))
                await asyncio.sleep(0)
                self.assertEqual(order, ["first-start"])
            finally:
                release.set()
            await one
            with self.assertRaisesRegex(ValueError, "worker error"):
                await two
            self.assertEqual(await rag.run_cpu_task(lambda: "retry"), "retry")
        asyncio.run(exercise())
        self.assertEqual(order, ["first-start", "first-end", "second"])

    def test_running_cancellation_does_not_free_worker_or_break_next_loop(self):
        started = threading.Event()
        release = threading.Event()
        finished = threading.Event()
        def running():
            started.set()
            release.wait(5)
            finished.set()
        async def cancel_running():
            task = asyncio.create_task(rag.run_cpu_task(running))
            self.assertTrue(await asyncio.to_thread(started.wait, 5))
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        try:
            asyncio.run(cancel_running())
            self.assertFalse(finished.is_set())
        finally:
            release.set()
        self.assertEqual(asyncio.run(rag.run_cpu_task(lambda: "next loop")), "next loop")
        self.assertTrue(finished.is_set())

    def test_executor_initialization_failure_can_retry(self):
        state = SimpleNamespace(lock=threading.Lock())
        with patch.object(rag, "_cpu_state", state):
            with patch.object(rag.concurrent.futures, "ThreadPoolExecutor", side_effect=RuntimeError("init")):
                with self.assertRaisesRegex(RuntimeError, "init"):
                    asyncio.run(rag.run_cpu_task(lambda: None))
            self.assertEqual(asyncio.run(rag.run_cpu_task(lambda: 42)), 42)
            state.executor.shutdown()

    def test_index_construction_runs_on_cpu_worker(self):
        threads = []
        class Model:
            def encode(self, texts, **kwargs):
                threads.append(threading.get_ident())
                return [[1.0] for _ in texts]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "synthetic.txt")
            path.write_text("synthetic", encoding="utf-8")
            index = asyncio.run(rag.run_cpu_task(rag.DocumentIndex, str(path), "", Model(), "CPU"))
            asyncio.run(index.search_async("synthetic"))
        self.assertEqual(len(threads), 2)
        self.assertEqual(threads[0], threads[1])
        self.assertNotEqual(threads[0], threading.get_ident())

    def test_failed_model_initialization_releases_worker_for_retry(self):
        class GoodModel:
            max_seq_length = 256
            def tokenizer(self, texts, **kwargs):
                return {"input_ids": [[1] for _ in texts]}
            def encode(self, texts, **kwargs):
                return [[1.0] for _ in texts]
        calls = []
        def construct(*args, **kwargs):
            calls.append(threading.get_ident())
            if len(calls) == 1:
                raise RuntimeError("model initialization failed")
            return GoodModel()
        management = SimpleNamespace()
        modules = {"sentence_transformers": SimpleNamespace(SentenceTransformer=construct),
                   "comfy": SimpleNamespace(model_management=management),
                   "comfy.model_management": management}
        with tempfile.TemporaryDirectory() as directory:
            from tests.test_rag import model_fixture
            model_fixture(directory)
            path = Path(directory, "synthetic.txt")
            path.write_text("synthetic", encoding="utf-8")
            with patch.dict(sys.modules, modules):
                with self.assertRaisesRegex(RuntimeError, "model initialization failed"):
                    asyncio.run(rag.run_cpu_task(rag.DocumentIndex, str(path), directory, None, "CPU"))
                index = asyncio.run(rag.run_cpu_task(rag.DocumentIndex, str(path), directory, None, "CPU"))
            self.assertEqual(len(index.chunks), 1)
        self.assertEqual(calls[0], calls[1])

    def test_gpu_tool_does_not_use_cpu_worker(self):
        class Index:
            device = "GPU"
            def search(self, query, top_k):
                return query, top_k
        registry = SimpleNamespace(context=SimpleNamespace(index=Index(), document_top_k=2))
        with patch.object(rag, "run_cpu_task", side_effect=AssertionError("CPU worker used")):
            self.assertEqual(asyncio.run(_documents(registry, {"query": "x"}, None)), ("x", 2))

    def test_document_tool_dispatches_cpu_to_shared_worker(self):
        class Index:
            device = "CPU"
            async def search_async(self, query, top_k):
                return (query, top_k)
        registry = SimpleNamespace(context=SimpleNamespace(index=Index(), document_top_k=3))
        self.assertEqual(asyncio.run(_documents(registry, {"query": "apple"}, None)), ("apple", 3))

    def test_worker_shuts_down_at_interpreter_exit(self):
        code = ("import asyncio; from services import documents as rag; "
                "asyncio.run(rag.run_cpu_task(lambda: 1))")
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))

    def test_reuses_worker_across_event_loops_and_import_names(self):
        spec = importlib.util.spec_from_file_location("other_document_import",
                                                   Path(rag.__file__))
        other = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(other)
        first = asyncio.run(rag.run_cpu_task(threading.get_ident))
        second = asyncio.run(other.run_cpu_task(threading.get_ident))
        self.assertEqual(first, second)
        self.assertIs(rag._cpu_state, other._cpu_state)

    def test_bounded_queue_and_cancelled_queued_work(self):
        started = threading.Event()
        release = threading.Event()
        called = threading.Event()
        def block():
            started.set()
            release.wait(5)
        async def exercise():
            running = asyncio.create_task(rag.run_cpu_task(block))
            try:
                self.assertTrue(await asyncio.to_thread(started.wait, 5))
                queued = asyncio.create_task(rag.run_cpu_task(called.set))
                await asyncio.sleep(0)
                queued.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await queued
                with patch.object(rag._cpu_state, "slots", threading.BoundedSemaphore(0)):
                    with self.assertRaisesRegex(RuntimeError, "Too many queued"):
                        await rag.run_cpu_task(lambda: None)
            finally:
                release.set()
                await running
            self.assertFalse(called.is_set())
        asyncio.run(exercise())

    def test_actual_queue_capacity_and_recovery(self):
        started = threading.Event()
        release = threading.Event()
        def block():
            started.set()
            release.wait(5)
        async def exercise():
            running = asyncio.create_task(rag.run_cpu_task(block))
            queued = []
            try:
                self.assertTrue(await asyncio.to_thread(started.wait, 5))
                queued = [asyncio.create_task(rag.run_cpu_task(lambda: None)) for _ in range(15)]
                await asyncio.sleep(0)
                with self.assertRaisesRegex(RuntimeError, "Too many queued"):
                    await rag.run_cpu_task(lambda: None)
                for task in queued:
                    task.cancel()
                await asyncio.gather(*queued, return_exceptions=True)
            finally:
                release.set()
                await running
            self.assertEqual(await rag.run_cpu_task(lambda: "recovered"), "recovered")
        asyncio.run(exercise())

    def test_repeated_cancel_does_not_grow_physical_queue(self):
        started = threading.Event()
        release = threading.Event()
        invoked = []
        def block():
            started.set()
            release.wait(5)
        async def exercise():
            running = asyncio.create_task(rag.run_cpu_task(block))
            try:
                self.assertTrue(await asyncio.to_thread(started.wait, 5))
                running.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await running
                for i in range(15):
                    task = asyncio.create_task(rag.run_cpu_task(invoked.append, i))
                    await asyncio.sleep(0)
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task
                for _ in range(40):
                    with self.assertRaisesRegex(RuntimeError, "Too many queued"):
                        await rag.run_cpu_task(invoked.append, "overflow")
                self.assertEqual(rag._cpu_state.executor._work_queue.qsize(), 15)
                self.assertEqual(invoked, [])
            finally:
                release.set()
            # This direct sentinel runs only after the admitted work has drained.
            sentinel = rag._cpu_state.executor.submit(lambda: None)
            await asyncio.wrap_future(sentinel)
            self.assertEqual(invoked, [])
            self.assertEqual(await rag.run_cpu_task(lambda: "recovered"), "recovered")
        asyncio.run(exercise())

    def test_cancelled_running_failure_does_not_retain_closed_loop(self):
        started = threading.Event()
        release = threading.Event()
        def fail_later():
            started.set()
            release.wait(5)
            raise RuntimeError("abandoned failure")
        async def exercise():
            loop_ref = weakref.ref(asyncio.get_running_loop())
            task = asyncio.create_task(rag.run_cpu_task(fail_later))
            self.assertTrue(await asyncio.to_thread(started.wait, 5))
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            return loop_ref
        try:
            loop_ref = asyncio.run(exercise())
            gc.collect()
            self.assertIsNone(loop_ref())
        finally:
            release.set()
        # Wait until the failed source future's completion callback has run.
        rag._cpu_state.executor.submit(lambda: None).result(timeout=5)
        self.assertEqual(asyncio.run(rag.run_cpu_task(lambda: "usable")), "usable")
