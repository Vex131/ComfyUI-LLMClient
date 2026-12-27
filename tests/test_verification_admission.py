"""Offline tests for process-wide resource admission."""
import asyncio
import threading
import unittest
from unittest.mock import AsyncMock, patch

from services.retrieval import verification as v
from services.retrieval import verification_admission as admission
from tests.test_retrieval_verification import CONFIG, PROFILE


class AdmissionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        with admission._lock:
            admission._resources.clear()
        self.settings = patch.object(v.settings, "load_settings", return_value={
            "verification": {"profiles": {"judge": PROFILE, "alias": PROFILE},
                             "admission": {"concurrency": 1, "max_waiters": 0, "wait_seconds": 0}}})
        self.settings.start()
        self.addCleanup(self.settings.stop)

    async def test_aliases_share_across_threads_and_quarantine(self):
        started = threading.Event()
        release = threading.Event()
        async def slow(*args):
            started.set()
            while not release.is_set():
                await asyncio.sleep(.01)
            return '{"candidates":[{"index":0,"classification":"supporting","quotes":["x"]}]}'

        def worker():
            asyncio.run(v.verify("q", ["x"], CONFIG))

        with patch.object(v, "_generate", side_effect=slow):
            thread = threading.Thread(target=worker)
            thread.start()
            try:
                self.assertTrue(await asyncio.to_thread(started.wait, 2))
                result = await v.verify("q", ["x"], {"profile": "alias"})
                self.assertEqual(result["status"], "busy")
                self.assertEqual(result["error_code"], "queue_full")
            finally:
                release.set()
                await asyncio.to_thread(thread.join, 2)
            self.assertFalse(thread.is_alive())

        with patch.object(v, "_generate", AsyncMock(side_effect=ConnectionError("private"))):
            failed = await v.verify("q", ["x"], CONFIG)
            self.assertEqual((failed["status"], failed["error_code"], failed["remote_state"]),
                             ("failed", "provider_failure", "uncertain"))
        with patch.object(v, "_generate", AsyncMock()) as generate:
            self.assertEqual((await v.verify("q", ["x"], {"profile": "alias"}))["status"], "unavailable")
            generate.assert_not_awaited()

    async def test_waiter_cancel_and_policy_bounds(self):
        lease = await admission.acquire("resource", {}, None)
        event = asyncio.Event()
        waiter = asyncio.create_task(admission.acquire("resource", {}, event))
        await asyncio.sleep(.01)
        event.set()
        with self.assertRaises(asyncio.CancelledError):
            await waiter
        lease.release()
        self.assertEqual(admission._resources["resource"]["waiting"], 0)
        for policy in ({"concurrency": 9}, {"max_waiters": 65}, {"wait_seconds": 61}):
            with self.assertRaises(ValueError):
                admission.policy(policy)

    async def test_pre_cancel_and_cancel_immediately_after_admission(self):
        cancel = asyncio.Event()
        cancel.set()
        with patch.object(v, "_generate", AsyncMock()) as generate:
            with self.assertRaises(asyncio.CancelledError):
                await v.verify("q", ["x"], CONFIG, cancel=cancel)
            generate.assert_not_awaited()
        cancel.clear()
        real_acquire = admission.acquire
        async def acquire_then_cancel(*args):
            lease = await real_acquire(*args)
            cancel.set()
            return lease
        with patch.object(admission, "acquire", side_effect=acquire_then_cancel), \
                patch.object(v, "_generate", AsyncMock()) as generate:
            with self.assertRaises(asyncio.CancelledError):
                await v.verify("q", ["x"], CONFIG, cancel=cancel)
            generate.assert_not_awaited()
        state = admission._resources[v._provider_resource(PROFILE["model"])]
        self.assertEqual(state["active"], 0)
        self.assertFalse(state["quarantined"])

    async def test_queued_bound_and_expiry(self):
        lease = await admission.acquire("resource", {}, None)
        policy = {"concurrency": 1, "max_waiters": 1, "wait_seconds": .08}
        waiter = asyncio.create_task(admission.acquire("resource", policy, None))
        await asyncio.sleep(.01)
        self.assertEqual(await admission.acquire("resource", policy, None), "queue_full")
        self.assertEqual(await waiter, "wait_expired")
        self.assertEqual(admission._resources["resource"]["waiting"], 0)
        lease.release()

    async def test_task_cancel_pending_after_admission_never_starts_provider(self):
        real_acquire = admission.acquire
        async def acquire_then_cancel(*args):
            lease = await real_acquire(*args)
            asyncio.current_task().cancel()
            return lease
        with patch.object(admission, "acquire", side_effect=acquire_then_cancel), \
                patch.object(v, "_generate", AsyncMock()) as generate:
            task = asyncio.create_task(v.verify("q", ["x"], CONFIG))
            with self.assertRaises(asyncio.CancelledError):
                await task
            generate.assert_not_awaited()
        state = admission._resources[v._provider_resource(PROFILE["model"])]
        self.assertEqual(state["active"], 0)
        self.assertFalse(state["quarantined"])

    async def test_timeout_quarantines(self):
        async def slow(*args):
            await asyncio.Event().wait()
        with patch.object(v, "_generate", side_effect=slow) as generate:
            timeout = await v.verify("q", ["x"], {**CONFIG, "model_config": {"timeout_seconds": .01}})
            self.assertEqual((timeout["status"], timeout["resource_state"], timeout["remote_state"]),
                             ("timeout", "quarantined", "uncertain"))
            unavailable = await v.verify("q", ["x"], CONFIG)
            self.assertEqual((unavailable["status"], unavailable["error_code"]),
                             ("unavailable", "resource_quarantined"))
            self.assertEqual(generate.await_count, 1)
    async def test_task_cancellation_quarantines(self):
        started = asyncio.Event()
        async def active(*args):
            started.set()
            await asyncio.Event().wait()
        with patch.object(v, "_generate", side_effect=active):
            task = asyncio.create_task(v.verify("q", ["x"], CONFIG))
            await started.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual((await v.verify("q", ["x"], CONFIG))["status"], "unavailable")

    async def test_malformed_releases_resource(self):
        response = '{"candidates":[{"index":0,"classification":"supporting","quotes":["x"]}]}'
        with patch.object(v, "_generate", AsyncMock(side_effect=["invalid", "invalid", response])) as generate:
            self.assertEqual((await v.verify("q", ["x"], CONFIG))["status"], "malformed")
            self.assertEqual(generate.await_count, 2)
            self.assertEqual((await v.verify("q", ["x"], CONFIG))["status"], "ok")
            self.assertEqual(generate.await_count, 3)
