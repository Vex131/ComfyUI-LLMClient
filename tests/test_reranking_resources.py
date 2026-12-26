import json
import tempfile
import threading
import types
import unittest
import weakref
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from services.retrieval.models import ModelProfile
from services.retrieval.runtime import ModelRuntime
from services.retrieval.settings import validate_model_overrides


class ResourceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        self.profile = ModelProfile("rank", "reranking", "qwen-reranker", path=str(self.path))

    def test_precision_estimates_and_invalid_header_fallback(self):
        header = json.dumps({"weight": {"dtype": "BF16", "shape": [10, 20],
                                         "data_offsets": [0, 400]}}).encode()
        shard = self.path / "model.safetensors"
        shard.write_bytes(len(header).to_bytes(8, "little") + header + bytes(400))
        runtime = ModelRuntime()
        self.assertEqual(runtime.estimate_model_bytes(self.profile), 800)
        self.assertEqual(runtime.estimate_model_bytes(replace(self.profile, precisions=("fp32",))), 800)
        self.assertEqual(runtime.estimate_model_bytes(replace(self.profile, precisions=("fp16",))), 400)
        shard.write_bytes(b"bad")
        self.assertEqual(runtime.estimate_model_bytes(self.profile), 6)

    def test_options_validation_and_defaults(self):
        runtime = ModelRuntime(model_overrides={"rank": {"precision": "bf16"}})
        options = runtime.execution_options(self.profile, "CPU")
        self.assertEqual((options["precision"], options["max_batch_size"],
                          options["max_batch_tokens"], options["max_input_tokens"]),
                         ("bf16", 4, 8192, 32768))
        with self.assertRaises(ValueError):
            runtime.execution_options(self.profile, "CPU", "fp32")
        for override in ({"cuda_device": "cuda"}, {"max_batch_size": True},
                         {"gpu_headroom_bytes": -1}, {"precision": "int8"}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                validate_model_overrides({"rank": override})

    def test_explicit_route_uuid_and_telemetry(self):
        runtime = ModelRuntime(allow_gpu=True, model_overrides={"rank": {
            "cuda_device": "cuda:1", "expected_gpu_uuid": "GPU-abc"}})
        cuda = types.SimpleNamespace(
            get_device_properties=lambda device: types.SimpleNamespace(name="fake", uuid="GPU-abc"),
            mem_get_info=lambda device: (123, 456), memory_allocated=lambda device: 12)
        with patch.dict("sys.modules", {"torch": types.SimpleNamespace(cuda=cuda)}):
            self.assertEqual(runtime.resolve_model_device(self.profile, "GPU"), "cuda:1")
            self.assertEqual(runtime.gpu_memory("cuda:1")["free_bytes"], 123)
            # Actual PyTorch reports bare UUIDs; nvidia-smi uses the GPU- prefix.
            cuda.get_device_properties = lambda device: types.SimpleNamespace(name="fake", uuid="abc")
            self.assertEqual(runtime.resolve_model_device(self.profile, "GPU"), "cuda:1")
            self.assertEqual(runtime.gpu_memory("cuda:1")["uuid"], "GPU-abc")
            cuda.get_device_properties = lambda device: types.SimpleNamespace(name="fake", uuid="other")
            with self.assertRaisesRegex(RuntimeError, "UUID"):
                runtime.resolve_model_device(self.profile, "GPU")
            cuda.get_device_properties = lambda device: types.SimpleNamespace(name="fake", uuid=None)
            with self.assertRaisesRegex(RuntimeError, "UUID"):
                runtime.resolve_model_device(self.profile, "GPU")

    def test_gpu_admission_prevents_loader_and_cancel_cleans_owned_entry(self):
        (self.path / "weights").write_bytes(b"abc")
        runtime = ModelRuntime(allow_gpu=True, residency="resident",
                               model_overrides={"rank": {"cuda_device": "cuda:1"}})
        other = replace(self.profile, id="other", backend="cross-encoder")
        with runtime.lease(("other",), other, "CPU", lambda *_: object()):
            pass
        loader = unittest.mock.Mock(return_value=object())
        with patch.object(runtime, "gpu_memory", return_value={"free_bytes": 1}):
            with self.assertRaisesRegex(RuntimeError, "Insufficient GPU memory"):
                with runtime.lease(("rank",), self.profile, "GPU", loader):
                    pass
        loader.assert_not_called()
        cancel = threading.Event()
        def cancelling_loader(*_):
            cancel.set()
            return object()
        cuda = types.SimpleNamespace(device=lambda _: nullcontext(), empty_cache=lambda: None)
        with patch.object(runtime, "gpu_memory", return_value={"free_bytes": 4 * 1024**3}), \
                patch.dict("sys.modules", {"torch": types.SimpleNamespace(cuda=cuda)}):
            with self.assertRaisesRegex(RuntimeError, "cancelled"):
                with runtime.lease(("rank",), self.profile, "GPU", cancelling_loader, cancel):
                    pass
        self.assertEqual(runtime.stats()["resident"], 1)
        self.assertEqual(runtime.stats()["models"][0]["model"], "other")

    def test_generic_gpu_uses_existing_resolution_and_estimate(self):
        (self.path / "weights").write_bytes(b"abc")
        profile = replace(self.profile, backend="cross-encoder")
        runtime = ModelRuntime(allow_gpu=True)
        with patch("services.retrieval.runtime.resolve_device", return_value="mps"):
            self.assertEqual(runtime.resolve_model_device(profile, "GPU"), "mps")
            with runtime.lease(("rank",), profile, "GPU", lambda *_: object()):
                self.assertEqual(runtime.stats()["estimated_bytes"], 6)

    def test_model_released_before_cache_cleanup_on_cancel_or_on_demand(self):
        class Backend:
            pass

        for outcome in ("on_demand", "cancel_after_load", "cancel_after_use"):
            with self.subTest(outcome=outcome):
                runtime = ModelRuntime(
                    allow_gpu=True,
                    residency="on_demand" if outcome == "on_demand" else "resident")
                other = replace(self.profile, id="other", backend="cross-encoder")
                with runtime.lease(("other",), other, "CPU", lambda *_: object()):
                    pass
                other_resident = outcome != "on_demand"
                cancel = threading.Event()
                references = []

                def loader(*_):
                    backend = Backend()
                    references.append(weakref.ref(backend))
                    if outcome == "cancel_after_load":
                        cancel.set()
                    return backend

                def empty_cache():
                    # Inspect at cleanup time, not after the lease frame unwinds.
                    self.assertIsNone(references[-1]())

                cuda = types.SimpleNamespace(
                    device=lambda route: nullcontext(),
                    empty_cache=unittest.mock.Mock(side_effect=empty_cache))
                clear_workspaces = unittest.mock.Mock()
                torch = types.SimpleNamespace(
                    cuda=cuda,
                    _C=types.SimpleNamespace(_cuda_clearCublasWorkspaces=clear_workspaces))
                with patch.dict("sys.modules", {"torch": torch}), \
                        patch.object(runtime, "resolve_model_device", return_value="cuda:1"), \
                        patch.object(runtime, "gpu_memory", return_value={"free_bytes": 4 * 1024**3}), \
                        patch.object(runtime, "estimate_model_bytes", return_value=1):
                    def use():
                        with runtime.lease(("rank",), self.profile, "GPU", loader, cancel) as backend:
                            try:
                                if outcome == "cancel_after_use":
                                    cancel.set()
                                    raise RuntimeError("Retrieval operation cancelled.")
                            finally:
                                del backend

                    if outcome.startswith("cancel"):
                        with self.assertRaisesRegex(RuntimeError, "cancelled"):
                            use()
                    else:
                        use()
                    cuda.empty_cache.assert_called_once()
                    clear_workspaces.assert_not_called()
                    self.assertIsNone(references[-1]())
                    stats = runtime.stats()
                    self.assertEqual(stats["active"], 0)
                    self.assertEqual(stats["admission_waiting"]["GPU"], 0)
                    self.assertEqual(stats["resident"], int(other_resident))
                    if other_resident:
                        self.assertEqual(stats["models"][0]["model"], "other")
                    # A cancelled load/use must release admission for subsequent work.
                    cancel.clear()
                    with runtime.lease(("retry",), self.profile, "GPU", lambda *_: Backend(), cancel) as backend:
                        del backend


if __name__ == "__main__":
    unittest.main()
