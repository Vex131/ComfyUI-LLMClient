"""Opt-in local-only synthetic multimedia qualification. No provider calls."""
import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import wave
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
VISUAL = "google/siglip-base-patch16-224"
AUDIO = "laion/clap-htsat-unfused"
DOCUMENT = "sentence-transformers/all-MiniLM-L6-v2"
GPU_UUID = "GPU-0e1fc2bd-a9a4-670b-b102-3971a4e89f53"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize-live", action="store_true", required=True)
    parser.add_argument("--resources-confirmed", action="store_true", required=True)
    parser.add_argument("--port", type=int, choices=[8189], required=True)
    parser.add_argument("--device", choices=["CPU", "GPU"], default="CPU")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--comfy-root", type=Path, default=Path.home() / "ComfyUI")
    parser.add_argument("--native-configurations-only", action="store_true",
                        help="Run the native configuration matrix without the embedding comparison")
    return parser.parse_args(argv)


def initialize(args):
    # All of these must precede Comfy/retrieval/torch imports.
    os.environ["CUDA_VISIBLE_DEVICES"] = GPU_UUID if args.device == "GPU" else ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(args.comfy_root))
    sys.path.insert(0, str(ROOT))
    gpu = None
    if args.device == "GPU":
        result = subprocess.run(
            ["nvidia-smi", "-i", GPU_UUID, "--query-gpu=uuid,name",
             "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
        rows = [line.strip().split(",", 1) for line in result.stdout.splitlines() if line.strip()]
        if len(rows) != 1 or rows[0][0].strip() != GPU_UUID or "3060" not in rows[0][1]:
            raise RuntimeError("Authorized GPU identity not confirmed")
        gpu = {"uuid": rows[0][0].strip(), "name": rows[0][1].strip()}
    sys.argv = [sys.argv[0], "--port", str(args.port)]
    from comfy.cli_args import args as comfy_args
    comfy_args.port = args.port
    return gpu


def fixtures(root):
    from PIL import Image
    from tests.video_fixtures import video_bytes
    for name, color in (("red.png", "red"), ("blue.png", "blue")):
        Image.new("RGB", (64, 64), color).save(root / name)
    (root / "pattern.mkv").write_bytes(video_bytes(pattern=True))
    (root / "gray.mkv").write_bytes(video_bytes(static=True))
    rng = random.Random(1729)
    for name in ("tone.wav", "noise.wav"):
        values = (int(10000 * math.sin(2 * math.pi * 440 * i / 48000))
                  if name == "tone.wav" else rng.randint(-10000, 10000) for i in range(48000))
        with wave.open(str(root / name), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(48000)
            output.writeframes(b"".join(struct.pack("<h", v) for v in values))


def embedding_summary(text, media):
    if text["identity"] != media["identity"] or text["dimensions"] != media["dimensions"]:
        raise ValueError("Embedding identity or dimension mismatch")
    vectors = text["vectors"] + media["vectors"]
    for row in vectors:
        if (len(row) != text["dimensions"] or any(not math.isfinite(v) for v in row)
                or abs(sum(v * v for v in row) - 1) > 1e-4):
            raise ValueError("Invalid normalized embedding")
    scores = [[sum(a * b for a, b in zip(t, m)) for m in media["vectors"]]
              for t in text["vectors"]]
    return {"identity": text["identity"], "dimensions": text["dimensions"],
            "text_device": text["device"], "media_device": media["device"],
            "cosines": scores, "semantic_result": "observed, not asserted"}


def validate_device(result, requested):
    actual = result["text_device"]
    if result["media_device"] != actual or (requested == "CPU" and actual != "cpu"):
        raise ValueError("Unexpected embedding device")
    if requested == "GPU":
        if not actual.startswith("cuda"):
            raise ValueError("GPU inference did not use CUDA")
        import torch
        from services.retrieval.runtime import canonical_gpu_uuid
        props = torch.cuda.get_device_properties(actual)
        if canonical_gpu_uuid(getattr(props, "uuid", None)) != canonical_gpu_uuid(GPU_UUID):
            raise ValueError("CUDA device UUID differs from authorized GPU")


def qualify_native_configurations(args, report, root, runtime, registry):
    """Exercise real native adapters and the agent's search tool, without generation."""
    from services.retrieval import native_media
    from services.retrieval.models import cached_model_identity
    from services.retrieval.native import NativeIndex
    from tools import ToolContext, ToolRegistry

    (root / "notes.txt").write_text(
        "A red signal marker is documented beside a quiet laboratory.", encoding="utf-8")
    installed = {}
    for model in (DOCUMENT, VISUAL, AUDIO):
        try:
            installed[model] = registry.lookup(model)
        except ValueError:
            pass
    report["native_configurations"] = {}
    cases = (
        ("document_only", ["document"], (DOCUMENT,)),
        ("images_only", ["image"], (VISUAL,)),
        ("videos_only", ["video"], (VISUAL,)),
        ("images_and_videos", ["image", "video"], (VISUAL,)),
        ("audio_only", ["audio"], (AUDIO,)),
        ("mixed_configured", ["document", "image", "video", "audio"], (DOCUMENT, VISUAL, AUDIO)),
        ("mixed_unconfigured", None, (DOCUMENT,)),
    )
    descriptor = {"file_path": str(root)}
    for name, modalities, required in cases:
        missing = [model for model in required if model not in installed]
        if missing:
            report["native_configurations"][name] = {"status": "UNQUALIFIED", "missing_models": missing}
            continue
        config = {"device": "CPU", "retrieval": "semantic", "media_limit": 6,
                  "embedding_model_path": installed[DOCUMENT].path if DOCUMENT in installed else "",
                  "visual_model": VISUAL, "audio_model": AUDIO,
                  "visual_execution": {"device": args.device},
                  "audio_execution": {"device": args.device}}
        if modalities is not None:
            config["native_modalities"] = modalities
        document_path, routed = native_media.split_file_sources(descriptor, config)
        actual = set(modalities or ["document"])
        if bool(document_path) != ("document" in actual):
            raise ValueError("Incorrect document routing in " + name)
        has_media = bool(actual & {"image", "video", "audio"})
        if bool(routed.get("media_sources")) != has_media:
            raise ValueError("Incorrect media routing in " + name)
        if has_media:
            admitted = native_media._descriptor_sources(routed["media_sources"], routed.get("native_modalities"))
            names = {path.name for path, _ in admitted}
            expected = ({"red.png", "blue.png"} if "image" in actual else set())
            expected |= ({"pattern.mkv", "gray.mkv"} if "video" in actual else set())
            expected |= ({"tone.wav", "noise.wav"} if "audio" in actual else set())
            if names != expected:
                raise ValueError("Incorrect media admission in " + name)
            # Media-only configurations need no document encoder.
            if "document" not in actual:
                routed["retrieval"] = "lexical"
            index = native_media.NativeMediaIndex(document_path, routed)
        else:
            index = NativeIndex(document_path, routed)
            names = set()
        try:
            case = {"status": "OBSERVED", "modalities": sorted(actual),
                    "routed_documents": bool(document_path), "routed_media_names": sorted(names),
                    "model_revisions": {m: cached_model_identity(installed[m].path) for m in required},
                    "searches": {}}
            if "document" in actual:
                result = (index.search_structured("red signal marker", top_k=5, intent="text")
                          if has_media else index.search_structured("red signal marker", top_k=5))
                if not result["results"]:
                    raise ValueError("Document search returned no results in " + name)
                case["searches"]["document"] = {
                    "strategy": result["strategy"], "result_count": len(result["results"]),
                    "first_text": result["results"][0].get("text"),
                    "first_citation": {k: result["results"][0][k] for k in
                                       ("document_id", "document_revision", "passage_id", "page")
                                       if k in result["results"][0]}}
            for intent, query in (("image", "a red image"), ("video", "colored shapes"),
                                  ("audio", "a pure electronic tone")):
                if intent not in actual:
                    continue
                result = index.search_structured(query, top_k=6, intent=intent)
                if not result["media"] or not result.get("evidence"):
                    raise ValueError("Native " + intent + " evidence missing in " + name)
                case["searches"][intent] = {
                    "media": [{k: hit[k] for k in ("asset_id", "source_revision", "kind", "matches",
                                                   "native_provenance", "original_segments") if k in hit}
                              for hit in result["media"]],
                    "evidence": result["evidence"], "coverage": result.get("coverage")}
            if name == "mixed_configured":
                tool = ToolRegistry(ToolContext(index=index, document_top_k=5))
                response = json.loads(asyncio.run(tool.dispatch(
                    "search_documents", {"query": "red image", "include_media": True})))
                if not response.get("media") or not response.get("evidence"):
                    raise ValueError("Agent search_documents did not return native media evidence")
                case["agent_tool"] = {"entry_point": "ToolRegistry.dispatch/search_documents",
                                      "media_count": len(response["media"]),
                                      "evidence": response["evidence"],
                                      "generation_provider_called": False}
            case["runtime"] = runtime.stats()
            report["native_configurations"][name] = case
        finally:
            index._connection_owner.close()


def qualify(args, report):
    from services.retrieval import media, native_media
    from services.retrieval.models import DEFAULT_REGISTRY
    from services.retrieval.multimodal import MediaEmbeddingEngine
    from services.retrieval.runtime import SHARED_RUNTIME

    DEFAULT_REGISTRY.refresh()
    installed = {}
    for model in (VISUAL, AUDIO):
        try:
            installed[model] = DEFAULT_REGISTRY.lookup(model)
        except ValueError:
            report["models"][model] = {"status": "UNQUALIFIED", "reason": "model not installed"}
    # This is a fresh qualification process: every lease is ours, but admission,
    # memory budgets and physical routes must still come from operator policy.
    runtime = SHARED_RUNTIME
    engine = MediaEmbeddingEngine(registry=DEFAULT_REGISTRY, runtime=runtime)
    report["runtime_before"] = runtime.stats()
    index = None
    try:
        with tempfile.TemporaryDirectory(prefix="multimedia-qualification-") as directory:
            root = Path(directory)
            fixtures(root)
            if getattr(args, "native_configurations_only", False):
                qualify_native_configurations(args, report, root, runtime, DEFAULT_REGISTRY)
                return
            if VISUAL in installed:
                images = [media.image((root / n).read_bytes(), media.DEFAULT_LIMITS)
                          for n in ("red.png", "blue.png")]
                text = engine.embed(VISUAL, "text", ["a red image", "a blue image"], device=args.device)
                embedded = engine.embed(VISUAL, "image", images, device=args.device)
                report["models"][VISUAL] = embedding_summary(text, embedded)
                validate_device(report["models"][VISUAL], args.device)
            if AUDIO in installed:
                samples = [media.audio((root / n).read_bytes(), media.DEFAULT_LIMITS)[0]
                           for n in ("tone.wav", "noise.wav")]
                text = engine.embed(AUDIO, "text", ["a pure electronic tone", "white noise"], device=args.device)
                embedded = engine.embed(AUDIO, "audio", samples, device=args.device)
                report["models"][AUDIO] = embedding_summary(text, embedded)
                validate_device(report["models"][AUDIO], args.device)
            report["runtime_after_embeddings"] = runtime.stats()
            if len(installed) == 2:
                names = ("red.png", "blue.png", "pattern.mkv", "gray.mkv", "tone.wav", "noise.wav")
                descriptor = {"source_path": str(root), "annotation": "",
                              "source_names": {str(root / n): n for n in names}}
                config = {"device": args.device, "retrieval": "lexical",
                          "native_modalities": ["image", "video", "audio"],
                          "visual_model": VISUAL, "audio_model": AUDIO,
                          "visual_execution": {"device": args.device},
                          "audio_execution": {"device": args.device},
                          "media_limit": 6, "media_sources": descriptor}
                # Inject only this process's isolated runtime into the native adapter.
                original = native_media.embedding_engine
                native_media.embedding_engine = lambda: SimpleNamespace(registry=DEFAULT_REGISTRY, runtime=runtime)
                try:
                    index = native_media.NativeMediaIndex(None, config)
                finally:
                    native_media.embedding_engine = original
                report["retrieval"] = {}
                for intent, query in (("image", "a red image"), ("video", "colored shapes"),
                                      ("audio", "a pure electronic tone")):
                    result = index.search_structured(query, top_k=6, intent=intent)
                    found = {p.get("name") for hit in result["media"]
                             for p in hit.get("native_provenance", [])}
                    expected = {"image": {"red.png", "blue.png"},
                                "video": {"pattern.mkv", "gray.mkv"},
                                "audio": {"tone.wav", "noise.wav"}}[intent]
                    if not expected <= found:
                        raise ValueError("Retrieval did not return both synthetic " + intent + " sources")
                    if intent in ("video", "audio") and any(
                            not any(m.get("timestamp") is not None and
                                    (intent != "audio" or m.get("segment") is not None)
                                    for m in hit.get("matches", []))
                            for hit in result["media"]):
                        raise ValueError("Temporal retrieval omitted timestamp or audio segment")
                    report["retrieval"][intent] = {
                        "media": [{k: hit[k] for k in ("asset_id", "source_revision", "kind", "matches", "native_provenance",
                                                       "original_segments") if k in hit}
                                  for hit in result["media"]],
                        "evidence": result.get("evidence", []),
                        "coverage": result.get("coverage")}
                report["runtime_after_retrieval"] = runtime.stats()
            else:
                report["retrieval"] = {"status": "UNQUALIFIED", "reason": "both models required"}
            if index is not None:
                index._connection_owner.close()
                index = None
            qualify_native_configurations(args, report, root, runtime, DEFAULT_REGISTRY)
    finally:
        try:
            if index is not None:
                index._connection_owner.close()
        finally:
            report["runtime_release"] = runtime.release()
            report["runtime_final"] = runtime.stats()
            if report["runtime_release"]["busy"] or report["runtime_final"]["resident"] or report["runtime_final"]["active"]:
                raise RuntimeError("Qualification runtime cleanup did not reach idle")


def main(argv=None):
    args = parse_args(argv)
    # Exclusive creation reserves the target before any model or GPU access.
    with args.output.open("x", encoding="utf-8") as output:
        report = {"status": "UNQUALIFIED", "requested_device": args.device, "models": {},
                  "network_policy": "local files only; offline mode", "port": args.port}
        try:
            report["physical_gpu"] = initialize(args)
            qualify(args, report)
            matrix = report.get("native_configurations", {})
            matrix_ok = len(matrix) == 7 and all(v.get("status") == "OBSERVED" for v in matrix.values())
            embeddings_ok = (args.native_configurations_only or
                             (len(report["models"]) == 2 and
                              all("cosines" in v for v in report["models"].values())))
            report["status"] = ("OBSERVED" if matrix_ok and embeddings_ok
                                else "UNQUALIFIED")
        except Exception as exc:
            report["error"] = type(exc).__name__ + ": " + str(exc)
            raise
        finally:
            json.dump(report, output, indent=2, allow_nan=False)
            output.write("\n")
    return 0 if report["status"] == "OBSERVED" else 1


if __name__ == "__main__":
    sys.exit(main())
