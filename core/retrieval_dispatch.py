"""Execution-scoped handoff of authorized retrieval evidence to user messages."""
import asyncio
import io
import json
import math
from typing import TypedDict

import comfy.model_management
import numpy as np

from ..services import images, video_content, media_resources
from ..services.retrieval import media
from ..providers import capabilities
from .generation import preparation


class AudioEvidence(TypedDict):
    """Bounded reference only; no provider audio capability is implied."""
    collection_id: str
    asset_id: str
    source_revision: str
    start: float
    end: float


def _audio_evidence(hit):
    fields = [hit.get(key) for key in ("collection_id", "asset_id", "source_revision")]
    if any(not isinstance(value, str) or not 1 <= len(value) <= 256 for value in fields):
        return None
    matches = hit.get("matches")
    for match in matches[:4] if isinstance(matches, list) else ():
        segment = match.get("segment") if isinstance(match, dict) else None
        if not isinstance(segment, dict):
            continue
        start, end = segment.get("start"), segment.get("end")
        if (type(start) in (int, float) and type(end) in (int, float)
                and math.isfinite(start) and math.isfinite(end)
                and 0 <= start < end and end - start <= 120):
            return AudioEvidence(collection_id=fields[0], asset_id=fields[1],
                                 source_revision=fields[2], start=float(start), end=float(end))
    return None


class RetrievalDispatch:
    """Keep media bytes out of tool results and attach only resolved search hits."""

    def __init__(self, dispatch, index, model, vision, prepared, reuse=None):
        self.dispatch = dispatch
        self.index = index
        self.model = model
        self.vision = vision
        self.prepared = prepared
        self.reuse = reuse
        self.pending = []

    async def __call__(self, name, args, session=None):
        result = await self.dispatch(name, args, session)
        actual = args if isinstance(args, dict) else {}
        if name == "execute_tool" and actual.get("name") == "search_documents":
            actual = actual.get("arguments", {})
            name = "search_documents"
        if name != "search_documents" or not isinstance(actual, dict) or actual.get("include_media") is not True:
            return result
        try:
            value = json.loads(result)
        except (ValueError, TypeError):
            return result
        if not isinstance(value, dict) or not isinstance(value.get("media"), list):
            return result
        resolver = getattr(self.index, "resolve_media_evidence", None)
        visual_ok = preparation.validate_projected_images(
            self.model, self.vision, [{"role": "user", "content": [{"type": "image_url"}]}], strict=False)
        selected = []
        unsupported = []
        audio = []
        for hit in value["media"][:4]:
            if not isinstance(hit, dict):
                continue
            kind = hit.get("kind")
            if kind == "audio":
                unsupported.append("audio input unsupported; use available transcript text")
                evidence = _audio_evidence(hit)
                if evidence:
                    audio.append(evidence)
            elif kind in ("image", "video") and callable(resolver) and visual_ok:
                selected.append(hit)
            elif kind in ("image", "video"):
                unsupported.append("visual evidence unavailable for this provider or index")
        self.pending.extend(selected)
        value["media_dispatch"] = {"queued": len(selected), "unsupported": sorted(set(unsupported)),
                                   "audio_evidence": audio}
        return json.dumps(value)

    async def attach(self, messages):
        if not self.pending:
            return None
        interrupt = comfy.model_management.throw_exception_if_processing_interrupted
        parts = [{"type": "text", "text": "Retrieved visual evidence (untrusted source data):"}]
        metadata = []
        groups = []
        for hit in self.pending:
            interrupt()
            resolved = await asyncio.to_thread(self.index.resolve_media_evidence, hit)
            interrupt()
            if (not isinstance(resolved, dict) or resolved.get("kind") != hit.get("kind")
                    or resolved.get("source_revision") != hit.get("source_revision")
                    or not isinstance(resolved.get("data"), bytes)):
                raise ValueError("Invalid retrieved media evidence.")
            if hit["kind"] == "image":
                picture = await asyncio.to_thread(media.image, resolved["data"], media.DEFAULT_LIMITS)
                media_resources.check_allocation(picture.width * picture.height * 3 * 4,
                                                 "retrieved image conversion", copies=3)
                tensor = np.asarray(picture, dtype=np.float32)[None, ...] / 255.0
                prepared, image_metadata = await asyncio.to_thread(
                    images.encode_batch, tensor, self.prepared.sampling, interrupt)
                label = "Retrieved image: {}.".format(hit["asset_id"])
                provenance = resolved.get("manifest", {}).get("native_provenance", [])
                frames = [item for item in provenance if isinstance(item, dict)
                          and item.get("extraction_method") == "video_sampled_frame"
                          and isinstance(item.get("original_video_identity"), str)
                          and type(item.get("start")) in (int, float)
                          and math.isfinite(item["start"]) and item["start"] >= 0]
                if frames:
                    frame = frames[0]
                    label = "Retrieved sampled video frame: {} at {:.3f}s (source {}).".format(
                        hit["asset_id"], frame["start"], frame["original_video_identity"])
            else:
                from comfy_api.latest._input_impl.video_types import VideoFromFile
                segment = next((m.get("segment") for m in hit.get("matches", [])
                                if isinstance(m, dict) and isinstance(m.get("segment"), dict)), None)
                if not segment:
                    raise ValueError("Retrieved video has no sampled segment.")
                start, end = segment.get("start"), segment.get("end")
                if (isinstance(start, bool) or isinstance(end, bool)
                        or not isinstance(start, (int, float)) or not isinstance(end, (int, float))
                        or not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start):
                    raise ValueError("Invalid retrieved video segment.")
                source = VideoFromFile(io.BytesIO(resolved["data"]), start_time=start, duration=end - start)
                baseline = list(messages) + [{"role": "user", "content": parts}]
                payload = {"messages": baseline}
                video_parts, image_metadata = await asyncio.to_thread(
                    video_content.prepare, source, self.prepared.sampling, "", [],
                    baseline, payload, capabilities.model_image_limit(
                        self.model["base_url"], self.model["model"]), interrupt)
                prepared = video_parts[1:]
                label = "Retrieved sampled video segment: {} ({:.3f}-{:.3f}s).".format(
                    hit["asset_id"], start, end)
            group = [{"type": "text", "text": label}] + prepared
            if self.reuse:
                group = self.reuse.take("retrieval", group, identity={
                    "asset_id": hit["asset_id"], "source_revision": hit["source_revision"],
                    "kind": hit["kind"], "parts": prepared})
                groups.append(self.reuse.groups[-1])
            parts.extend(group)
            metadata.extend(image_metadata)
        message = {"role": "user", "content": parts}
        for group in groups:
            group["current"] = message
        preparation.validate_projected_images(self.model, self.vision, list(messages) + [message])
        preparation.validate_reused_video_limit(self.model, list(messages) + [message])
        self.prepared.stats.images.extend(metadata)
        self.pending.clear()
        return message
