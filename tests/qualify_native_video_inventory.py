"""Read-only, sanitized Phase 4 provider inventory. Never submits inference.

Reads the existing host provider inventory and credential resolver. Only safe
metadata GETs are issued; router models are never loaded for inspection.
"""

import asyncio
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
HOST = Path(os.environ.get("COMFYUI_ROOT", str(Path.home() / "ComfyUI")))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HOST))

import aiohttp
from providers import client
from providers.adapters.llamacpp import _router_states


# Do not retain paths, arbitrary configuration, devices, or server error bodies.
SAFE_FIELDS = {
    "service", "version", "build", "build_info", "commit", "revision",
    "app_version", "terminal_version", "engine_version", "engine_build",
    "git_commit", "build_commit", "build_number", "engine",
    "model", "model_alias", "max_context", "images", "videos",
    "input_modalities", "output_modalities", "modalities", "multimodal",
    "video", "enabled", "available", "supported", "profile", "profiles",
    "video_profiles", "video_profile", "video_enabled", "encoder_profile",
    "engine_profile", "encoder", "vision_encoder", "vision_encoder_version",
    "video_capabilities", "video_limits", "input_formats", "mime_types",
    "containers", "codecs", "max_bytes", "max_pixels", "max_decoded_frames",
    "fps", "max_frames", "max_side", "max_resolution", "max_duration",
    "max_source_bytes", "max_encoded_bytes", "max_videos", "max_images",
    "max_visual_tokens", "max_visual_rows", "video_fps", "video_max_frames",
    "video_max_side", "video_tokens", "video_total_tokens", "video_min_tokens",
    "capabilities", "vision", "slot_n_ctx", "total_n_ctx",
}


def sanitized(value):
    if isinstance(value, dict):
        return {key: sanitized(item) for key, item in value.items()
                if key in SAFE_FIELDS and not (
                    isinstance(item, str) and ("/" in item or "\\" in item))}
    if isinstance(value, list):
        return [sanitized(item) for item in value[:64]
                if isinstance(item, (dict, bool, int, float))
                or isinstance(item, str) and "/" not in item and "\\" not in item]
    if isinstance(value, str):
        return value[:256]
    return value if value is None or type(value) in (bool, int, float) else None


async def inspect():
    inventory = json.loads((HOST / "user/llmclient/providers.json").read_text(encoding="utf-8"))
    report = {
        "investigated_at": datetime.now(timezone.utc).isoformat(),
        "scope": "read-only configured inventory and safe metadata GETs; no inference",
        "python": sys.version.split()[0],
        "dependencies": {name: importlib.metadata.version(name)
                         for name in ("av", "aiohttp", "numpy", "Pillow", "torch",
                                      "comfyui-frontend-package")},
        "providers": [],
    }
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=8)) as session:
        for base, cached in inventory.items():
            record = {
                "endpoint_identity_sha256": hashlib.sha256(
                    client.normalize_root(base).encode()).hexdigest(),
                "cached_profile": cached.get("profile"),
                "cached_models": [item.get("id") for item in cached.get("models", [])
                                  if isinstance(item, dict)],
            }
            try:
                key = client.resolve_key(base)
                headers = client._headers(key)
                origin = client.origin_root(base)
                models = await client._get_json(
                    session, client.normalize_root(base) + "/models", headers)
                health = await client._get_json(session, origin + "/health", headers)
                is_strata = isinstance(health, dict) and health.get("service") == "strata"
                native_listing = (None if is_strata else
                                  await client._get_json(session, origin + "/models", headers))
                router = None if is_strata else _router_states(native_listing)
                # A missing/malformed listing does not establish standalone
                # llama.cpp. Never use unknown router status to authorize props.
                record["router"] = False if is_strata else True if router else None
                if router:
                    record["router_states"] = router
                record["health"] = sanitized(health)
                record["health_fields"] = sorted(health) if isinstance(health, dict) else []
                entries = models.get("data", []) if isinstance(models, dict) else []
                record["models"] = [
                    {"id": item.get("id"), **sanitized(item)}
                    for item in entries if isinstance(item, dict)]
                # Avoid model-scoped props on a router: it can autoload.
                if is_strata:
                    props = await client._get_json(session, origin + "/props", headers)
                    record["props"] = sanitized(props)
                    record["props_fields"] = sorted(props) if isinstance(props, dict) else []
                elif cached.get("profile") == "llamacpp":
                    record["props_inspection"] = "skipped: standalone status not positively established"
                record["reachable_models"] = isinstance(models, dict)
            except Exception as exc:
                # Exception messages may contain private endpoints or paths.
                record["inspection_error_type"] = type(exc).__name__
            report["providers"].append(record)
    return report


if __name__ == "__main__":
    result = asyncio.run(inspect())
    destination = ROOT / "docs/development/video-support/evidence/phase-04/installed-inventory.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
