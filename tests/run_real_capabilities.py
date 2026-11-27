"""Opt-in synthetic real-provider acceptance; never prints credentials or images.

Use the installed ComfyUI Python. Generation may load the selected LLM.
"""

import argparse
import asyncio
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import MagicMock, patch


def report_result(report):
    print(json.dumps(report))
    return 0 if report["status"] == "pass" else 1


async def check(args):
    sys.path.insert(0, str(args.comfy_root))
    from comfy.cli_args import args as host_args
    host_args.cpu = True
    repo = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("real_capability_extension", repo / "__init__.py",
                                                 submodule_search_locations=[str(repo)])
    extension = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = extension
    spec.loader.exec_module(extension)
    import aiohttp
    import torch
    from real_capability_extension.providers import client
    from real_capability_extension.services import images

    key = client.resolve_key(args.base)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as session:
        async with session.get(client.normalize_root(args.base) + "/models",
                               headers=client._headers(key)) as response:
            if response.status != 200:
                return report_result({"status": "blocked", "stage": "authenticated models",
                                      "http_status": response.status})
            models = await response.json()
    model = args.model or models["data"][0]["id"]
    image = torch.zeros((2, 64, 96, 3))
    image[0, :, :, 0] = 1
    image[1, :, :, 2] = 1
    expected = ["red", "blue"]
    if args.reverse:
        image = image.flip(0)
        expected.reverse()
    schema = json.dumps({
        "type": "object", "properties": {"colors": {"type": "array", "minItems": 2, "maxItems": 2,
                                                       "items": {"type": "string", "enum": ["red", "blue", "green"]}}},
        "required": ["colors"], "additionalProperties": False})
    _, metadata = images.encode_batch(image)
    try:
        # Direct real-provider acceptance has no installed executor progress
        # context. Replace only its UI progress adapter, never the transport.
        with patch("real_capability_extension.core.generation.direct.ComfyAPISync", return_value=MagicMock()):
            result = await extension.LLMGenerate.execute(
                {"base_url": args.base, "model": model},
                prompt="What is the dominant color of Image 1 and Image 2, in that order? Use lowercase color names.",
                image=image, output_format="json", json_schema=schema,
                json_enforcement=args.enforcement, json_retries=0,
                model_config={"timeout_seconds": 180, "max_output_tokens": 512,
                              "vision": "enabled", "reasoning_effort": "none"})
        values = result.result if hasattr(result, "result") else result
        data = json.loads(values[0])
        assert data == {"colors": expected}, "Provider did not identify both images in order"
        return report_result({"status": "pass", "provider": args.base, "model": model,
                              "images": metadata, "enforcement": args.enforcement,
                              "result": data, "stats": values[-1]})
    except Exception as exc:
        # Do not echo arbitrary provider response bodies (may reflect inputs).
        return report_result({"status": "failed", "provider": args.base, "model": model,
                              "error_type": type(exc).__name__, "enforcement": args.enforcement,
                              "validation_diagnostic": str(exc)[:300] if isinstance(exc, ValueError) else None})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--comfy-root", type=Path, required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--model", default="")
    parser.add_argument("--enforcement", choices=["local", "native", "auto"], default="local")
    parser.add_argument("--reverse", action="store_true")
    options = parser.parse_args()
    sys.argv = [sys.argv[0]]
    raise SystemExit(asyncio.run(check(options)))
