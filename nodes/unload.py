import asyncio
import aiohttp
from comfy_api.latest import io

from .. import config
from ..providers import client
from .provider import LLMProviderType


class LLMUnload(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LLMUnload",
            display_name="LLM Unload",
            category="LLM Client",
            inputs=[
                LLMProviderType.Input("model", tooltip="Provider and model to control; supported operations depend on the server."),
                io.Combo.Input(
                    "mode",
                    options=["release_all", "offload_vram_to_ram"],
                    default="release_all",
                    tooltip="release_all asks the LLM server to release model resources. offload_vram_to_ram keeps weights in system memory where supported by vLLM. Available operations depend on the connected server; this does not unload ComfyUI diffusion models.",
                ),
                io.String.Input("text", force_input=True, optional=True,
                                tooltip="Optional text to pass through after the unload operation."),
            ],
            outputs=[io.String.Output("status", tooltip="Result of the provider operation."),
                     io.String.Output("text", tooltip="The text passed into this node.")],
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")

    @classmethod
    async def execute(cls, model, mode="release_all", text="") -> io.NodeOutput:
        base_url = model["base_url"]
        entry = config.cached_entry(base_url)
        profile = entry["profile"] if entry else "generic"

        api_key = client.resolve_key(base_url)
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=client.UNLOAD_TIMEOUT)) as session:
            try:
                async def operation():
                    nonlocal profile
                    # Revalidate even a stale positive classification before issuing admin commands.
                    result = await client.probe(session, base_url, api_key)
                    if not result["ok"]:
                        raise RuntimeError("Could not identify unload provider: " + str(result.get("error")))
                    profile = result["profile"]
                    config.update_cache(base_url, profile, result["models"], context=result.get("context"))
                    return await client.unload_command(
                        session, base_url, api_key, profile, mode, model.get("model", ""))
                status = await asyncio.wait_for(operation(), timeout=client.UNLOAD_TIMEOUT)
            except (aiohttp.ClientConnectorCertificateError, aiohttp.ClientConnectorSSLError):
                raise
            except aiohttp.ClientConnectorError:
                raise client.provider_connection_error(client.origin_root(base_url)) from None
            except aiohttp.InvalidURL:
                raise ValueError("Invalid LLM Provider URL. Enter a valid HTTP or HTTPS address, "
                                 "for example http://127.0.0.1:8080/v1.") from None
            except TimeoutError:
                raise TimeoutError("LLM unload request timed out after 120 seconds. "
                                   "Check that the provider server is responsive.") from None
        return io.NodeOutput(status, text)
