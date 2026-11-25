import asyncio
import inspect

from .definition import Definition


def _list_assets(registry, args, session):
    return registry.context.assets.list_assets(args.get("category", "all"))


DEFINITION = Definition("list_local_models", "List model files installed in this ComfyUI instance: checkpoints, "
               "diffusion models, LoRAs, embeddings, VAEs, CLIPs, etc.",
               {"category": {"type": "string", "description": "'all' or one of: checkpoints, diffusion_models, loras, "
                             "embeddings, clip, text_encoders, vae, controlnet, upscale_models", "default": "all"}}, handler=_list_assets,
                group="assets", permission="assets_tool", dependencies=("assets",))
