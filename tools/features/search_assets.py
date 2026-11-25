import asyncio
import inspect

from .definition import Definition


async def _search_assets(registry, args, session):
    assets = registry.context.assets
    return await asyncio.to_thread(assets.search_assets, args.get("category", "all"),
                                   args.get("query", ""), args.get("offset", 0),
                                   args.get("limit", assets.SEARCH_PAGE_SIZE))


DEFINITION = Definition("search_local_models", "Search installed model filenames and locally indexed metadata/sidecars. "
               "Try related terms separately. Repeat if index_complete is false; "
               "use next_offset for more results.",
               {"category": {"type": "string", "description": "all, checkpoints, diffusion_models, loras, embeddings, clip, text_encoders, vae, controlnet, or upscale_models."},
                "query": {"type": "string", "description": "Words to match in filename or indexed metadata; blank browses."},
                "offset": {"type": "integer", "description": "Result offset, starting at 0."},
                "limit": {"type": "integer", "description": "Page size, 1 to 50 (default 25)."}}, handler=_search_assets,
                group="assets", permission="assets_tool", dependencies=("assets",))
