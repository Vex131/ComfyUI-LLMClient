import asyncio
import inspect

from .definition import Definition


def _asset_details(registry, args, session):
    return registry.context.assets.get_asset_details(args.get("category", "all"), str(args.get("name", "")))


DEFINITION = Definition("get_model_details", "Full details for one installed model file: embedded safetensors metadata "
               "(description cards, trigger words, training tags) and sidecar .txt/.md/.json "
               "card files. Call after list_local_models so category and name match exactly.",
               {"category": {"type": "string", "description": "Category as reported by list_local_models, or 'all'."},
                "name": {"type": "string", "description": "File name exactly as reported by list_local_models."}}, ("name",), _asset_details,
                group="assets", permission="assets_tool", dependencies=("assets",))
