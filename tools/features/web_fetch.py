import asyncio
import inspect

from .definition import Definition


async def _web_fetch(registry, args, session):
    context = registry.context
    result = context.webfetch.fetch_text(session, args.get("url", ""), allow_local=context.allow_local_web)
    return await result if inspect.isawaitable(result) else result


DEFINITION = Definition("web_fetch", "Fetch a web page (http/https) as plain text. Use for model cards, trigger "
               "words or documentation that is not available locally.",
               {"url": {"type": "string", "description": "Absolute http(s) URL."}}, ("url",), _web_fetch,
               group="web", permission="web_tool", dependencies=("webfetch",))
