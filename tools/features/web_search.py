import asyncio
import inspect

from .definition import Definition


async def _web_search(registry, args, session):
    result = registry.context.websearch.search(session, args.get("query", ""))
    return await result if inspect.isawaitable(result) else result


DEFINITION = Definition("web_search", "Search the web (Tavily/SearXNG/DuckDuckGo with automatic failover and "
               "caching). Returns titles, URLs and snippets. If results are unavailable, "
               "use web_fetch with a known URL instead.",
               {"query": {"type": "string", "description": "Search query."}}, ("query",), _web_search,
               group="web", permission="web_tool", dependencies=("websearch",))
