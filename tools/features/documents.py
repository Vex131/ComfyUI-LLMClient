import asyncio
import inspect

from .definition import Definition


async def _documents(registry, args, session):
    return await asyncio.to_thread(registry.context.index.search, args.get("query", ""),
                                   registry.context.document_top_k)


DEFINITION = Definition("search_documents", "Search the configured local documents semantically. Returns relevant passages and sources.",
               {"query": {"type": "string", "description": "Question or search query."}}, ("query",), _documents,
               group="documents", dependencies=("index",))
