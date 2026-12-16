"""Test adapters exercising the extracted executors with historical regression inputs."""

def _test_file_argument(files, documents):
    if files is not None and documents is not None and files != documents:
        raise ValueError("Conflicting files and documents values.")
    return files if files is not None else documents


class LLMChat:
    @classmethod
    async def execute(cls, model, system_prompt, prompt, image=None, model_config=None, vision="auto",
                      reasoning_effort="medium", seed=-1, memory=False, sessions="",
                      context_management=None, workflow_context=None, target_model="",
                      include_workflow_context=None, files=None, output_format="text",
                      json_schema="", json_enforcement="auto", json_retries=1) -> io.NodeOutput:
        schema = structured_output.settings(output_format, json_schema, json_enforcement, json_retries)
        include_workflow_context = (workflow_context == "auto" if include_workflow_context is None else include_workflow_context is True)
        run_stats = stats.RunStats((model_config or {}).get("max_context", -1),
                                   context.model_scope(model, reasoning_effort))
        if memory:
            async with conversation_memory.conversation("chat", sessions) as entry:
                return await cls._execute(model, system_prompt, prompt, image, model_config, vision,
                                          reasoning_effort, seed, entry, context_management, run_stats,
                                          include_workflow_context, files=files, schema=schema,
                                          json_enforcement=json_enforcement, json_retries=json_retries)
        return await cls._execute(model, system_prompt, prompt, image, model_config, vision,
                                  reasoning_effort, seed, None, context_management, run_stats,
                                   include_workflow_context, files=files, schema=schema,
                                    json_enforcement=json_enforcement, json_retries=json_retries)

    @classmethod
    async def fingerprint_inputs(cls, memory=False, seed=-1, workflow_context=None, include_workflow_context=None, files=None, **kwargs):
        if workflow_context is None and include_workflow_context is None:
            return float("nan")
        fingerprint = wc.cache_fingerprint(conversation_memory.fingerprint(memory, seed),
                                           (workflow_context == "auto" if include_workflow_context is None else include_workflow_context is True))
        if files is None:
            return fingerprint
        if not isinstance(files, dict):
            return float("nan")
        file_fingerprint = await asyncio.to_thread(documents.document_fingerprint, documents.descriptor_path(files))
        return float("nan") if isinstance(file_fingerprint, float) else (fingerprint, file_fingerprint)

    @classmethod
    async def _execute(cls, *args, **kwargs):
        return await run(*args, hidden=getattr(cls, 'hidden', None), **kwargs)


class LLMAgent:
    @classmethod
    async def execute(cls, model, prompt, agent_config=None, model_config=None, reasoning_effort="medium",
                      seed=-1, image=None, vision="auto", memory=False, sessions="",
                      documents=None, context_management=None, files=None, **kwargs) -> io.NodeOutput:
        documents = _test_file_argument(files, documents)
        run_stats = stats.RunStats((model_config or {}).get("max_context", -1),
                                   context.model_scope(model, reasoning_effort))
        if memory:
            async with conversation_memory.conversation("agent", sessions) as entry:
                return await cls._execute(model, prompt, agent_config, model_config, reasoning_effort,
                                          seed, image, vision, entry, documents, context_management, run_stats)
        return await cls._execute(model, prompt, agent_config, model_config, reasoning_effort,
                                  seed, image, vision, None, documents, context_management, run_stats)

    @classmethod
    async def fingerprint_inputs(cls, memory=False, seed=-1, files=None, documents=None, agent_config=None, **kwargs):
        return await asyncio.to_thread(cls._fingerprint_files, memory, seed, files, documents, agent_config)

    @staticmethod
    def _fingerprint_files(memory, seed, files, documents, agent_config):
        fingerprint = conversation_memory.fingerprint(memory, seed)
        descriptor = _test_file_argument(files, documents)
        if descriptor is None:
            return fingerprint
        if not isinstance(descriptor, dict):
            return float("nan")
        file_fingerprint = rag.document_fingerprint(rag.descriptor_path(descriptor))
        if isinstance(file_fingerprint, float):
            return float("nan")
        if agent_config is not None and not isinstance(agent_config, dict):
            return float("nan")
        rag_config = (agent_config or {}).get("rag_config")
        if rag_config is None:
            return (fingerprint, file_fingerprint)
        if not isinstance(rag_config, dict):
            return float("nan")
        model_path = rag_config.get("embedding_model_path")
        if not isinstance(model_path, str):
            return float("nan")
        model_fingerprint = rag.model_fingerprint(model_path)
        if isinstance(model_fingerprint, float):
            return float("nan")
        return (fingerprint, file_fingerprint, model_fingerprint,
                rag_config.get("device"), rag_config.get("top_k"))

    @classmethod
    async def _execute(cls, *args, **kwargs):
        args = list(args)
        if len(args) > 2 and isinstance(args[2], dict):
            cfg = dict(args[2])
            if "workflow_context" in cfg:
                cfg.setdefault("include_workflow_context", cfg.pop("workflow_context") == "auto")
            if "workflow_tool" in cfg:
                cfg.setdefault("inspect_workflow_tool", cfg.pop("workflow_tool"))
            args[2] = cfg
        return await run(*args, hidden=getattr(cls, 'hidden', None), **kwargs)
