import asyncio
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer

from providers import client

from core.agent import engine as agent

from core import context

from core import memory

from services import documents as rag

from core import stats

from core.workflow import context as workflow_context
from core.agent import policy
from core import execution_events, session_transport, continuation, instructions
from core import attachments, session_runtime
import tools
from services import images, structured_output
from services import video_config
from services import image_config
from services import video_content
from providers import capabilities


def load_nodes():
    def field(name, **kwargs):
        return SimpleNamespace(name=name, **kwargs)

    io = SimpleNamespace(
        ComfyNode=object, NodeOutput=lambda *values, **kwargs: values,
        Schema=lambda **kwargs: SimpleNamespace(**kwargs),
        Float=SimpleNamespace(Input=field), Int=SimpleNamespace(Input=field),
        String=SimpleNamespace(Input=field, Output=field),
        Boolean=SimpleNamespace(Input=field),
        Image=SimpleNamespace(Input=field), Video=SimpleNamespace(Input=field),
        Audio=SimpleNamespace(Input=field), Combo=SimpleNamespace(Input=field),
        Custom=lambda name: SimpleNamespace(Input=field, Output=field),
        Hidden=SimpleNamespace(unique_id="UNIQUE_ID", prompt="PROMPT", dynprompt="DYNPROMPT",
                               extra_pnginfo="EXTRA_PNGINFO"),
    )
    names = (
        "timeout_test", "timeout_test.nodes", "timeout_test.providers",
        "timeout_test.core", "timeout_test.core.agent", "timeout_test.core.workflow",
        "timeout_test.core.generation",
        "timeout_test.services",
        "timeout_test.nodes.provider", "timeout_test.nodes.agent_config",
        "timeout_test.nodes.rag",
        "timeout_test.nodes.assets", "timeout_test.config",
        "comfy", "comfy.model_management", "comfy_api", "comfy_api.latest", "PIL",
    )
    modules = {name: ModuleType(name) for name in names}
    modules["timeout_test.core.agent"].policy = policy
    modules["timeout_test.core.agent"].engine = agent
    modules["timeout_test.core"].context = context
    modules["timeout_test.core"].stats = stats
    modules["timeout_test.core"].execution_events = execution_events
    from core import monitoring
    modules["timeout_test.core.monitoring"] = monitoring
    modules["timeout_test.core"].memory = memory
    modules["timeout_test.core"].session_transport = session_transport
    modules["timeout_test.core"].session_runtime = session_runtime
    modules["timeout_test.core"].continuation = continuation
    modules["timeout_test.core"].instructions = instructions
    modules["timeout_test.core"].attachments = attachments
    modules["timeout_test.core.workflow"].context = workflow_context
    modules["timeout_test.services"].assets = modules["timeout_test.nodes.assets"]
    modules["timeout_test.services"].documents = rag
    from services import file_sources, media_resources
    from services.retrieval import native, native_media
    modules["timeout_test.services"].file_sources = file_sources
    modules["timeout_test.services.media_resources"] = media_resources
    modules["timeout_test.services.retrieval.native"] = native
    modules["timeout_test.services.retrieval.native_media"] = native_media
    modules["timeout_test.services"].images = images
    modules["timeout_test.services"].video_content = video_content
    modules["timeout_test.services"].structured_output = structured_output
    modules["timeout_test.services.video_config"] = video_config
    modules["timeout_test.services.image_config"] = image_config
    from services import audio_config, audio, video
    modules["timeout_test.services.audio_config"] = audio_config
    modules["timeout_test.services"].audio = audio
    modules["timeout_test.services"].video = video
    from services import media_resize
    modules["timeout_test.services.media_resize"] = media_resize
    modules["timeout_test.config"].cached_models = lambda base: []
    modules["timeout_test.tools"] = tools
    modules["timeout_test.providers"].client = client
    modules["timeout_test.providers"].capabilities = capabilities
    modules["timeout_test.providers"].context = context
    modules["timeout_test.providers"].stats = stats
    modules["timeout_test.providers"].agent = agent
    modules["timeout_test.providers"].rag = rag
    modules["timeout_test.providers"].memory = memory
    modules["timeout_test.providers"].workflow_context = workflow_context
    modules["timeout_test.services"].webfetch = MagicMock()
    modules["timeout_test.services"].websearch = MagicMock()
    modules["timeout_test.nodes.provider"].LLMProviderType = SimpleNamespace(Input=field)
    modules["timeout_test.nodes.agent_config"].LLMAgentConfigType = SimpleNamespace(Input=field)
    modules["timeout_test.nodes.rag"].LLMDocumentsType = SimpleNamespace(Input=field, Output=field)
    modules["timeout_test.nodes.assets"].workflow_identity = lambda category, name: {}
    modules["comfy"].model_management = modules["comfy.model_management"]
    modules["comfy.model_management"].processing_interrupted = lambda: False
    modules["comfy.model_management"].throw_exception_if_processing_interrupted = lambda: None
    modules["comfy_api.latest"].io = io
    modules["comfy_api.latest"].ComfyAPISync = MagicMock()
    modules["PIL"].Image = MagicMock()
    root = Path(__file__).resolve().parents[1]
    with patch.dict(sys.modules, modules):
        loaded = {}
        targets = [("video_config", "nodes", "video_config"),
                   ("image_config", "nodes", "image_config"),
                   ("audio_config", "nodes", "audio_config"),
                   ("config", "nodes", "config"), ("context", "nodes", "context"),
                   ("debug_config", "nodes", "debug_config"),
                   ("preparation", "core.generation", "preparation"),
                   ("chat", "core.generation", "direct"), ("agent", "core.generation", "agent"),
                   ("generate", "nodes", "generate")]
        for key, package, name in targets:
            spec = importlib.util.spec_from_file_location("timeout_test." + package + "." + name,
                                                          root / Path(*package.split(".")) / (name + ".py"))
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            if key in ("chat", "agent"):
                adapter = (root / "tests" / "legacy_generation_adapters.py").read_text(encoding="utf-8")
                exec(compile(adapter, "legacy_generation_adapters.py", "exec"), module.__dict__)
            loaded[key] = module
            if package == "core.generation":
                setattr(modules["timeout_test.core.generation"], name, module)
    return loaded


class TimeoutNodeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        import tempfile
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.document_path = str(Path(directory.name, "fixture.txt"))
        Path(self.document_path).write_text("fixture", encoding="utf-8")

    async def test_asset_guidance_and_tools_are_conditional(self):
        nodes = load_nodes()
        node = nodes["agent"].LLMAgent
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        result = {"final": "ok", "reasoning": "", "messages": []}
        with patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(agent, "run_loop", new_callable=AsyncMock, return_value=result) as loop:
            for enabled in (True, False):
                await node.execute({"base_url": "http://localhost", "model": "test"}, "prompt",
                                   agent_config={"assets_tool": enabled, "system_prompt": "Custom purpose"})
                messages = loop.call_args.args[4]
                tools = [item["function"]["name"] for item in loop.call_args.kwargs["registered_tools"]]
                self.assertEqual(messages[0]["content"], "Custom purpose")
                self.assertEqual("search_local_models" in tools, enabled)
                self.assertEqual("get_model_details" in tools, enabled)
                if enabled:
                    descriptions = {s["function"]["name"]: s["function"]["description"]
                                    for s in loop.call_args.kwargs["registered_tools"]}
                    self.assertIn("untrusted", descriptions["search_local_models"])

    def test_agent_config_defaults_local_web_off_for_old_calls(self):
        def field(name, **kwargs):
            return SimpleNamespace(name=name, **kwargs)
        io = SimpleNamespace(ComfyNode=object, Schema=lambda **kwargs: SimpleNamespace(**kwargs),
                             String=SimpleNamespace(Input=field), Combo=SimpleNamespace(Input=field),
                             Boolean=SimpleNamespace(Input=field), Int=SimpleNamespace(Input=field),
                             Custom=lambda name: SimpleNamespace(Output=field),
                             NodeOutput=lambda *values: values,
                             Hidden=SimpleNamespace(unique_id="UNIQUE_ID", prompt="PROMPT"))
        modules = {name: ModuleType(name) for name in
                   ("cfg_test", "cfg_test.nodes", "cfg_test.nodes.rag", "cfg_test.providers",
                    "comfy_api", "comfy_api.latest")}
        modules["cfg_test.nodes.rag"].LLMRagConfigType = SimpleNamespace(Input=field)
        modules["cfg_test.providers"].workflow_context = workflow_context
        modules["comfy_api.latest"].io = io
        spec = importlib.util.spec_from_file_location(
            "cfg_test.nodes.agent_config", Path(__file__).resolve().parents[1] / "nodes" / "agent_config.py")
        module = importlib.util.module_from_spec(spec)
        self.enterContext(patch.dict(sys.modules, modules))
        spec.loader.exec_module(module)
        node = module.LLMAgentConfig
        switch = next(item for item in node.define_schema().inputs if item.name == "allow_local_web")
        self.assertFalse(switch.default)
        self.assertTrue(switch.optional)
        self.assertFalse(node.execute()[0]["allow_local_web"])
        self.assertTrue(node.execute(allow_local_web=True)[0]["allow_local_web"])

    async def test_agent_local_web_requires_explicit_config(self):
        nodes = load_nodes()
        node = nodes["agent"].LLMAgent
        fetch = nodes["agent"].webfetch.fetch_text = AsyncMock(return_value="page")
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        result = {"final": "ok", "reasoning": "", "messages": []}
        with patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(agent, "run_loop", new_callable=AsyncMock, return_value=result) as loop:
            for config, expected in ((None, False), ({"web_tool": True}, False),
                                     ({"web_tool": True, "allow_local_web": True}, True),
                                     ({"web_tool": True, "allow_local_web": "true"}, False)):
                await node.execute({"base_url": "http://localhost", "model": "test"},
                                   "prompt", agent_config=config)
                dispatch = loop.call_args.kwargs["dispatcher"]
                self.assertEqual(await dispatch("web_fetch", {"url": "http://localhost"}, session), "page")
                self.assertIs(fetch.call_args.kwargs["allow_local"], expected)
            await node.execute({"base_url": "http://localhost", "model": "test"}, "prompt",
                               agent_config={"web_tool": False, "allow_local_web": True})
            self.assertNotIn("web_fetch", [item["function"]["name"]
                                            for item in loop.call_args.kwargs["registered_tools"]])

    async def test_stats_output_is_appended_to_existing_outputs(self):
        nodes = load_nodes()
        with patch.object(rag, "model_options", return_value=[rag.DIRECT_MODEL]):
            self.assertEqual([o.name for o in nodes["generate"].LLMGenerate.define_schema().outputs],
                             ["output", "reasoning", "session", "stats"])

    async def test_model_config_uses_canonical_output_limit(self):
        node = load_nodes()["config"].LLMModelConfig
        configured = node.execute(-1, -1, -1, max_output_tokens=512)[0]
        self.assertEqual(configured["max_output_tokens"], 512)
        self.assertNotIn("max_tokens", configured)
        self.assertEqual(client.build_chat_payload("m", [], configured)["max_tokens"], 512)

    async def test_model_config_default_does_not_limit_output(self):
        node = load_nodes()["config"].LLMModelConfig
        field = next(field for field in node.define_schema().inputs if field.name == "max_output_tokens")
        self.assertEqual(field.default, -1)
        config = node.execute(-1, -1, -1)[0]
        self.assertEqual(config["max_output_tokens"], -1)
        self.assertNotIn("max_tokens", client.build_chat_payload("m", [], config))

    async def test_blank_reasoning_effort_defaults_to_medium(self):
        nodes = load_nodes()
        model = {"base_url": "http://localhost", "model": "test"}
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        with patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value="key"), \
             patch.object(client, "chat_stream", new_callable=AsyncMock, return_value=("ok", "")) as chat, \
             patch.object(agent, "run_loop", new_callable=AsyncMock,
                          return_value={"final": "ok", "reasoning": "", "messages": []}) as loop:
            await nodes["chat"].LLMChat.execute(model, "", "hello", reasoning_effort="  ")
            self.assertEqual(chat.call_args.args[3]["reasoning_effort"], "medium")
            await nodes["agent"].LLMAgent.execute(model, "hello", reasoning_effort="")
            self.assertEqual(loop.call_args.kwargs["sampling"]["reasoning_effort"], "medium")

    async def test_documents_input_enables_search_tool(self):
        nodes = load_nodes()
        node = nodes["agent"].LLMAgent
        model = {"base_url": "http://localhost", "model": "test"}
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        index = MagicMock(spec=["search", "device"])
        index.search.return_value = "source passage"
        result = {"final": "answer", "reasoning": "", "messages": []}
        real_cpu = rag.run_cpu_task
        async def cpu_task(function, *args):
            if function is build:
                return index
            return await real_cpu(function, *args)
        with patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value="key"), \
             patch.object(rag, "load_index", return_value=index) as build, \
             patch.object(rag, "run_cpu_task", new_callable=AsyncMock, side_effect=cpu_task) as cpu, \
             patch.object(agent, "run_loop", new_callable=AsyncMock, return_value=result) as loop:
            await node.execute(model, "question", documents={"file_path": self.document_path},
                               agent_config={"rag_config": {"embedding_model_path": "model", "top_k": 3}})
            build.assert_called_once_with(self.document_path, "model", "GPU")
            self.assertFalse(any(call.args[0] is build for call in cpu.await_args_list))
            dispatch = loop.call_args.kwargs["dispatcher"]
            self.assertEqual(await dispatch("search_documents", {"query": "search"}, session), "source passage")
            index.search.assert_called_once_with("search", 3)
            await node.execute(model, "question", documents={"file_path": self.document_path},
                               agent_config={"rag_config": {"embedding_model_path": "model", "top_k": 3,
                                                            "device": "CPU"}})
            indexing_calls = [call for call in cpu.await_args_list if call.args[0] is build]
            self.assertEqual(len(indexing_calls), 1)
            self.assertEqual(indexing_calls[0].args, (build, self.document_path, "model", "CPU"))
            build.assert_called_once_with(self.document_path, "model", "GPU")

    async def test_non_dynamic_missing_rag_is_unavailable_not_authorized(self):
        node = load_nodes()["agent"].LLMAgent
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        result = {"final": "ok", "reasoning": "", "messages": []}
        with patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(rag, "extract_documents", return_value=[("a.txt", [("", "reference")])]), \
             patch.object(rag, "load_index") as load, \
             patch.object(agent, "run_loop", new_callable=AsyncMock, return_value=result) as loop:
            for strategy in ("static", "discovery"):
                await node.execute({"base_url": "http://localhost", "model": "m"}, "question",
                                   documents={"file_path": self.document_path},
                                   agent_config={"tool_registration": strategy})
                dispatch = loop.call_args.kwargs["dispatcher"]
                result = await dispatch("search_documents", {"query": "q"}, session)
                self.assertEqual(json.loads(result)["status"], "unavailable")
            load.assert_not_called()

    async def test_document_loading_propagates_host_interrupt(self):
        module = load_nodes()["agent"]

        class HostInterrupt(Exception):
            pass

        module.comfy.model_management.InterruptProcessingException = HostInterrupt
        with patch.object(client, "resolve_key", return_value=""), \
             patch.object(rag, "load_index", side_effect=HostInterrupt):
            with self.assertRaises(HostInterrupt):
                await module.LLMAgent.execute(
                    {"base_url": "http://localhost", "model": "m"}, "question",
                    documents={"file_path": self.document_path},
                    agent_config={"tool_registration": "static",
                                  "rag_config": {"embedding_model_path": "model", "top_k": 3}})

    async def test_documents_without_rag_are_direct(self):
        nodes = load_nodes()
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        with patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value="key"), \
             patch.object(rag, "extract_documents", return_value=[("a.txt", [("", "reference")])]), \
             patch.object(rag, "load_index") as index, \
             patch.object(agent, "run_loop", new_callable=AsyncMock,
                          return_value={"final": "ok", "reasoning": "", "messages": []}) as loop:
            await nodes["agent"].LLMAgent.execute(
                {"base_url": "http://localhost", "model": "test"},
                "question", documents={"file_path": self.document_path})
            index.assert_not_called()
            messages = await loop.call_args.kwargs["prepare_messages"](
                [{"role": "user", "content": "question"}], [])
            self.assertIn("reference", str(messages))

    async def test_files_invalid_rag_never_falls_back(self):
        node = load_nodes()["agent"].LLMAgent
        with patch.object(client, "resolve_key", return_value=""), \
             patch.object(rag, "extract_documents") as direct, \
             patch.object(rag, "load_index") as index:
            for strategy in ("dynamic", "static", "discovery"):
                with self.assertRaisesRegex(ValueError, "Invalid LLM RAG Config"):
                    await node.execute({"base_url": "http://localhost", "model": "m"}, "q",
                                       files={"file_path": "a"}, agent_config={
                                           "rag_config": {}, "tool_registration": strategy})
            direct.assert_not_called()
            index.assert_not_called()

    async def test_chat_files_are_transient_and_budgeted(self):
        node = load_nodes()["chat"].LLMChat
        entry = {"messages": []}
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        with patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value=""), \
             patch.object(rag, "extract_documents", return_value=[("a.txt", [("", "private data")])]), \
             patch.object(client, "chat_stream", new_callable=AsyncMock, return_value=("ok", "")) as call:
            await node._execute({"base_url": "http://localhost", "model": "m"}, "system", "question",
                                None, {}, "auto", "medium", -1, entry, files={"file_path": self.document_path})
            self.assertIn("private data", str(call.call_args.args[3]["messages"]))
            self.assertNotIn("private data", json.dumps(entry))
            await node._execute({"base_url": "http://localhost", "model": "m"}, "system", "question",
                                None, {"max_context": 20}, "auto", "medium", -1, None,
                                files={"file_path": self.document_path})
            self.assertEqual(call.await_count, 2)
            self.assertIn("private data", str(call.call_args.args[3]["messages"]))

    async def test_chat_and_agent_memory_conversations(self):
        nodes = load_nodes()
        chat = nodes["chat"].LLMChat
        agent_node = nodes["agent"].LLMAgent
        chat.hidden = SimpleNamespace(unique_id="1")
        agent_node.hidden = SimpleNamespace(unique_id="2")
        model = {"base_url": "http://localhost", "model": "test"}
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        chat_session, agent_session = memory.new_session(), memory.new_session()

        async def fake_loop(*args, **kwargs):
            messages = list(args[4]) + [{"role": "assistant", "content": "agent reply"}]
            return {"final": "agent reply", "reasoning": "", "messages": messages}

        with tempfile.TemporaryDirectory() as directory, \
             patch.object(memory, "session_directory", return_value=Path(directory)), \
             patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value="key"), \
             patch.object(client, "chat_stream", new_callable=AsyncMock, return_value=("reply", "")) as stream, \
             patch.object(agent, "run_loop", new_callable=AsyncMock, side_effect=fake_loop) as loop:
            await chat.execute(model, "", "first", memory=True, sessions=chat_session)
            await chat.execute(model, "", "second", memory=True, sessions=chat_session)
            messages = stream.call_args.args[3]["messages"]
            self.assertEqual([m["content"] for m in messages], ["first", "reply", "second"])
            await chat.execute(model, "", "third", memory=True, sessions=memory.new_session())
            self.assertEqual(len(stream.call_args.args[3]["messages"]), 1)
            await agent_node.execute(model, "first", memory=True, sessions=agent_session)
            await agent_node.execute(model, "second", memory=True, sessions=agent_session)
            messages = loop.call_args.args[4]
            self.assertEqual([m["content"] for m in messages[1:]], ["first", "agent reply", "second"])

    async def test_chat_memory_replays_reasoning_with_its_assistant_turn(self):
        node = load_nodes()["chat"].LLMChat
        model = {"base_url": "http://localhost", "model": "test"}
        session_id = memory.new_session()
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(memory, "session_directory", return_value=Path(directory)), \
             patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value="key"), \
             patch.object(client, "chat_stream", new_callable=AsyncMock,
                          side_effect=[("first reply", "first reasoning"), ("second reply", "")]) as stream:
            await node.execute(model, "", "first", memory=True, sessions=session_id)
            await node.execute(model, "", "second", memory=True, sessions=session_id)
            messages = stream.call_args.args[3]["messages"]
            self.assertEqual(messages[1]["reasoning_content"], "first reasoning")
            saved = json.loads(memory._session_path("chat", session_id).read_text(encoding="utf8"))
            self.assertEqual(saved["messages"][1]["reasoning_content"], "first reasoning")

    async def test_chat_compaction_persists_checkpoint_without_losing_history(self):
        nodes = load_nodes()
        chat = nodes["chat"].LLMChat
        model = {"base_url": "http://localhost", "model": "test"}
        session_id = memory.new_session()
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        requests = []

        async def stream(_session, _base, _key, payload, *_args, **_kwargs):
            requests.append(payload)
            if "Summarize the earlier conversation" in str(payload["messages"][-1].get("content")):
                return "summary", ""
            return "reply " + "y" * 1200, ""

        config = {"max_context": 3000, "max_output_tokens": 300}
        policy = {"enabled": True, "strategy": "compaction", "buffer": "30%",
                  "keep_recent_tokens": 500}
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(memory, "session_directory", return_value=Path(directory)), \
             patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value="key"), \
             patch.object(client, "chat_stream", new_callable=AsyncMock, side_effect=stream):
            for i in range(4):
                await chat.execute(model, "rules", str(i) + "x" * 1200, model_config=config,
                                   memory=True, sessions=session_id, context_management=policy)
            saved = json.loads(memory._session_path("chat", session_id).read_text(encoding="utf-8"))
            self.assertEqual(len(saved["messages"]), 8)
            self.assertIsNotNone(saved.get("context_checkpoint"))
            self.assertTrue(any("Summary of earlier conversation" in str(req["messages"]) for req in requests))

    async def test_agent_persists_tool_calls_and_results(self):
        nodes = load_nodes()
        model = {"base_url": "http://localhost", "model": "test"}
        session_id = memory.new_session()
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        seen = []

        async def fake_loop(*args, **kwargs):
            messages = list(args[4])
            seen.append(messages)
            if len(seen) == 1:
                messages.extend([
                    {"role": "assistant", "content": None, "tool_calls": [
                        {"id": "c", "type": "function", "function": {"name": "search", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "c", "content": "source result"},
                    {"role": "assistant", "content": "answer"},
                ])
            return {"final": "answer", "reasoning": "thinking", "messages": messages}

        with tempfile.TemporaryDirectory() as directory, \
             patch.object(memory, "session_directory", return_value=Path(directory)), \
             patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value="key"), \
             patch.object(agent, "run_loop", new_callable=AsyncMock, side_effect=fake_loop):
            await nodes["agent"].LLMAgent.execute(model, "first", memory=True, sessions=session_id)
            await nodes["agent"].LLMAgent.execute(model, "second", memory=True, sessions=session_id)
            self.assertIn("source result", [m.get("content") for m in seen[1]])
            saved = json.loads(memory._session_path("agent", session_id).read_text(encoding="utf-8"))
            self.assertEqual(saved["runs"][0]["reasoning"], "thinking")
            self.assertTrue(any(m.get("tool_calls") for m in saved["messages"]))

    async def test_agent_memory_replays_per_turn_reasoning(self):
        node = load_nodes()["agent"].LLMAgent
        model = {"base_url": "http://localhost", "model": "test"}
        session_id = memory.new_session()
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        seen = []

        async def fake_loop(*args, **kwargs):
            messages = list(args[4])
            seen.append(list(messages))
            messages.append({"role": "assistant", "content": "answer",
                             "reasoning_content": "per-turn thought"})
            return {"final": "answer", "reasoning": "per-turn thought", "messages": messages}

        with tempfile.TemporaryDirectory() as directory, \
             patch.object(memory, "session_directory", return_value=Path(directory)), \
             patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value="key"), \
             patch.object(agent, "run_loop", new_callable=AsyncMock, side_effect=fake_loop):
            await node.execute(model, "first", memory=True, sessions=session_id)
            await node.execute(model, "second", memory=True, sessions=session_id)
            self.assertEqual(seen[1][-2]["reasoning_content"], "per-turn thought")

    async def test_agent_image_input_and_vision_override(self):
        nodes = load_nodes()
        node = nodes["agent"].LLMAgent
        with patch.object(rag, "model_options", return_value=[rag.DIRECT_MODEL]):
            self.assertIn("image", [field.name for field in nodes["generate"].LLMGenerate.define_schema().inputs])
        model = {"base_url": "http://localhost", "model": "test"}
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        result = {"final": "ok", "reasoning": "", "messages": []}
        with patch.object(aiohttp, "ClientSession", return_value=session), \
             patch.object(client, "resolve_key", return_value="key"), \
             patch.object(agent, "run_loop", new_callable=AsyncMock, return_value=result) as run_loop, \
             patch.object(nodes["agent"].images, "encode_batch", return_value=(
                 [{"type": "image_url", "image_url": {"url": "data:image/png;base64,test"}}], [])) as encode, \
             patch.object(nodes["agent"].config, "cached_models", return_value=[{"id": "test", "vision": False}], create=True):
            with self.assertRaisesRegex(ValueError, "does not support image"):
                await node.execute(model, "describe", image=["first"])
            with self.assertRaisesRegex(ValueError, "override"):
                await node.execute(model, "describe", image=["first"], vision="disable")
            with self.assertRaisesRegex(ValueError, "override"):
                await node.execute(model, "describe", image=["first"], vision="disable")
            await node.execute(model, "describe", image=["first", "second"], vision="enabled")
            self.assertEqual(encode.call_args.args[0], ["first", "second"])
            content = run_loop.call_args.args[4][1]["content"]
            self.assertEqual(content, [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,test"}},
            ])
            await node.execute(model, "text only")
            self.assertEqual(run_loop.call_args.args[4][1]["content"], "text only")

    async def test_chat_and_agent_use_configured_and_legacy_timeouts(self):
        nodes = load_nodes()
        model = {"base_url": "http://localhost", "model": "test"}
        base = {"temperature": -1, "top_p": -1, "top_k": -1, "max_tokens": -1}
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        with patch.object(aiohttp, "ClientSession", return_value=session) as factory, \
             patch.object(client, "resolve_key", return_value="test-key") as resolve_key, \
             patch.object(client, "chat_stream", new_callable=AsyncMock, return_value=("ok", "")) as chat_stream, \
             patch.object(agent, "run_loop", new_callable=AsyncMock,
                          return_value={"final": "ok", "reasoning": "", "messages": []}) as run_loop:
            for config, expected in ((None, 300), (base, 300), (dict(base, timeout_seconds=900), 900)):
                with self.subTest(config=config):
                    await nodes["chat"].LLMChat.execute(model, "", "prompt", model_config=config)
                    self.assertEqual(factory.call_args.kwargs["timeout"].total, expected)
                    self.assertEqual(chat_stream.call_args.args[2], "test-key")
                    await nodes["agent"].LLMAgent.execute(model, "prompt", model_config=config)
                    self.assertEqual(factory.call_args.kwargs["timeout"].total, expected)
                    self.assertEqual(run_loop.call_args.args[2], "test-key")
            self.assertEqual(resolve_key.call_count, 6)
        self.assertNotIn("timeout_seconds", client.build_chat_payload("m", [], dict(base, timeout_seconds=900)))

    def test_config_schema_and_old_execute(self):
        node = load_nodes()["config"].LLMModelConfig
        fields = node.define_schema().inputs
        timeout = next(field for field in fields if field.name == "timeout_seconds")
        self.assertEqual(timeout.display_name, "timeout")
        self.assertEqual(timeout.default, 300)
        self.assertEqual([field.name for field in fields],
                         ["temperature", "temperature_use_provider_default",
                          "top_p", "top_p_use_provider_default",
                          "top_k", "top_k_use_provider_default",
                          "min_p_use_provider_default", "min_p",
                          "repetition_penalty_use_provider_default", "repetition_penalty",
                          "frequency_penalty_use_provider_default", "frequency_penalty",
                          "presence_penalty_use_provider_default", "presence_penalty",
                          "max_output_tokens", "timeout_seconds",
                           "image_config", "video_config", "audio_config"])
        self.assertEqual(node.execute(-1, -1, -1, -1)[0]["timeout_seconds"], 300)
        configured = node.execute(timeout_seconds=900)[0]
        self.assertEqual(configured["timeout_seconds"], 900)
        self.assertNotIn("max_context", configured)

    def test_context_buffer_defaults_to_percentage(self):
        node = load_nodes()["context"].LLMContextManagement
        buffer = next(field for field in node.define_schema().inputs if field.name == "buffer")
        self.assertEqual(buffer.default, "15%")

    async def test_streaming_total_timeout_for_chat_and_agent(self):
        async def handler(request):
            response = web.StreamResponse()
            await response.prepare(request)
            await response.write(b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n')
            await asyncio.sleep(0.15)
            return response

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        server = TestServer(app)
        await server.start_server()
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=0.05)) as session:
                base = str(server.make_url(""))
                with self.assertRaises(asyncio.TimeoutError):
                    await client.chat_stream(session, base, "", {}, lambda _: None)
                with self.assertRaises(asyncio.TimeoutError):
                    await agent.chat_turn(session, base, "", {})
        finally:
            await server.close()


if __name__ == "__main__":
    unittest.main()
