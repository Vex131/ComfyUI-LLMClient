import asyncio
import json
import unittest
from dataclasses import FrozenInstanceError

from tools import ToolContext, ToolDefinition, ToolRegistry, discovery_names, regular_names
from tools import registration


class RegistryTests(unittest.IsolatedAsyncioTestCase):
    async def test_safety_guidance_matches_schemas_discovery_and_details(self):
        registry = ToolRegistry(ToolContext(
            config={"assets_tool": True, "workflow_tool": True},
            assets=object(), inspection=object(), index=object()))
        for name in ("search_documents", "search_local_models", "inspect_workflow"):
            schema = registry.schemas([name])[0]["function"]
            catalog = registry.discover({"query": name, "include_schemas": True})["tools"][0]
            detail = registry.details(name)["tool"]
            self.assertIn("untrusted", schema["description"])
            self.assertEqual(schema["description"], catalog["description"])
            self.assertEqual(schema["description"], detail["description"])
            self.assertEqual(schema["description"], detail["schema"]["function"]["description"])

    async def test_strategy_surface_and_extension_definitions(self):
        registry = ToolRegistry(ToolContext(config={"web_tool": False}))
        registry.register(ToolDefinition("custom", "Custom", {}, handler=lambda r, a, s: "ok"))
        self.assertEqual(tuple(name for name in regular_names if name != "search_documents") + ("custom",),
                         registration.names("static", registry))
        self.assertEqual(tuple(discovery_names), registration.names("discovery", registry))
        self.assertNotIn("web_search", registration.names("dynamic", registry))
        self.assertIn("custom", registration.names("dynamic", registry))
        for strategy, expected in (("dynamic", "not_exposed"), ("static", "disabled"),
                                   ("discovery", "not_exposed")):
            public = registration.exposed_dispatch(
                registry.dispatch, registry.schemas(registration.names(strategy, registry)))
            result = json.loads(await public("web_search", {"query": "x"}))
            self.assertEqual(result["status"], expected)
            unknown = json.loads(await public("private" * 10000, {}))
            self.assertEqual(unknown["status"], "not_exposed")
            self.assertLess(len(json.dumps(unknown)), 200)
        public = registration.exposed_dispatch(
            registry.dispatch, registry.schemas(registration.names("discovery", registry)))
        recursive = json.loads(await public("execute_tool", {"name": "execute_tool", "arguments": {}}))
        self.assertEqual(recursive["status"], "invalid_arguments")
        missing = json.loads(await public("execute_tool", {"name": "unknown", "arguments": {}}))
        self.assertEqual(missing["status"], "unknown")

    async def test_discovery_filters_permission_availability_and_paginates(self):
        registry = ToolRegistry(ToolContext(config={"web_tool": True}, websearch=object()))
        listed = json.loads(await registry.dispatch("list_available_tools", {}))
        self.assertEqual(["web_search"], [x["name"] for x in listed["tools"]])
        self.assertEqual({"name", "description", "group"}, set(listed["tools"][0]))
        self.assertEqual(1, listed["total"])
        filtered = json.loads(await registry.dispatch("list_available_tools", {
            "group": "web", "query": "search", "page": 1, "page_size": 1, "include_schemas": True}))
        self.assertEqual("web_search", filtered["tools"][0]["schema"]["function"]["name"])
        limited = json.loads(await registry.dispatch("list_available_tools", {
            "include_schemas": True, "schema_budget": 0}))
        self.assertEqual(1, limited["schemas_omitted"])
        self.assertNotIn("schema", limited["tools"][0])
        self.assertEqual("invalid_arguments", json.loads(await registry.dispatch(
            "list_available_tools", {"schema_budget": 12001}))["status"])
        empty = json.loads(await registry.dispatch("list_available_tools", {"page": 2, "page_size": 1}))
        self.assertEqual([], empty["tools"])
        self.assertEqual("unknown", json.loads(await registry.dispatch(
            "get_tool_details", {"name": "web_fetch"}))["status"])
        detail = json.loads(await registry.dispatch("get_tool_details", {"name": "web_search"}))
        self.assertEqual("web_search", detail["tool"]["name"])
        self.assertEqual("invalid_arguments", json.loads(await registry.dispatch(
            "list_available_tools", {"page_size": 51}))["status"])
        self.assertEqual("invalid_arguments", json.loads(await registry.dispatch(
            "list_available_tools", {"page": 10 ** 100}))["status"])

    async def test_permissions_availability_and_no_information_in_errors(self):
        registry = ToolRegistry(ToolContext(config={"web_tool": True}))
        self.assertEqual("unavailable", json.loads(await registry.dispatch("search_documents", {"query": "q"}))["status"])
        self.assertEqual("disabled", json.loads(await registry.dispatch("inspect_workflow", {}))["status"])
        self.assertEqual("unavailable", json.loads(await registry.dispatch("web_search", {"query": "q"}))["status"])
        self.assertEqual("unavailable", registry.state("search_documents"))
        self.assertEqual((), registry.available_names())
        self.assertEqual("unknown", json.loads(await registry.dispatch("private-secret", {}))["status"])
        self.assertEqual([], json.loads(await registry.dispatch("list_available_tools", {}))["tools"])
        self.assertEqual("unavailable", json.loads(await registry.dispatch("execute_tool", {
            "name": "search_documents", "arguments": {"query": "q"}}))["status"])
        self.assertEqual("invalid_arguments", json.loads(await registry.dispatch("execute_tool", {
            "name": "execute_tool", "arguments": {}}))["status"])

    async def test_validation_results_limits_and_secrets(self):
        class Web:
            async def search(self, session, query):
                if query == "error":
                    raise RuntimeError("secret-token C:/private/file")
                if query == "large":
                    return {"text": "x" * 30000}
                return {"api_key": "untouched", "text": "ok"}

        registry = ToolRegistry(ToolContext({"web_search"}, websearch=Web()))
        for args in ({}, {"query": 3}, {"query": "x", "bad": object()}):
            self.assertEqual("invalid_arguments", json.loads(await registry.dispatch("web_search", args))["status"])
        self.assertEqual("resource_limit", json.loads(await registry.dispatch("web_search", {"query": "x" * 25000}))["status"])
        self.assertEqual("resource_limit", json.loads(await registry.dispatch("web_search", {"query": "large"}))["status"])
        self.assertEqual({"api_key": "untouched", "text": "ok"}, json.loads(await registry.dispatch("web_search", {"query": "ok"})))
        result = await registry.dispatch("web_search", {"query": "error"})
        self.assertEqual({"status": "execution_failure", "tool": "web_search",
                          "message": "Tool execution failed."}, json.loads(result))
        self.assertNotIn("secret", result)

    async def test_inspection_invalid_unavailable_and_interrupts(self):
        class Interrupt(Exception):
            pass

        class Inspection:
            def inspect(self, args):
                if args.get("section") == "models":
                    raise Interrupt("stop")
                raise RuntimeError("private")

        registry = ToolRegistry(ToolContext({"inspect_workflow"}, inspection=Inspection(),
                                            interruption_predicate=lambda exc: isinstance(exc, Interrupt)))
        for args in ({"_invalid_json": True}, {"section": "wrong"}, {"node_id": 5}, []):
            self.assertEqual("invalid_request", json.loads(await registry.dispatch("inspect_workflow", args))["status"])
        self.assertEqual("unavailable", json.loads(await registry.dispatch("inspect_workflow", {}))["status"])
        with self.assertRaises(Interrupt):
            await registry.dispatch("inspect_workflow", {"section": "models"})

        class ValidInspection:
            def inspect(self, args):
                return {"schema_version": 1, "status": "ok", "items": []}
        valid = ToolRegistry(ToolContext(config={"workflow_tool": True}, inspection=ValidInspection()))
        self.assertEqual({"schema_version": 1, "status": "ok", "items": []},
                         json.loads(await valid.dispatch("inspect_workflow", {})))

        class Web:
            async def search(self, session, query):
                raise asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            await ToolRegistry(ToolContext({"web_search"}, websearch=Web())).dispatch("web_search", {"query": "q"})

        class InterruptingWeb:
            async def search(self, session, query):
                raise Interrupt()
        interrupted = ToolRegistry(ToolContext({"web_search"}, websearch=InterruptingWeb(),
                                               interruption_exceptions=(Interrupt,)))
        with self.assertRaises(Interrupt):
            await interrupted.dispatch("web_search", {"query": "q"})

    async def test_registration_immutable_schemas_and_determinism(self):
        registry = ToolRegistry(ToolContext(config={"web_tool": True}, websearch=object()))
        schema = {"query": {"type": "string", "enum": ["one"]}}
        definition = ToolDefinition("custom", "Custom tool", schema, handler=lambda r, a, s: "ok",
                                    group="custom", permission="web_tool", dependencies=("websearch",))
        registry.register(definition)
        self.assertIn("custom", [item["name"] for item in registry.catalog()])
        schema["query"]["enum"].append("two")
        self.assertEqual(["one"], definition.schema()["function"]["parameters"]["properties"]["query"]["enum"])
        with self.assertRaises(TypeError):
            definition.properties["query"]["type"] = "integer"
        with self.assertRaises(ValueError):
            registry.register(definition)
        with self.assertRaises(ValueError):
            ToolDefinition("not valid", "Bad", {}, handler=lambda r, a, s: None)
        with self.assertRaises(ValueError):
            ToolDefinition("bad_type", "Bad", {"arg": {"type": "unknown"}}, handler=lambda r, a, s: None)
        self.assertIs(definition, registry.lookup("custom"))
        self.assertEqual((definition,), registry.enumerate("custom"))
        self.assertEqual(list(regular_names), [x["function"]["name"] for x in registry.schemas(reversed(regular_names))])
        self.assertEqual(list(discovery_names), [x["function"]["name"] for x in registry.schemas(reversed(discovery_names))])
        changed = registry.schemas(["web_search"])
        changed[0]["function"]["parameters"]["properties"]["query"]["type"] = "integer"
        self.assertEqual("string", ToolRegistry(ToolContext()).schemas(["web_search"])[0]
                         ["function"]["parameters"]["properties"]["query"]["type"])
        self.assertEqual("ok", await registry.dispatch("custom", {"query": "one"}))
        self.assertEqual("invalid_arguments", json.loads(await registry.dispatch("custom", {"query": "two"}))["status"])

    async def test_errors_schema_and_additional_properties(self):
        registry = ToolRegistry(ToolContext())
        unknown = json.loads(await registry.dispatch("secret_unknown", {}))
        self.assertEqual({"status": "unknown", "tool": None, "message": "Tool not found."}, unknown)
        detail = json.loads(await registry.dispatch("get_tool_details", {"name": "secret_unknown"}))
        self.assertEqual(unknown, detail)
        disabled = json.loads(await registry.dispatch("web_search", {"query": "x"}))
        self.assertEqual({"status": "disabled", "tool": "web_search", "message": "Tool is disabled."}, disabled)
        invalid = json.loads(await registry.dispatch("list_available_tools", {"extra": 1}))
        self.assertEqual("list_available_tools", invalid["tool"])
        self.assertEqual("invalid_arguments", invalid["status"])
        self.assertTrue(invalid["message"])
        permissive = ToolDefinition("permissive", "Allow extras", {},
                                    handler=lambda r, a, s: "ok")
        strict = ToolDefinition("strict", "Forbid extras", {},
                                handler=lambda r, a, s: "ok", additional_properties=False)
        registry.register(permissive)
        registry.register(strict)
        self.assertEqual("ok", await registry.dispatch("permissive", {"extra": 1}))
        self.assertEqual("invalid_arguments", json.loads(await registry.dispatch("strict", {"extra": 1}))["status"])

    async def test_malformed_json_sentinel_and_nonserializable_arguments(self):
        class Assets:
            def list_assets(self, category):
                raise AssertionError("must not execute")

        registry = ToolRegistry(ToolContext({"list_local_models", "inspect_workflow"},
                                            assets=Assets(), inspection=object()))
        for args in ({"_invalid_json": True}, {"extra": object()}):
            result = json.loads(await registry.dispatch("list_local_models", args))
            self.assertEqual("invalid_arguments", result["status"])
        result = json.loads(await registry.dispatch("inspect_workflow", {"_invalid_json": True}))
        self.assertEqual("invalid_request", result["status"])

    async def test_schema_budget_and_global_bound(self):
        registry = ToolRegistry(ToolContext())
        for i in range(20):
            registry.register(ToolDefinition("custom_{}".format(i), "D" * 1200,
                                             {"value": {"type": "string", "description": "S" * 1000}},
                                             handler=lambda r, a, s: "ok"))
        raw = await registry.dispatch("list_available_tools", {"include_schemas": True,
                                                                "schema_budget": 5000, "page_size": 5})
        response = json.loads(raw)
        self.assertLessEqual(len(raw), 24000)
        self.assertLessEqual(sum(len(json.dumps(tool["schema"])) for tool in response["tools"]
                                 if "schema" in tool), 5000)
        self.assertGreater(response["schemas_omitted"], 0)
        raw = await registry.dispatch("list_available_tools", {"page_size": 50})
        self.assertEqual("resource_limit", json.loads(raw)["status"])

    async def test_definition_display_policies_and_smaller_limits(self):
        registry = ToolRegistry(ToolContext())
        compact = ToolDefinition("small", "Small tool", {"x": {"type": "string"}},
                                 handler=lambda r, a, s: {"a": 1, "b": 2},
                                 display_name="Small tool", max_arguments=12, max_result=20,
                                 result_policy="compact_json")
        registry.register(compact)
        self.assertEqual("Small tool", registry.lookup("small").display_name)
        self.assertEqual('{"a":1,"b":2}', await registry.dispatch("small", {"x": "y"}))
        self.assertEqual("resource_limit", json.loads(
            await registry.dispatch("small", {"x": "longer than allowed"}))["status"])
        tiny = ToolDefinition("tiny", "Tiny tool", {}, handler=lambda r, a, s: "12345",
                              max_result=4)
        registry.register(tiny)
        self.assertEqual("tiny", tiny.display_name)
        self.assertEqual("resource_limit", json.loads(await registry.dispatch("tiny", {}))["status"])
        with self.assertRaises(ValueError):
            ToolDefinition("too_large", "Bad limit", {}, handler=lambda r, a, s: None, max_result=24001)

    async def test_custom_definition_registry_is_execution_local(self):
        definition = ToolDefinition("custom_only", "Custom tool", {},
                                    handler=lambda registry, args, session: "custom")
        custom = ToolRegistry(ToolContext(), definitions=iter([definition]))
        default = ToolRegistry(ToolContext())
        self.assertEqual(["custom_only"], [item.name for item in custom.enumerate()])
        self.assertEqual("custom", await custom.dispatch("custom_only", {}))
        self.assertEqual("unknown", json.loads(await custom.dispatch("web_search", {}))["status"])
        self.assertIsNone(default.lookup("custom_only"))
        with self.assertRaises(ValueError):
            ToolRegistry(ToolContext(), definitions=[definition, definition])
        with self.assertRaises(TypeError):
            ToolRegistry(ToolContext(), definitions=[object()])

    async def test_execution_local_context_and_legacy_allowed(self):
        class Fetch:
            async def fetch_text(self, session, url, allow_local=False):
                await asyncio.sleep(0)
                return "local={}".format(allow_local)

        service = Fetch()
        names = {"web_fetch"}
        local = ToolContext(names, webfetch=service, allow_local_web=True)
        names.clear()
        with self.assertRaises(FrozenInstanceError):
            local.allow_local_web = False
        public = ToolContext({"web_fetch"}, webfetch=service)
        denied = ToolContext(set(), webfetch=service)
        results = await asyncio.gather(*[
            ToolRegistry(ctx).dispatch("web_fetch", {"url": "http://localhost"})
            for ctx in (local, public, denied)])
        self.assertEqual(["local=True", "local=False"], results[:2])
        self.assertEqual("disabled", json.loads(results[2])["status"])


if __name__ == "__main__":
    unittest.main()
