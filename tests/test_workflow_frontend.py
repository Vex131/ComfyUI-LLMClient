import json
import copy
import unittest
from concurrent.futures import ThreadPoolExecutor

from core.workflow.workflow import WorkflowInspection, MAX_NODES, MAX_EDGES, MAX_BYTES


def fixture(modes=None):
    modes = modes or {}
    classes = ["LLMChat", "LLMPatternExtract", "CLIPTextEncode",
               "CheckpointLoaderSimple", "KSampler", "CheckpointLoaderSimple"]
    nodes = [{"id": i + 1, "type": cls, "mode": modes.get(i + 1, 0),
              "inputs": [], "outputs": [], "widgets_values": {}}
             for i, cls in enumerate(classes)]
    nodes[3]["widgets_values"] = ["base.safetensors"]
    nodes[5]["widgets_values"] = ["unrelated.safetensors"]
    def link(lid, src, slot, dst, name, typ):
        a, b = nodes[src - 1], nodes[dst - 1]
        while len(a["outputs"]) <= slot:
            a["outputs"].append({"type": "STRING", "links": []})
        a["outputs"][slot] = {"type": typ, "links": [lid]}
        b["inputs"].append({"name": name, "type": typ, "link": lid})
        return [lid, src, slot, dst, len(b["inputs"]) - 1, typ]
    links = [link(1, 1, 0, 2, "text_input", "STRING"),
             link(2, 2, 0, 3, "text", "STRING"),
             link(3, 3, 0, 5, "positive", "CONDITIONING"),
             link(4, 4, 0, 5, "model", "MODEL")]
    return {"nodes": nodes, "links": links}


def lora_fixture(modes=(0,)):
    """One shared LoRA with separately configured sampler relationships."""
    workflow = fixture({5: modes[0]})
    workflow["nodes"][3]["outputs"][0]["links"] = [4]
    workflow["links"][3] = [4, 4, 0, 7, 0, "MODEL"]
    workflow["nodes"].append({
        "id": 7, "type": "LoraLoaderModelOnly", "mode": 0,
        "widgets_values": {"lora_name": "shared.safetensors", "strength_model": 0.8},
        "inputs": [{"name": "model", "type": "MODEL", "link": 4}],
        "outputs": [{"type": "MODEL", "links": [5]}]})
    workflow["nodes"][4]["inputs"][1]["link"] = 5
    workflow["links"].append([5, 7, 0, 5, 1, "MODEL"])
    for nid, mode in enumerate(modes[1:], 8):
        positive, model = 2 * nid, 2 * nid + 1
        workflow["nodes"][2]["outputs"][0]["links"].append(positive)
        workflow["nodes"][6]["outputs"][0]["links"].append(model)
        workflow["nodes"].append({
            "id": nid, "type": "KSampler", "mode": mode, "widgets_values": {},
            "inputs": [{"name": "positive", "type": "CONDITIONING", "link": positive},
                       {"name": "model", "type": "MODEL", "link": model}],
            "outputs": []})
        workflow["links"].extend([[positive, 3, 0, nid, 0, "CONDITIONING"],
                                  [model, 7, 0, nid, 1, "MODEL"]])
    return workflow


class FrontendTests(unittest.TestCase):
    @staticmethod
    def active_graph():
        return {
            "1": {"class_type": "LLMChat", "inputs": {}},
            "2": {"class_type": "LLMPatternExtract", "inputs": {"text_input": ["1", 0]}},
            "3": {"class_type": "CLIPTextEncode", "inputs": {"text": ["2", 0]}},
            "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "base.safetensors"}},
            "5": {"class_type": "KSampler", "inputs": {"positive": ["3", 0], "model": ["4", 0]}},
        }

    def test_bypassed_branch_and_unrelated_loader(self):
        workflow = fixture({2: 4, 3: 4, 4: 4, 5: 4, 6: 4})
        view = WorkflowInspection({"1": {"class_type": "LLMChat", "inputs": {}}}, "1",
                                  frontend_workflow=workflow)
        result = view.inspect()
        self.assertEqual(result["inactive_visibility"], "available")
        self.assertEqual([m["filename"] for m in result["target_models"]], ["base.safetensors"])
        self.assertEqual(result["target_models"][0]["branch_status"], "bypassed")
        self.assertFalse(result["target_models"][0]["will_execute"])
        self.assertEqual(view.inspect({"section": "generation"})["samplers"][0]["id"], "5")

    def test_individual_inactive_nodes_respect_scope_and_privacy(self):
        for mode, status in ((4, "bypassed"), (2, "muted")):
            workflow = fixture({5: mode})
            workflow["nodes"][4]["widgets_values"] = {"steps": 22, "prompt": "PRIVATE"}
            prompt = {"1": {"class_type": "LLMChat", "inputs": {}}}
            view = WorkflowInspection(prompt, "1", frontend_workflow=workflow)
            for scope in ("related", "downstream", "workflow"):
                result = view.inspect({"section": "node", "node_id": 5, "scope": scope})
                self.assertEqual(result["status"], "resolved")
                self.assertEqual(result["scope"], scope)
                self.assertEqual(result["nodes"][0]["branch_status"], status)
                self.assertEqual(result["nodes"][0]["source"], "configured")
                self.assertIs(result["nodes"][0]["will_execute"], False)
                self.assertEqual(result["nodes"][0]["settings"]["steps"], 22)
                self.assertNotIn("PRIVATE", json.dumps(result))
            for node, scope in ((5, "upstream"), (6, "related"), (6, "downstream"),
                                (999, "workflow"), (999, "related")):
                self.assertEqual(view.inspect({"section": "node", "node_id": node,
                                               "scope": scope})["status"], "unavailable")
            self.assertEqual(view.inspect({"section": "node", "node_id": 6,
                                           "scope": "workflow"})["nodes"][0]["source"], "configured")
            self.assertEqual(view.inspect({"section": "node", "node_id": 5,
                                           "scope": "invalid"})["status"], "invalid_request")
            self.assertEqual(view.inspect({"section": "node", "node_id": []})["status"], "invalid_request")

    def test_executable_node_authority_and_scope(self):
        prompt = self.active_graph()
        prompt["5"]["inputs"]["steps"] = 11
        workflow = fixture({5: 4})
        workflow["nodes"][4]["widgets_values"] = {"steps": 99}
        view = WorkflowInspection(prompt, "1", frontend_workflow=workflow)
        node = view.inspect({"section": "node", "node_id": 5})["nodes"][0]
        self.assertEqual((node["source"], node["branch_status"], node["settings"]["steps"]),
                         ("execution", "active", 11))
        self.assertIsNone(node["will_execute"])
        prompt["5"]["inputs"].pop("model")
        for scope in ("related", "workflow"):
            detail = WorkflowInspection(prompt, "1", frontend_workflow=workflow).inspect(
                {"section": "node", "node_id": 5, "scope": scope})
            self.assertTrue(all(link["source"] == "execution" for link in detail["links"]))
            self.assertFalse(any(link["from"] == "4" for link in detail["links"]))
        # Frontend connectivity cannot grant access to an executable unrelated node.
        prompt["5"]["inputs"].pop("positive")
        restricted = WorkflowInspection(prompt, "1", frontend_workflow=workflow)
        self.assertEqual(restricted.inspect({"section": "node", "node_id": 5})["status"], "unavailable")

    def test_lora_relationships_and_public_annotations(self):
        prompt = self.active_graph()
        prompt["7"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": ["4", 0], "lora_name": "shared.safetensors", "strength_model": 0.8}}
        prompt["5"]["inputs"]["model"] = ["7", 0]
        view = WorkflowInspection(prompt, "1", frontend_workflow=lora_fixture((0, 4, 2)))
        summary = view.inspect()
        self.assertEqual(summary["sampler_count"], 1)
        self.assertEqual(summary["executable_sampler_count"], 1)
        self.assertEqual(summary["configured_sampler_count"], 2)
        self.assertEqual(summary["samplers"], ["5"])
        self.assertEqual(summary["configured_samplers"], ["8", "9"])
        for records in (summary["loras"], view.inspect({"section": "loras"})["loras"]):
            self.assertEqual([(r["source"], r["branch_status"], r["samplers"]) for r in records],
                             [("execution", "active", ["5"]),
                              ("configured", "bypassed", ["8"]),
                              ("configured", "muted", ["9"])])
        for section, key in (("summary", "generation"), ("models", "models"),
                             ("generation", "samplers"), ("prompting", "nodes"),
                             ("conditioning", "nodes"), ("topology", "nodes")):
            result = view.inspect({"section": section})
            for record in result[key]:
                self.assertIn(record["source"], ("execution", "configured"))
                self.assertIn(record["branch_status"], ("active", "bypassed", "muted", "unknown"))
                self.assertIsNot(record["will_execute"], True)

    def test_merged_truncation_and_sampler_counts(self):
        prompt = self.active_graph()
        view = WorkflowInspection(prompt, "1", frontend_workflow=lora_fixture((0,) + (4,) * 41))
        summary = view.inspect()
        self.assertTrue(summary["truncated"])
        self.assertEqual(summary["sampler_count"], 1)
        self.assertEqual(summary["configured_sampler_count"], 41)
        self.assertEqual(len(summary["configured_samplers"]), 40)
        self.assertLessEqual(len(summary["target_models"]), 8)
        for section in ("models", "loras", "generation", "prompting", "conditioning", "topology"):
            self.assertTrue(view.inspect({"section": section})["truncated"], section)

    def test_modes_and_unavailable(self):
        prompt = {"1": {"class_type": "LLMChat", "inputs": {}}}
        self.assertEqual(WorkflowInspection(prompt, "1").inspect()["inactive_visibility"], "unavailable")
        for node, mode, status in ((2, 4, "bypassed"), (3, 4, "bypassed"),
                                   (4, 4, "bypassed"), (5, 4, "bypassed"),
                                   (5, 2, "muted"), (5, 8, "unknown")):
            result = WorkflowInspection(prompt, "1", frontend_workflow=fixture({node: mode})).inspect()
            self.assertEqual(result["target_models"][0]["branch_status"], status)

    def test_bad_links_widgets_privacy_and_snapshot(self):
        prompt = {"1": {"class_type": "LLMChat", "inputs": {"prompt": "SECRET"}}}
        workflow = fixture({5: 4})
        workflow["nodes"][0]["title"] = "SECRET"
        view = WorkflowInspection(prompt, "1", frontend_workflow=workflow)
        workflow["nodes"][3]["widgets_values"][0] = "changed.safetensors"
        self.assertEqual(view.inspect()["target_models"][0]["filename"], "base.safetensors")
        self.assertNotIn("SECRET", json.dumps(view.inspect()))
        workflow["links"][3][3] = 6
        bad = WorkflowInspection(prompt, "1", frontend_workflow=workflow).inspect()
        self.assertEqual(bad["inactive_visibility"], "partial")
        self.assertEqual(bad["target_models"], [])
        converted = fixture({5: 4})
        converted["nodes"][3]["inputs"].append({"name": "ckpt_name", "widget": {"name": "ckpt_name"}})
        self.assertEqual(WorkflowInspection(prompt, "1", frontend_workflow=converted).inspect()["target_models"], [])
        oversized = {"nodes": [{}] * (MAX_NODES + 1), "links": []}
        self.assertEqual(WorkflowInspection(prompt, "1", frontend_workflow=oversized).inspect()["inactive_visibility"], "partial")

    def test_execution_authoritative_and_independent_snapshots(self):
        prompt = {
            "1": {"class_type": "LLMChat", "inputs": {}},
            "2": {"class_type": "LLMPatternExtract", "inputs": {"text_input": ["1", 0]}},
            "3": {"class_type": "CLIPTextEncode", "inputs": {"text": ["2", 0]}},
            "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "active.safetensors"}},
            "5": {"class_type": "KSampler", "inputs": {"positive": ["3", 0], "model": ["4", 0]}},
        }
        view = WorkflowInspection(prompt, "1", frontend_workflow=fixture({5: 4}))
        result = view.inspect()
        self.assertEqual([x["filename"] for x in result["target_models"]], ["active.safetensors"])
        self.assertIsNone(result["target_models"][0]["will_execute"])

        def snapshot(name):
            workflow = fixture({5: 4})
            workflow["nodes"][3]["widgets_values"] = [name]
            return WorkflowInspection({"1": prompt["1"]}, "1",
                                      frontend_workflow=workflow).inspect()["target_models"][0]["filename"]
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(list(pool.map(snapshot, ["a.safetensors", "b.safetensors"])),
                             ["a.safetensors", "b.safetensors"])

    def test_named_and_seed_widget_settings(self):
        workflow = fixture({5: 4})
        workflow["nodes"][4]["widgets_values"] = [123, "fixed", 25, 6.5, "euler", "normal", 0.8]
        view = WorkflowInspection({"1": {"class_type": "LLMChat", "inputs": {}}},
                                  "1", frontend_workflow=workflow)
        settings = view.inspect({"section": "generation"})["samplers"][0]["settings"]
        self.assertEqual((settings["seed"], settings["steps"]), (123, 25))
        workflow["nodes"][4]["widgets_values"] = {"steps": 33, "seed": 99, "prompt": "SECRET"}
        settings = WorkflowInspection({"1": {"class_type": "LLMChat", "inputs": {}}},
                                      "1", frontend_workflow=workflow).inspect({"section": "generation"})
        self.assertEqual(settings["samplers"][0]["settings"]["steps"], 33)
        self.assertNotIn("SECRET", json.dumps(settings))
        workflow["nodes"][3]["widgets_values_named"] = {"ckpt_name": "named.safetensors"}
        summary = WorkflowInspection({"1": {"class_type": "LLMChat", "inputs": {}}},
                                     "1", frontend_workflow=workflow).inspect()
        self.assertEqual(summary["target_models"][0]["filename"], "named.safetensors")
        self.assertEqual(summary["frontend_metadata"]["inactive_visibility"], "available")

    def test_shared_active_and_inactive_conditioning(self):
        workflow = fixture({5: 4})
        workflow["nodes"].append({"id": 7, "type": "KSampler", "mode": 0,
                                  "inputs": [{"name": "positive", "type": "CONDITIONING", "link": 5},
                                             {"name": "model", "type": "MODEL", "link": 6}],
                                  "outputs": [], "widgets_values": {}})
        workflow["nodes"][2]["outputs"][0]["links"].append(5)
        workflow["nodes"][3]["outputs"][0]["links"].append(6)
        workflow["links"].extend([[5, 3, 0, 7, 0, "CONDITIONING"], [6, 4, 0, 7, 1, "MODEL"]])
        prompt = {
            "1": {"class_type": "LLMChat", "inputs": {}},
            "2": {"class_type": "LLMPatternExtract", "inputs": {"text_input": ["1", 0]}},
            "3": {"class_type": "CLIPTextEncode", "inputs": {"text": ["2", 0]}},
            "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "base.safetensors"}},
            "7": {"class_type": "KSampler", "inputs": {"positive": ["3", 0], "model": ["4", 0]}},
        }
        view = WorkflowInspection(prompt, "1", frontend_workflow=workflow)
        result = view.inspect()
        self.assertEqual([x["source"] for x in result["target_models"]], ["execution", "configured"])
        self.assertEqual(result["target_models"][1]["consumer_node_ids"], ["5"])
        self.assertTrue(any(x.get("source") == "configured" for x in view.inspect({"section": "models"})["models"]))
        workflow["nodes"][4]["mode"] = 2
        muted = WorkflowInspection(prompt, "1", frontend_workflow=workflow).inspect()
        self.assertEqual(muted["target_models"][0]["branch_status"], "active")
        self.assertEqual(muted["target_models"][1]["branch_status"], "muted")

    def test_isolated_bypass_with_executable_sampler(self):
        for bypass in (3, 4):
            prompt = self.active_graph()
            if bypass == 4:
                prompt["8"] = {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "runtime.safetensors"}}
                prompt["5"]["inputs"]["model"] = ["8", 0]
                del prompt["4"]
            result = WorkflowInspection(prompt, "1", frontend_workflow=fixture({bypass: 4})).inspect()
            with self.subTest(bypass=bypass):
                self.assertEqual(result["target_models"][0]["source"], "execution")
                self.assertIsNone(result["target_models"][0]["will_execute"])
                configured = result["configured_target_models"]
                self.assertEqual(configured[0]["branch_status"], "bypassed")
                self.assertEqual(configured[0]["filename"], "base.safetensors")
                self.assertIsNone(configured[0]["will_execute"])

    def test_muted_shared_and_partial_execution(self):
        workflow = fixture({3: 2})
        prompt = self.active_graph()
        prompt.pop("3")
        prompt["5"]["inputs"].pop("positive")
        view = WorkflowInspection(prompt, "1", frontend_workflow=workflow)
        result = view.inspect()
        self.assertEqual(result["target_models"][0]["branch_status"], "muted")
        self.assertIsNone(result["target_models"][0]["will_execute"])
        self.assertEqual(result["target_models"][0]["source"], "configured")
        workflow = fixture({5: 2})
        view = WorkflowInspection({"1": prompt["1"]}, "1", frontend_workflow=workflow)
        self.assertFalse(view.inspect()["configured_target_models"][0]["will_execute"])

    def test_link_validation_matrix(self):
        prompt = {"1": {"class_type": "LLMChat", "inputs": {}}}
        for mutation in (
            lambda w: w["links"][3].__setitem__(0, 1),
            lambda w: w["links"][3].__setitem__(1, 999),
            lambda w: w["links"][3].__setitem__(2, 8),
            lambda w: w["links"][3].__setitem__(3, 999),
            lambda w: w["links"][3].__setitem__(4, 99),
            lambda w: w["links"][3].__setitem__(5, "CLIP"),
            lambda w: w["nodes"][4]["inputs"][1].__setitem__("link", 42),
            lambda w: w["nodes"][3]["outputs"][0].__setitem__("links", []),
            lambda w: w["nodes"][4]["inputs"].append(copy.deepcopy(w["nodes"][4]["inputs"][1])),
            lambda w: w["nodes"].append(copy.deepcopy(w["nodes"][3])),
            lambda w: w["links"].append([99, 4, 0, 5, 1, "MODEL"]),
            lambda w: w["links"][3].__setitem__(4, []),
        ):
            workflow = fixture({5: 4})
            mutation(workflow)
            result = WorkflowInspection(prompt, "1", frontend_workflow=workflow).inspect()
            self.assertEqual(result["inactive_visibility"], "partial")
            self.assertEqual(result["target_models"], [])

    def test_converted_named_and_custom_widgets_do_not_guess(self):
        prompt = {"1": {"class_type": "LLMChat", "inputs": {}}}
        workflow = fixture({5: 4})
        loader = workflow["nodes"][3]
        loader["widgets_values_named"] = {"ckpt_name": "misleading.safetensors"}
        loader["inputs"] = [{"name": "ckpt_name", "type": "STRING", "link": None,
                             "widget": {"name": "ckpt_name"}}]
        result = WorkflowInspection(prompt, "1", frontend_workflow=workflow).inspect()
        self.assertEqual(result["inactive_visibility"], "partial")
        self.assertEqual(result["target_models"], [])
        workflow = fixture({5: 4})
        workflow["nodes"][3]["type"] = "CustomLoader"
        workflow["nodes"][3]["widgets_values"] = ["misleading.safetensors", 20]
        schemas = {"CustomLoader": {"inputs": {"optional": "INT", "model_name": (["misleading.safetensors"],)},
                                    "outputs": ["MODEL"]}}
        result = WorkflowInspection(prompt, "1", schemas=schemas, frontend_workflow=workflow).inspect()
        self.assertEqual(result["target_models"], [])
        self.assertEqual(result["inactive_visibility"], "partial")

    def test_privacy_resources_and_subgraphs(self):
        prompt = {"1": {"class_type": "LLMChat", "inputs": {"prompt": "PRIVATE"}}}
        for filename in ("../PRIVATE.safetensors", "C:/PRIVATE.safetensors", "PRIVATE\nSECRET"):
            workflow = fixture({5: 4})
            workflow["nodes"][3]["widgets_values"] = [filename]
            view = WorkflowInspection(prompt, "1", frontend_workflow=workflow)
            for section in ("summary", "models", "generation", "loras", "prompting", "conditioning", "topology", "node"):
                data = json.dumps(view.inspect({"section": section}))
                self.assertNotIn("PRIVATE", data)
                self.assertNotIn("SECRET", data)
                self.assertLessEqual(len(data), MAX_BYTES)
        for workflow in ({"nodes": [{}] * (MAX_NODES + 1), "links": []},
                         {"nodes": [], "links": [[]] * (MAX_EDGES + 1)}):
            self.assertEqual(WorkflowInspection(prompt, "1", frontend_workflow=workflow).inspect()["inactive_visibility"], "partial")
        workflow = fixture({5: 4})
        workflow["definitions"] = {"subgraphs": [{"secret": "PRIVATE"}]}
        result = WorkflowInspection(prompt, "1", frontend_workflow=workflow).inspect()
        self.assertEqual(result["frontend_metadata"]["unsupported_features"], ["subgraphs"])
        self.assertEqual(result["inactive_visibility"], "partial")
        self.assertNotIn("PRIVATE", json.dumps(result))
        workflow = {"nodes": [{"id": 1, "type": "LLMChat"},
                              {"id": 9, "type": "12345678-1234-1234-1234-123456789abc"}], "links": []}
        result = WorkflowInspection(prompt, "1", frontend_workflow=workflow).inspect()
        self.assertEqual(result["frontend_metadata"]["unsupported_features"], ["subgraphs"])
        self.assertEqual(result["inactive_visibility"], "partial")

    def test_configured_profiles_and_section_paths(self):
        workflow = fixture({4: 4, 5: 4})
        workflow["nodes"][3]["widgets_values"] = ["wan2.2_high_noise.safetensors"]
        prompt = {"1": {"class_type": "LLMChat", "inputs": {}}}
        view = WorkflowInspection(prompt, "1", frontend_workflow=workflow)
        result = view.inspect()
        self.assertEqual(result["prompting_profiles"][0]["id"], "wan-2-2")
        self.assertEqual(result["prompting_profiles"][0]["branch_source"], "configured")
        self.assertEqual(view.inspect({"section": "prompting"})["profiles"][0]["id"], "wan-2-2")
        self.assertTrue(view.inspect({"section": "conditioning"})["paths"])
        self.assertTrue(view.inspect({"section": "topology"})["links"])
        self.assertEqual(view.inspect({"section": "generation"})["samplers"][0]["branch_status"], "bypassed")
        prompt["4"] = {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "runtime.safetensors"}}
        conflict = WorkflowInspection(prompt, "1", frontend_workflow=workflow).inspect()
        self.assertEqual(conflict["target_models"], [])
        self.assertEqual(conflict["prompting_profiles"], [])

    def test_configured_lora_strengths_and_status(self):
        workflow = fixture({5: 4})
        workflow["nodes"].append({"id": 7, "type": "LoraLoaderModelOnly", "mode": 4,
                                  "widgets_values_named": {"lora_name": "style.safetensors", "strength_model": 0.6},
                                  "inputs": [{"name": "model", "type": "MODEL", "link": 5}],
                                  "outputs": [{"type": "MODEL", "links": [4]}]})
        workflow["nodes"][3]["outputs"][0]["links"] = [5]
        workflow["links"][3][1] = 7
        workflow["links"].append([5, 4, 0, 7, 0, "MODEL"])
        prompt = {"1": {"class_type": "LLMChat", "inputs": {}}}
        view = WorkflowInspection(prompt, "1", frontend_workflow=workflow)
        lora = view.inspect({"section": "loras"})["loras"][0]
        self.assertEqual(lora["strengths"]["strength_model"], 0.6)
        self.assertEqual(lora["branch_status"], "bypassed")
        self.assertEqual(view.inspect()["loras"][0]["branch_status"], "bypassed")


if __name__ == "__main__":
    unittest.main()
