"""Contracts for the downloadable, reusable MOSS image-review example."""
import json
import unittest
from copy import deepcopy
from pathlib import Path


def _editor_scopes(graph):
    yield graph
    yield from graph.get("definitions", {}).get("subgraphs", [])


def _flatten_editor_graph(graph):
    """Resolve native subgraph boundaries without depending on a ComfyUI host."""
    definitions = {g["id"]: g for g in graph.get("definitions", {}).get("subgraphs", [])}
    leaves = []

    def scope(data, wrapper=None, parent=None):
        links = {}
        for link in data["links"]:
            if isinstance(link, list):
                key, origin, slot, target, input_slot, kind = link
                link = dict(id=key, origin_id=origin, origin_slot=slot,
                            target_id=target, target_slot=input_slot, type=kind)
            links[link["id"]] = link
        context = {"data": data, "nodes": {n["id"]: n for n in data["nodes"]},
                   "links": links, "wrapper": wrapper, "parent": parent, "children": {}}
        for node in data["nodes"]:
            if node["type"] in definitions:
                context["children"][node["id"]] = scope(definitions[node["type"]], node, context)
            else:
                leaves.append((node, context))
        return context

    scope(graph)

    def source(context, link_id):
        link = context["links"][link_id]
        origin, slot = link["origin_id"], link["origin_slot"]
        if origin == -10:
            parent_link = context["wrapper"]["inputs"][slot]["link"]
            return None if parent_link is None else source(context["parent"], parent_link)
        if origin in context["children"]:
            child = context["children"][origin]
            return source(child, child["data"]["outputs"][slot]["linkIds"][0])
        return origin, slot

    nodes = {}
    links = []
    for original, context in leaves:
        node = deepcopy(original)
        if node["id"] in nodes:
            raise AssertionError("This example must retain unique node IDs across its stages")
        nodes[node["id"]] = node
        for output in node["outputs"]:
            output["links"] = []
        for index, socket in enumerate(node["inputs"]):
            if socket["link"] is None:
                continue
            resolved = source(context, socket["link"])
            if resolved is None:  # Promoted widget with an unwired default.
                socket["link"] = None
                continue
            socket["link"] = len(links) + 1
            links.append([socket["link"], resolved[0], resolved[1], node["id"], index, socket["type"]])
    for key, origin, slot, _, _, _ in links:
        nodes[origin]["outputs"][slot]["links"].append(key)
    return {"nodes": list(nodes.values()), "links": links}


class ImageReviewLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "examples/advanced/image-review-loop.json"
        cls.raw = path.read_text(encoding="utf-8")
        cls.editor_graph = json.loads(cls.raw)
        cls.graph = _flatten_editor_graph(cls.editor_graph)
        cls.nodes = {n["id"]: n for n in cls.graph["nodes"]}
        cls.links = {link[0]: link for link in cls.graph["links"]}

    def one(self, kind):
        nodes = [n for n in self.nodes.values() if n["type"] == kind]
        self.assertEqual(len(nodes), 1, kind)
        return nodes[0]

    def source(self, node, input_name):
        socket = next(i for i in node["inputs"] if i["name"] == input_name)
        link = self.links[socket["link"]]
        parent, slot = self.nodes[link[1]], link[2]
        seen = set()
        while parent["type"] == "Reroute":
            self.assertNotIn(parent["id"], seen)
            seen.add(parent["id"])
            link = self.links[parent["inputs"][0]["link"]]
            parent, slot = self.nodes[link[1]], link[2]
        return parent["id"], slot

    def test_native_json_and_inherited_system_instructions(self):
        generates = [n for n in self.nodes.values() if n["type"] == "LLMGenerate"]
        self.assertEqual(len(generates), 2)
        planner = next(n for n in generates if n["widgets_values_named"]["system_prompt"])
        reviewer = next(n for n in generates if not n["widgets_values_named"]["system_prompt"])
        start = self.one("easy whileLoopStart")
        self.assertEqual(self.source(start, "initial_value0"), (planner["id"], 0))
        self.assertEqual(self.source(start, "initial_value1"), (planner["id"], 2))
        self.assertEqual(self.source(reviewer, "session"), (start["id"], 2))
        self.assertIn("LAST image", planner["widgets_values_named"]["system_prompt"])
        for node in generates:
            named = node["widgets_values_named"]
            self.assertEqual(named["output_format"], "json")
            self.assertEqual(node["widgets_values"][5], "json")
            schema = json.loads(named["json_schema"])
            self.assertEqual(set(schema["required"]), {"decision", "positive", "negative", "review"})
            self.assertEqual(schema["properties"]["decision"]["enum"], ["CONTINUE", "FINISH"])
            self.assertFalse(schema["additionalProperties"])
            self.assertFalse(named["memory"])
            self.assertEqual(named["sessions"], "")
            self.assertEqual(named["session_owner"], "")

    def test_batch_and_session_are_carried_between_iterations(self):
        start, end = self.one("easy whileLoopStart"), self.one("easy whileLoopEnd")
        batch, decode = self.one("easy batchAnything"), self.one("VAEDecode")
        reviewer = next(n for n in self.nodes.values()
                        if n["type"] == "LLMGenerate" and not n["widgets_values_named"]["system_prompt"])
        self.assertEqual(self.source(batch, "any_1"), (start["id"], 3))
        self.assertEqual(self.source(batch, "any_2"), (decode["id"], 0))
        self.assertEqual(self.source(reviewer, "image"), (batch["id"], 0))
        self.assertEqual(self.source(end, "initial_value0"), (reviewer["id"], 0))
        self.assertEqual(self.source(end, "initial_value1"), (reviewer["id"], 2))
        self.assertEqual(self.source(end, "initial_value2"), (batch["id"], 0))
        self.assertEqual(self.source(self.one("PreviewImage"), "images"), (end["id"], 2))
        self.assertEqual(self.source(self.one("LLMTextPreview"), "text"), (end["id"], 0))

    def test_subject_belongs_to_free_form_user_input_not_system_policy(self):
        generates = [n for n in self.nodes.values() if n["type"] == "LLMGenerate"]
        planner = next(n for n in generates if n["widgets_values_named"]["system_prompt"])
        reviewer = next(n for n in generates if not n["widgets_values_named"]["system_prompt"])
        system = planner["widgets_values_named"]["system_prompt"]
        request = planner["widgets_values_named"]["prompt"]
        self.assertEqual(planner["widgets_values"][0], system)
        self.assertEqual(planner["widgets_values"][1], request)
        self.assertEqual(reviewer["widgets_values"][1], reviewer["widgets_values_named"]["prompt"])
        self.assertIn("original user request", system)
        self.assertIn("free-form requests", system)
        self.assertIn("no candidate images", system)
        self.assertIn("original request", reviewer["widgets_values_named"]["prompt"])
        self.assertNotIn("INITIAL PLANNING", self.raw)
        for subject in ("scenery", "observatory", "alpine", "robot", "NIGHT SHIFT", "storybook"):
            with self.subTest(subject=subject):
                self.assertNotIn(subject, system)
                self.assertNotIn(subject, reviewer["widgets_values_named"]["prompt"])
        self.assertIn('sign above the door must read "NIGHT SHIFT"', request)
        self.assertIn("exactly three", request)
        self.assertFalse(request.startswith(("INITIAL", "PLAN:", "WRITE:")))

    def test_hard_cap_is_external_to_the_model(self):
        start, end = self.one("easy whileLoopStart"), self.one("easy whileLoopEnd")
        counter, cap = self.one("easy mathInt"), self.one("ComfyMathExpression")
        keyword, zero = self.one("StringCompare"), self.one("easy int")
        self.assertEqual(self.source(end, "flow"), (start["id"], 0))
        self.assertEqual(self.source(start, "initial_value3"), (zero["id"], 0))
        self.assertEqual(zero["widgets_values_named"]["value"], 0)
        self.assertEqual(self.source(counter, "a"), (start["id"], 4))
        self.assertEqual(counter["widgets_values_named"]["operation"], "add")
        self.assertEqual(counter["widgets_values_named"]["b"], 1)
        self.assertEqual(self.source(end, "initial_value3"), (counter["id"], 0))
        self.assertEqual(self.source(cap, "values.a"), (counter["id"], 0))
        self.assertEqual(self.source(cap, "values.b"), (keyword["id"], 0))
        self.assertEqual(self.source(end, "condition"), (cap["id"], 2))
        self.assertEqual(cap["widgets_values_named"]["expression"], "(a < 3) and b")
        named = keyword["widgets_values_named"]
        self.assertEqual((named["string_b"], named["mode"], named["case_sensitive"]),
                         ("CONTINUE", "Equal", True))
        decision = next(n for n in self.nodes.values()
                        if n["type"] == "LLMPatternExtract"
                        and n["widgets_values_named"]["patterns"] == "decision =")
        self.assertEqual(self.source(keyword, "string_a"), (decision["id"], 0))
        self.assertEqual(decision["widgets_values_named"]["on_missing"], "block")
        self.assertEqual(self.source(self.one("PreviewAny"), "source"), (end["id"], 3))

    def test_render_uses_moss_and_full_resolution_landscape(self):
        self.assertIn("MOSS-Image", self.one("UNETLoader")["widgets_values_named"]["unet_name"])
        self.assertEqual(self.one("CLIPLoader")["widgets_values_named"]["type"], "moss_image")
        latent = self.one("EmptyFlux2LatentImage")["widgets_values_named"]
        self.assertEqual((latent["width"], latent["height"], latent["batch_size"]), (1216, 832, 1))
        sampler = self.one("KSampler")["widgets_values_named"]
        self.assertEqual((sampler["steps"], sampler["cfg"], sampler["sampler_name"]), (50, 3, "euler"))

    def test_all_links_resolve_and_nodes_do_not_overlap(self):
        for link_id, origin, slot, target, input_slot, _ in self.links.values():
            with self.subTest(link=link_id):
                self.assertEqual(self.nodes[target]["inputs"][input_slot]["link"], link_id)
                self.assertIn(link_id, self.nodes[origin]["outputs"][slot]["links"])
        for scope in _editor_scopes(self.editor_graph):
            boxes = []
            for node in scope["nodes"]:
                x, y = node["pos"]
                w, h = node["size"]
                box = (x, y - 65, x + w, y + h + 25)
                for other_id, other in boxes:
                    with self.subTest(scope=scope.get("name", "overview"), nodes=(node["id"], other_id)):
                        self.assertFalse(box[0] < other[2] and box[2] > other[0]
                                         and box[1] < other[3] and box[3] > other[1])
                boxes.append((node["id"], box))

    def test_overview_has_expandable_stages_and_a_left_to_right_main_flow(self):
        definitions = self.editor_graph["definitions"]["subgraphs"]
        self.assertEqual(len(definitions), 2)
        render = next(g for g in definitions if any(n["type"] == "KSampler" for n in g["nodes"]))
        gate = next(g for g in definitions if any(n["type"] == "easy whileLoopEnd" for n in g["nodes"]))
        root = self.editor_graph["nodes"]
        stages = [
            next(n for n in root if n["type"] == "LLMGenerate" and n["widgets_values_named"]["system_prompt"]),
            next(n for n in root if n["type"] == "easy whileLoopStart"),
            next(n for n in root if n["type"] == render["id"]),
            next(n for n in root if n["type"] == "easy batchAnything"),
            next(n for n in root if n["type"] == "LLMGenerate" and not n["widgets_values_named"]["system_prompt"]),
            next(n for n in root if n["type"] == gate["id"]),
            next(n for n in root if n["type"] == "PreviewImage"),
        ]
        self.assertEqual([n["pos"][0] for n in stages], sorted(n["pos"][0] for n in stages))
        self.assertEqual(len({n["pos"][1] for n in stages}), 1)
        self.assertEqual(len(self.editor_graph["groups"]), 4)
        self.assertLessEqual(sum(n["type"] == "Reroute" for n in root), 12)

    def test_no_runtime_identity_or_remote_address_is_exported(self):
        self.assertNotIn("100.84.76.75", self.raw)
        self.assertNotIn("llm_session", self.raw)
        self.assertNotIn("created_at", self.raw)
        self.assertNotIn("ComfyUI_temp_", self.raw)
        self.assertEqual(self.one("LLMProvider")["widgets_values_named"]["base_url"],
                         "http://127.0.0.1:18086/v1")


if __name__ == "__main__":
    unittest.main()
