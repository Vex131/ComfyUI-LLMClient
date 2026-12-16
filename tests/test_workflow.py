import json
import unittest
from unittest.mock import patch

from core.workflow.workflow import WorkflowInspection, safe_filename


def node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.graph = {
            "1": node("LLMChat", prompt="PRIVATE PROMPT"),
            "2": node("LLMPatternExtract", text_input=["1", 0], patterns="PRIVATE PATTERN"),
            "3": node("CLIPTextEncode", text=["2", 4], clip=["5", 1]),
            "4": node("CheckpointLoaderSimple", ckpt_name="models/base.safetensors"),
            "5": node("LoraLoader", model=["4", 0], clip=["4", 1],
                      lora_name="style.safetensors", strength_model=0.8, strength_clip=0.5),
            "6": node("KSampler", model=["5", 0], positive=["3", 0], steps=20,
                      latent_image=["10", 0], seed=123),
            "7": node("CheckpointLoaderSimple", ckpt_name="other.safetensors"),
            "8": node("KSampler", model=["7", 0], latent_image=["6", 0], steps=99),
            "10": node("EmptyLatentImage", width=1024),
        }
        self.view = WorkflowInspection(self.graph, "1")

    def test_semantic_related_branch_and_private_values(self):
        summary = self.view.inspect()
        self.assertEqual(summary["samplers"], ["6"])
        models = self.view.inspect({"section": "models"})["models"]
        self.assertEqual([x["name"] for x in models if x["kind"] == "model"], ["models/base.safetensors"])
        self.assertEqual(models[0]["samplers"], ["6"])
        self.assertNotIn("PRIVATE", json.dumps(self.view.inspect({"section": "topology"})))
        self.assertNotIn("8", [x["id"] for x in self.view.inspect({"section": "generation"})["samplers"]])

    def test_lora_strength_and_application_order(self):
        self.graph["11"] = node("LoraLoaderModelOnly", model=["5", 0],
                                lora_name="second.safetensors", strength_model=0.3)
        self.graph["6"]["inputs"]["model"] = ["11", 0]
        view = WorkflowInspection(self.graph, "1")
        loras = view.inspect({"section": "loras"})["loras"]
        self.assertEqual([x["name"] for x in loras], ["style.safetensors", "second.safetensors"])
        self.assertEqual(loras[0]["strengths"]["strength_clip"], 0.5)

    def test_output_slot_and_latent_do_not_propagate(self):
        self.graph["3"]["inputs"]["text"] = ["1", 1]
        self.assertEqual(WorkflowInspection(self.graph, "1").inspect()["sampler_count"], 0)

    def test_safe_filenames_and_unresolved_links(self):
        self.assertEqual(safe_filename("MOSS-Image SFT"), "MOSS-Image SFT")
        for value in ("../secret", "C:/secret", "/secret", "a/b", "evil\ninstruction", "a\\b"):
            self.assertIsNone(safe_filename(value))
        self.graph["4"]["inputs"]["ckpt_name"] = ["7", 0]
        models = WorkflowInspection(self.graph, "1").inspect({"section": "models"})["models"]
        self.assertEqual(models[0]["name"], "unresolved")

    def test_scopes_validation_and_unavailable(self):
        self.assertEqual(WorkflowInspection().inspect(), {"schema_version": 1, "status": "unavailable"})
        self.assertIsNone(WorkflowInspection().fingerprint())
        self.assertEqual(self.view.inspect({"scope": "workflow"})["node_count"], 9)
        self.assertEqual(self.view.inspect({"scope": "upstream", "node_id": "4"})["status"], "invalid_request")
        self.assertEqual(self.view.inspect({"node_id": None})["status"], "resolved")
        for args in ({"section": []}, {"scope": {}}, {"bad": 1}, [], {"node_id": []}):
            self.assertEqual(self.view.inspect(args)["status"], "invalid_request")

    def test_fingerprint_only_sanitized_and_snapshot(self):
        before = self.view.fingerprint()
        self.graph["1"]["inputs"]["prompt"] = "another secret"
        self.assertEqual(before, WorkflowInspection(self.graph, "1").fingerprint())
        self.graph["6"]["inputs"]["steps"] = 21
        self.assertEqual(before, self.view.fingerprint())
        self.assertNotEqual(before, WorkflowInspection(self.graph, "1").fingerprint())

    def test_dynamic_prompt_and_cycle_bound(self):
        class Dynamic:
            def all_node_ids(self):
                return self_graph.keys()

            def get_node(self, key):
                return self_graph[key]

        self_graph = dict(self.graph)
        self_graph["1"] = node("LLMChat", text=["2", 0])
        view = WorkflowInspection(node_id="1", dynprompt=Dynamic())
        self.assertEqual(view.inspect()["samplers"], ["6"])
        self.assertLessEqual(len(json.dumps(view.inspect({"scope": "workflow", "section": "topology"}))), 18000)

    def test_typed_custom_nodes_are_inferred(self):
        self.graph["3"]["inputs"]["text"] = ["12", 0]
        self.graph["12"] = node("CustomTransform", source=["1", 0])
        schemas = {"CustomTransform": {"inputs": {"source": "STRING"}, "outputs": ["STRING"]}}
        view = WorkflowInspection(self.graph, "1", schemas=schemas)
        self.assertEqual(view.inspect()["samplers"], ["6"])
        nodes = view.inspect({"section": "prompting"})["nodes"]
        self.assertIn({"id": "12", "class_type": "CustomTransform", "confidence": "inferred",
                       "source": "execution", "branch_status": "active", "will_execute": None}, nodes)
        topology = view.inspect({"section": "topology"})
        self.assertTrue(all(link["input"] != "source" for link in topology["links"]))
        self.assertIn("typed_input", [link["input"] for link in topology["links"]])

    def test_advanced_guider_and_clip_branch(self):
        graph = {
            "1": node("LLMChat"),
            "2": node("CLIPTextEncode", text=["1", 0], clip=["3", 0]),
            "3": node("CLIPLoader", clip_name="encoder.safetensors"),
            "4": node("UNETLoader", unet_name="model.safetensors"),
            "5": node("CFGGuider", model=["4", 0], positive=["2", 0]),
            "6": node("SamplerCustomAdvanced", guider=["5", 0]),
        }
        view = WorkflowInspection(graph, "1")
        self.assertEqual(view.inspect()["samplers"], ["6"])
        entries = view.inspect({"section": "models"})["models"]
        self.assertEqual({x["name"] for x in entries}, {"encoder.safetensors", "model.safetensors"})
        self.assertTrue(all(x["samplers"] == ["6"] for x in entries))

    def test_filename_profile_is_explicitly_inferred(self):
        profile = {"id": "test", "name": "Test", "guidance": ["Guidance"]}
        with patch("core.workflow.workflow.match_profile", return_value=profile) as match:
            entry = self.view.inspect({"section": "models"})["models"][0]
        self.assertEqual(entry["profile"]["confidence"], "inferred")
        match.assert_called_once_with("models/base.safetensors", inferred=True)

    def test_metadata_hint_whitelist_and_snapshot(self):
        profile = {"id": "test", "name": "Test", "guidance": ["Guidance"]}
        def reader(category, filename):
            self.assertEqual(category, "checkpoints")
            return {"family_hint": "Test", "description": "SECRET INSTRUCTIONS"}
        with patch("core.workflow.workflow.match_profile", return_value=profile):
            view = WorkflowInspection(self.graph, "1", metadata_reader=reader)
            result = view.inspect({"section": "models"})
        self.assertEqual(result["models"][0]["profile"]["source"], "untrusted_asset_metadata")
        self.assertNotIn("SECRET", json.dumps(result))

    def test_bounded_snapshot_and_sections(self):
        graph = {str(i): node("Unknown", text=[str((i + 1) % 400), 0])
                 for i in range(400)}
        view = WorkflowInspection(graph, "0")
        self.assertEqual(len(view.nodes), 300)
        for section in ("summary", "models", "prompting", "conditioning", "loras",
                        "generation", "topology", "node"):
            result = view.inspect({"scope": "workflow", "section": section})
            self.assertEqual(result["schema_version"], 1)
            self.assertTrue(result["truncated"])
            self.assertLessEqual(len(json.dumps(result, ensure_ascii=True)), 18000)

    def test_status_and_profile_toggle(self):
        self.assertEqual(self.view.inspect()["status"], "resolved")
        self.graph["6"]["inputs"]["positive"] = ["3", 0]
        self.graph["4"]["inputs"]["ckpt_name"] = ["7", 0]
        self.assertEqual(WorkflowInspection(self.graph, "1").inspect()["status"], "unresolved")
        self.graph["4"]["inputs"]["ckpt_name"] = "../private"
        self.assertNotIn("private", json.dumps(WorkflowInspection(self.graph, "1").inspect({"section": "models"})))
        with patch("core.workflow.workflow.match_profile") as match:
            self.view.inspect({"section": "models", "include_profiles": False})
        match.assert_not_called()

    def test_class_schema_fallback(self):
        class Custom:
            RETURN_TYPES = ("STRING",)
            @classmethod
            def INPUT_TYPES(cls):
                return {"required": {"source": ("STRING",)}}
        self.graph["3"]["inputs"]["text"] = ["12", 0]
        self.graph["12"] = node("Custom", source=["1", 0])
        self.assertEqual(WorkflowInspection(self.graph, "1", schemas={"Custom": Custom}).inspect()["samplers"], ["6"])

    def test_invalid_output_slot_type_and_literal_arrays(self):
        graph = {"1": node("LLMChat"), "2": node("CLIPTextEncode", text=["1", 1]),
                 "3": node("KSampler", positive=["2", 0])}
        schemas = {"LLMChat": {"outputs": ["STRING"]}}
        self.assertEqual(WorkflowInspection(graph, "1", schemas=schemas).inspect()["sampler_count"], 0)
        graph["2"]["inputs"]["text"] = ["1", 0]
        schemas["LLMChat"]["outputs"] = ["IMAGE"]
        self.assertEqual(WorkflowInspection(graph, "1", schemas=schemas).inspect()["sampler_count"], 0)
        schemas["LLMChat"]["outputs"] = ["STRING"]
        schemas["CLIPTextEncode"] = {"inputs": {"text": (["1", "other"],)}, "outputs": ["CONDITIONING"]}
        self.assertEqual(WorkflowInspection(graph, "1", schemas=schemas).inspect()["sampler_count"], 0)

    def test_summary_encoders_dimensions_and_two_stage(self):
        self.graph["10"]["inputs"].update(width=1024, height=768, batch_size=2)
        view = WorkflowInspection(self.graph, "1")
        summary = view.inspect()
        self.assertEqual(summary["task"], "text_to_image")
        self.assertEqual(len(summary["target_models"]), 1)
        self.assertEqual(summary["encoders"][0]["filename"], "models/base.safetensors")
        self.assertEqual(summary["generation"][0]["dimensions"][0]["settings"]["width"], 1024)
        self.assertEqual(view.inspect({"section": "generation"})["task_evidence"][0]["node"], "10")
        self.assertEqual(summary["samplers"], ["6"])

    def test_video_dimensions_and_model_branch_roles(self):
        self.graph["10"] = node("EmptyLTXVLatentVideo", width=512, height=320, length=49, batch_size=1)
        self.graph["9"] = node("LTXVConditioning", positive=["3", 0], frame_rate=24)
        self.graph["6"]["inputs"]["positive"] = ["9", 0]
        schemas = {"LTXVConditioning": {"inputs": {"positive": "CONDITIONING"}, "outputs": ["CONDITIONING"]}}
        view = WorkflowInspection(self.graph, "1", schemas=schemas)
        gen = view.inspect({"section": "generation"})
        self.assertEqual(gen["task"], "text_to_video")
        dims = {x["id"]: x["settings"] for x in gen["samplers"][0]["dimensions"]}
        self.assertEqual(dims["10"]["length"], 49)
        self.assertEqual(dims["9"]["frame_rate"], 24)
        duration = gen["samplers"][0]
        self.assertAlmostEqual(duration["nominal_duration_seconds"], 49 / 24)
        self.assertEqual(duration["duration_evidence"], {
            "confidence": "derived_configured", "frame_count_node_ids": ["10"],
            "frame_rate_node_ids": ["9"],
        })
        paths = view.inspect({"section": "conditioning"})["paths"]
        self.assertTrue(any(p["role"] == "positive" for p in paths))

        self.graph["12"] = node("LTXVConditioning", positive=["9", 0], frame_rate=30)
        self.graph["6"]["inputs"]["positive"] = ["12", 0]
        conflict = WorkflowInspection(self.graph, "1", schemas=schemas).inspect({"section": "generation"})
        self.assertNotIn("nominal_duration_seconds", conflict["samplers"][0])
        self.graph["12"]["inputs"]["frame_rate"] = ["1", 0]
        dynamic = WorkflowInspection(self.graph, "1", schemas=schemas).inspect({"section": "generation"})
        self.assertNotIn("nominal_duration_seconds", dynamic["samplers"][0])

    def test_node_section_only_one_and_private_widgets(self):
        result = self.view.inspect({"section": "node", "node_id": "4"})
        self.assertEqual([n["id"] for n in result["nodes"]], ["4"])
        self.assertEqual(result["nodes"][0]["identities"]["ckpt_name"], "models/base.safetensors")
        self.assertNotIn("PRIVATE", json.dumps(self.view.inspect({"section": "node", "node_id": "1"})))
        self.assertEqual(self.view.inspect({"section": "models", "node_id": "4"})["status"], "invalid_request")

    def test_metadata_reads_only_related_and_bounded_cache(self):
        calls = []
        def reader(category, filename):
            calls.append((category, filename))
            return {}
        view = WorkflowInspection(self.graph, "1", metadata_reader=reader)
        self.assertEqual(calls, [])
        view.inspect({"section": "models"})
        view.inspect({"section": "models"})
        self.assertEqual(calls, [("checkpoints", "models/base.safetensors")])

    def test_relative_windows_model_names(self):
        self.graph["4"]["inputs"]["ckpt_name"] = r"folder\model.safetensors"
        self.assertEqual(WorkflowInspection(self.graph, "1").inspect({"section": "models"})["models"][0]["name"],
                         "folder/model.safetensors")
        for name in (r"\\server\model", r"C:\model", r"folder\..\model"):
            self.graph["4"]["inputs"]["ckpt_name"] = name
            self.assertEqual(WorkflowInspection(self.graph, "1").inspect({"section": "models"})["models"][0]["name"],
                             "unresolved")

    def test_gguf_registry_and_custom_patch_confidence(self):
        self.graph["4"] = node("UnetLoaderGGUF", unet_name="test.gguf")
        self.graph["12"] = node("CustomModelPatch", model=["4", 0])
        self.graph["5"]["inputs"]["model"] = ["12", 0]
        schemas = {"CustomModelPatch": {"inputs": {"model": "MODEL"}, "outputs": ["MODEL"]}}
        models = WorkflowInspection(self.graph, "1", schemas=schemas).inspect({"section": "models"})["models"]
        self.assertEqual(models[0]["name"], "test.gguf")
        self.assertEqual(models[0]["confidence"], "inferred")

    def test_two_branches_not_ambiguous_but_model_switch_is(self):
        self.graph["8"]["inputs"]["positive"] = ["3", 0]
        view = WorkflowInspection(self.graph, "1")
        summary = view.inspect()
        self.assertEqual(summary["status"], "resolved")
        self.assertEqual({x["filename"] for x in summary["target_models"]},
                         {"models/base.safetensors", "other.safetensors"})
        self.graph["12"] = node("ModelSwitch", first=["5", 0], second=["7", 0])
        self.graph["6"]["inputs"]["model"] = ["12", 0]
        schemas = {"ModelSwitch": {"inputs": {"first": "MODEL", "second": "MODEL"}, "outputs": ["MODEL"]}}
        self.assertEqual(WorkflowInspection(self.graph, "1", schemas=schemas).inspect()["status"], "ambiguous")

    def test_prompting_profiles_include_sources_and_revision(self):
        profile = {"id": "test", "name": "Test", "guidance": ["Guidance"],
                   "sources": ["https://example.com"], "revision": "1"}
        with patch("core.workflow.workflow.match_profile", return_value=profile):
            result = self.view.inspect({"section": "prompting"})
        self.assertEqual(result["profiles"][0]["sources"], ["https://example.com"])
        self.assertEqual(result["profiles"][0]["revision"], "1")

    def test_generation_profiles_ignore_encoder_and_deduplicate_branches(self):
        graph = {
            "1": node("LLMChat"),
            "2": node("CLIPTextEncode", text=["1", 0], clip=["3", 1]),
            "3": node("CheckpointLoaderSimple", ckpt_name="moss_image.safetensors"),
            "4": node("UNETLoader", unet_name="wan2.2_high_noise.safetensors"),
            "5": node("KSampler", positive=["2", 0], model=["4", 0]),
            "6": node("UNETLoader", unet_name="wan2.2_low_noise.safetensors"),
            "7": node("KSampler", positive=["2", 0], model=["6", 0]),
        }
        for encoder in (node("CheckpointLoaderSimple", ckpt_name="moss_image.safetensors"),
                        node("CLIPLoader", clip_name="moss_image.safetensors")):
            graph["3"] = encoder
            graph["2"]["inputs"]["clip"] = ["3", 1 if encoder["class_type"] == "CheckpointLoaderSimple" else 0]
            view = WorkflowInspection(graph, "1")
            summary = view.inspect()
            profiles = view.inspect({"section": "prompting"})["profiles"]
            self.assertEqual([p["id"] for p in summary["prompting_profiles"]], ["wan-2-2"])
            self.assertEqual([p["id"] for p in profiles], ["wan-2-2"])
            self.assertEqual({m["filename"] for m in summary["target_models"]},
                             {"wan2.2_high_noise.safetensors", "wan2.2_low_noise.safetensors"})
            graph["8"] = node("UNETLoader", unet_name="moss_image.safetensors")
            graph["9"] = node("KSampler", model=["8", 0])
            workflow = WorkflowInspection(graph, "1").inspect({"section": "prompting", "scope": "workflow"})
            self.assertEqual([p["id"] for p in workflow["profiles"]], ["wan-2-2"])

    def test_output_cap_marks_truncated(self):
        graph = {"0": node("LLMChat")}
        graph.update({str(i): node("CLIPTextEncode", text=["0", 0]) for i in range(1, 60)})
        result = WorkflowInspection(graph, "0").inspect({"section": "topology"})
        self.assertTrue(result["truncated"])
        self.assertEqual(len(result["nodes"]), 40)

    def test_metadata_io_budget(self):
        calls = []
        graph = {"0": node("LLMChat")}
        graph.update({str(i): node("CheckpointLoaderSimple", ckpt_name=f"model{i}.safetensors")
                      for i in range(1, 50)})
        view = WorkflowInspection(graph, "0", metadata_reader=lambda c, n: calls.append((c, n)) or {})
        for _ in range(2):
            view.inspect({"section": "models", "scope": "workflow"})
        self.assertEqual(len(calls), 32)

    def test_checkpoint_only_clip_and_split_lora_channels(self):
        graph = {"1": node("LLMChat"),
                 "2": node("CLIPTextEncode", text=["1", 0], clip=["5", 1]),
                 "3": node("UNETLoader", unet_name="unet.safetensors"),
                 "4": node("CheckpointLoaderSimple", ckpt_name="encoder.safetensors"),
                 "5": node("LoraLoader", clip=["4", 1], model=["3", 0], lora_name="clip.safetensors"),
                 "6": node("KSampler", positive=["2", 0], model=["7", 0], start_at_step=4, end_at_step=15),
                 "7": node("LoraLoaderModelOnly", model=["3", 0], lora_name="model.safetensors")}
        view = WorkflowInspection(graph, "1")
        summary = view.inspect()
        self.assertEqual([m["filename"] for m in summary["target_models"]], ["unet.safetensors"])
        self.assertEqual(summary["target_models"][0]["category"], "diffusion_models")
        self.assertEqual(summary["target_models"][0]["stages"][0]["start_at_step"], 4)
        self.assertEqual(summary["encoders"][0]["filename"], "encoder.safetensors")
        workflow_summary = view.inspect({"scope": "workflow"})
        self.assertEqual([m["filename"] for m in workflow_summary["target_models"]], ["unet.safetensors"])
        loras = {m["name"]: m for m in view.inspect({"section": "loras"})["loras"]}
        self.assertEqual(loras["clip.safetensors"]["application_order_by_channel"]["clip"], {"6": 1})
        self.assertEqual(loras["clip.safetensors"]["application_order_by_channel"]["model"], {})
        self.assertEqual(loras["model.safetensors"]["application_order_by_channel"]["model"], {"6": 1})

    def test_setting_and_unknown_widget_privacy(self):
        graph = {"1": node("LLMChat"), "2": node("CLIPTextEncode", text=["1", 0]),
                 "3": node("KSampler", positive=["2", 0], cfg="Bearer SECRET", steps="sk-PRIVATE",
                           sampler_name="PRIVATE", scheduler="Bearer SECRET", noise_seed=17),
                 "4": node("Unknown", model_name="private_account_identifier", seed="api_token_secret")}
        view = WorkflowInspection(graph, "1")
        data = json.dumps([view.inspect({"section": "node", "node_id": "3"}),
                           view.inspect({"section": "node", "scope": "workflow", "node_id": "4"}),
                           view.inspect({"section": "generation"}), view.inspect({"scope": "workflow", "section": "models"})])
        for secret in ("SECRET", "PRIVATE", "private_account_identifier", "api_token_secret"):
            self.assertNotIn(secret, data)
        self.assertIn('"noise_seed": 17', data)
        self.assertNotIn("seed", self.view.inspect({"section": "node", "scope": "workflow", "node_id": "4"})["nodes"][0]["settings"])

    def test_node_scope_boundaries(self):
        for scope in ("related", "upstream", "downstream"):
            result = self.view.inspect({"section": "node", "scope": scope, "node_id": "7"})
            self.assertEqual(result["status"], "unavailable")
        self.assertEqual(self.view.inspect({"section": "node", "scope": "workflow", "node_id": "7"})["status"],
                         "resolved")

    def test_node_links_stay_inside_selected_scope(self):
        for scope, node_id in (("related", "6"), ("upstream", "1"), ("downstream", "3")):
            topology = self.view.inspect({"scope": scope, "section": "topology"})
            selected = {item["id"] for item in topology["nodes"]}
            detail = self.view.inspect({"scope": scope, "section": "node", "node_id": node_id})
            self.assertEqual(detail["status"], "resolved")
            self.assertTrue(all(link["from"] in selected and link["to"] in selected
                                for link in detail["links"]))
        upstream = self.view.inspect({"scope": "upstream", "section": "node", "node_id": "1"})
        self.assertEqual(upstream["links"], [])

    def test_unknown_prompt_path_marks_inferred(self):
        self.graph["3"]["inputs"]["text"] = ["12", 0]
        self.graph["12"] = node("PrivateTransform", source=["1", 0])
        schemas = {"PrivateTransform": {"inputs": {"source": "STRING"}, "outputs": ["STRING"]}}
        summary = WorkflowInspection(self.graph, "1", schemas=schemas).inspect()
        self.assertEqual(summary["target_models"][0]["confidence"], "inferred")
        self.assertEqual(summary["target_models"][0]["evidence"][0]["sampler"], "6")

    def test_request_limit_counts_public_only(self):
        view = WorkflowInspection(self.graph, "1")
        for _ in range(32):
            self.assertEqual(view.inspect()["status"], "resolved")
        self.assertEqual(view.inspect()["reason"], "inspection limit reached")

    def test_custom_lora_filename_combo_safe_order(self):
        self.graph["12"] = node("CustomLora", model=["4", 0], lora_name="lora.safetensors")
        self.graph["6"]["inputs"]["model"] = ["12", 0]
        schemas = {"CustomLora": {"inputs": {"model": "MODEL", "lora_name": (["lora.safetensors"],)},
                                  "outputs": ["MODEL"]}}
        result = WorkflowInspection(self.graph, "1", schemas=schemas).inspect({"section": "loras"})["loras"]
        entry = next(x for x in result if x["id"] == "12")
        self.assertEqual(entry["application_order"]["6"], 1)

    def test_linked_numeric_setting_unresolved(self):
        self.graph["6"]["inputs"]["steps"] = ["7", 0]
        result = WorkflowInspection(self.graph, "1").inspect({"section": "generation"})
        self.assertEqual(result["samplers"][0]["settings"]["steps"], "unresolved")

    def test_missing_model_identity_reports_each_affected_sampler(self):
        graph = {
            "1": node("LLMChat"),
            "2": node("CLIPTextEncode", text=["1", 0], clip=["3", 1]),
            "3": node("CheckpointLoaderSimple", ckpt_name="encoder.safetensors"),
            "4": node("KSampler", positive=["2", 0]),
            "5": node("UnknownLoader", private_model_selector="SECRET"),
        }
        for model_input in (None, ["5", 0]):
            if model_input is None:
                graph["4"]["inputs"].pop("model", None)
            else:
                graph["4"]["inputs"]["model"] = model_input
            result = WorkflowInspection(graph, "1").inspect()
            self.assertEqual(result["status"], "unresolved")
            self.assertEqual(result["target_models"], [])
            self.assertEqual(result["unresolved"], [
                {"sampler": "4", "reason": "generation model not resolved"}])
            self.assertNotIn("SECRET", json.dumps(result))

    def test_missing_loader_filename_and_partial_branches(self):
        graph = {
            "1": node("LLMChat"), "2": node("CLIPTextEncode", text=["1", 0]),
            "3": node("UNETLoader"),
            "4": node("KSampler", positive=["2", 0], model=["3", 0]),
        }
        result = WorkflowInspection(graph, "1").inspect()
        self.assertEqual(result["status"], "unresolved")
        self.assertEqual(result["unresolved"][0]["sampler"], "4")
        graph["5"] = node("UNETLoader", unet_name="known.safetensors")
        graph["6"] = node("KSampler", positive=["2", 0], model=["5", 0])
        result = WorkflowInspection(graph, "1").inspect()
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["unresolved"][0]["sampler"], "4")
        self.assertEqual(result["target_models"][0]["filename"], "known.safetensors")

    def test_projection_cap_marks_truncated(self):
        graph = {"1": node("LLMChat"), "2": node("CLIPTextEncode", text=["1", 0]),
                 "3": node("KSampler", positive=["2", 0])}
        graph["3"]["inputs"].update({f"irrelevant_{i}": i for i in range(257)})
        result = WorkflowInspection(graph, "1").inspect()
        self.assertTrue(result["truncated"])
        self.assertEqual(result["status"], "unresolved")

    def test_classify_image_and_video_from_links(self):
        self.graph["11"] = node("LoadImage", image="SECRET")
        for cls, expected in (("VAEEncode", "image_to_image"), ("VAEEncodeForInpaint", "inpainting")):
            self.graph["10"] = node(cls, pixels=["11", 0])
            self.assertEqual(WorkflowInspection(self.graph, "1").inspect()["task"], expected)
        for cls, kwargs, expected in (
                ("WanImageToVideo", {}, "text_to_video"),
                ("WanImageToVideo", {"start_image": ["11", 0]}, "image_to_video"),
                ("WanFirstLastFrameToVideo", {"start_image": ["11", 0], "end_image": ["11", 0]},
                 "first_last_frame_video")):
            self.graph["10"] = node(cls, **kwargs)
            self.graph["6"]["inputs"]["latent_image"] = ["10", 2]
            result = WorkflowInspection(self.graph, "1").inspect()
            self.assertEqual(result["task"], expected)
            self.assertNotIn("SECRET", json.dumps(result))


if __name__ == "__main__":
    unittest.main()
