"""Bounded, privacy-preserving views of an execution prompt.

Only an allowlisted projection is retained. Schema mappings can contain Comfy
node classes or dictionaries with ``inputs`` and ``outputs`` type mappings.
"""
import hashlib
import itertools
import json
import math
import re
import sys
from collections import deque

from .workflow_profiles import match_profile, profiles_revision

MAX_NODES = 300
MAX_EDGES = 800
MAX_DEPTH = 20
MAX_RESULTS = 40
MAX_BYTES = 18000
SECTIONS = frozenset(("summary", "models", "prompting", "conditioning", "loras",
                      "generation", "topology", "node"))
SCOPES = frozenset(("related", "upstream", "downstream", "workflow"))
SAFE_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,80}$")
SAFE_NAME = re.compile(r"^[A-Za-z0-9_ .+()/-]{1,200}$")
SAFE_CLASS = re.compile(r"^[A-Za-z0-9_.-]{1,100}$")
MODEL_KEYS = frozenset(("ckpt_name", "unet_name", "model_name", "clip_name",
                        "clip_name1", "clip_name2", "clip_name3", "vae_name",
                        "lora_name", "diffusion_model", "vae_name1"))
SETTING_KEYS = frozenset(("steps", "cfg", "sampler_name", "scheduler", "denoise",
                          "seed", "noise_seed", "add_noise", "start_at_step",
                          "end_at_step", "return_with_leftover_noise", "guidance",
                          "strength_model", "strength_clip", "stop_at_clip_layer"))
INTEGER_SETTINGS = frozenset(("steps", "seed", "noise_seed", "start_at_step",
                              "end_at_step", "stop_at_clip_layer"))
FLOAT_SETTINGS = frozenset(("cfg", "denoise", "guidance", "strength_model", "strength_clip"))
CHOICE_SETTINGS = {
    "add_noise": frozenset(("enable", "disable")),
    "return_with_leftover_noise": frozenset(("enable", "disable")),
    "scheduler": frozenset(("normal", "karras", "exponential", "sgm_uniform", "simple",
                            "ddim_uniform", "beta", "linear_quadratic", "kl_optimal")),
    "sampler_name": frozenset(("euler", "euler_ancestral", "heun", "heunpp2", "dpm_2",
                               "dpm_2_ancestral", "lms", "dpm_fast", "dpm_adaptive",
                               "dpmpp_2s_ancestral", "dpmpp_sde", "dpmpp_sde_gpu",
                               "dpmpp_2m", "dpmpp_2m_sde", "dpmpp_2m_sde_gpu",
                               "dpmpp_3m_sde", "dpmpp_3m_sde_gpu", "ddim", "uni_pc",
                               "uni_pc_bh2", "deis", "res_multistep", "res_multistep_ancestral",
                               "gradient_estimation", "er_sde", "seeds_2", "seeds_3")),
}
EDGE_KEYS = frozenset(("model", "clip", "vae", "positive", "negative", "conditioning",
                       "conditioning_to", "conditioning_from", "text", "text_input",
                       "guider", "sampler", "sigmas", "noise", "latent_image",
                       "samples", "image", "images", "pixels", "start_image", "end_image"))
FLOW_TYPES = frozenset(("STRING", "CONDITIONING"))
MODEL_TYPES = frozenset(("MODEL", "CLIP", "GUIDER"))
MODEL_NODES = {
    "CheckpointLoaderSimple": ("ckpt_name",),
    "CheckpointLoader": ("ckpt_name",),
    "UNETLoader": ("unet_name",),
    "DiffusionModelLoader": ("unet_name",),
    "CLIPLoader": ("clip_name",),
    "DualCLIPLoader": ("clip_name1", "clip_name2"),
    "TripleCLIPLoader": ("clip_name1", "clip_name2", "clip_name3"),
    "LoraLoader": ("lora_name",),
    "LoraLoaderModelOnly": ("lora_name",),
    # Adapter registry: add only node classes with known input semantics.
    "UnetLoaderGGUF": ("unet_name",),
    "UNETLoaderGGUF": ("unet_name",),
    "CLIPLoaderGGUF": ("clip_name",),
    "DualCLIPLoaderGGUF": ("clip_name1", "clip_name2"),
    "VAELoader": ("vae_name",),
}
KNOWN_OUTPUTS = {
    "LLMPatternExtract": ("STRING",) * 12,
    "CheckpointLoaderSimple": ("MODEL", "CLIP", "VAE"),
    "CheckpointLoader": ("MODEL", "CLIP", "VAE"),
    "UNETLoader": ("MODEL",), "DiffusionModelLoader": ("MODEL",),
    "UnetLoaderGGUF": ("MODEL",), "UNETLoaderGGUF": ("MODEL",),
    "CLIPLoader": ("CLIP",), "DualCLIPLoader": ("CLIP",),
    "TripleCLIPLoader": ("CLIP",), "CLIPLoaderGGUF": ("CLIP",),
    "DualCLIPLoaderGGUF": ("CLIP",), "VAELoader": ("VAE",),
    "LoraLoader": ("MODEL", "CLIP"), "LoraLoaderModelOnly": ("MODEL",),
    "CLIPTextEncode": ("CONDITIONING",), "CFGGuider": ("GUIDER",),
    "KSampler": ("LATENT",), "KSamplerAdvanced": ("LATENT",),
    "SamplerCustom": ("LATENT",), "SamplerCustomAdvanced": ("LATENT", "LATENT"),
    "EmptyLatentImage": ("LATENT",),
    "SVD_img2vid_Conditioning": ("CONDITIONING", "CONDITIONING", "LATENT"),
    "LTXVConditioning": ("CONDITIONING", "CONDITIONING"),
    "WanImageToVideo": ("CONDITIONING", "CONDITIONING", "LATENT"),
    "WanFirstLastFrameToVideo": ("CONDITIONING", "CONDITIONING", "LATENT"),
    "VAEEncode": ("LATENT",), "VAEEncodeForInpaint": ("LATENT",),
    "LoadImage": ("IMAGE", "MASK"),
}
INPUT_TYPES = {"model": "MODEL", "clip": "CLIP", "vae": "VAE", "guider": "GUIDER",
               "positive": "CONDITIONING", "negative": "CONDITIONING",
               "conditioning": "CONDITIONING", "conditioning_to": "CONDITIONING",
               "conditioning_from": "CONDITIONING", "text": "STRING", "text_input": "STRING",
               "latent_image": "LATENT", "samples": "LATENT", "image": "IMAGE", "images": "IMAGE",
               "pixels": "IMAGE", "start_image": "IMAGE", "end_image": "IMAGE"}
DIMENSION_KEYS = frozenset(("width", "height", "batch_size", "length", "num_frames", "frame_rate", "fps", "duration"))
DIMENSION_NODES = {
    "EmptyLatentImage": "image", "EmptySD3LatentImage": "image",
    "EmptyLatentVideo": "video", "EmptyHunyuanLatentVideo": "video",
    "EmptyMochiLatentVideo": "video", "EmptyLTXVLatentVideo": "video",
    "LTXVConditioning": "video", "SVD_img2vid_Conditioning": "video",
    "WanImageToVideo": "video", "WanFirstLastFrameToVideo": "video", "EmptyWanLatentVideo": "video",
}
SAMPLERS = frozenset(("KSampler", "KSamplerAdvanced", "SamplerCustom",
                      "SamplerCustomAdvanced"))
ENCODERS = frozenset(("CLIPTextEncode", "CLIPTextEncodeSDXL", "CLIPTextEncodeSDXLRefiner"))
MODEL_PATCHES = frozenset(("CFGGuider", "BasicGuider", "ModelSamplingDiscrete",
                           "ModelSamplingContinuousEDM", "ModelSamplingSD3",
                           "ModelSamplingAuraFlow", "ModelSamplingFlux", "CLIPSetLastLayer"))
FLOW_NODES = ENCODERS | SAMPLERS | frozenset(("LLMPatternExtract", "CFGGuider", "BasicGuider",
                                             "ConditioningCombine", "ConditioningConcat",
                                             "ConditioningAverage", "ConditioningSetArea",
                                             "ConditioningSetMask", "LTXVConditioning",
                                             "SVD_img2vid_Conditioning", "WanImageToVideo", "WanFirstLastFrameToVideo"))
SAMPLER_SETTINGS = frozenset(("steps", "cfg", "sampler_name", "scheduler", "denoise",
                              "seed", "noise_seed", "add_noise", "start_at_step",
                              "end_at_step", "return_with_leftover_noise"))
SETTINGS_BY_NODE = {name: SAMPLER_SETTINGS for name in SAMPLERS}
SETTINGS_BY_NODE.update({
    "LoraLoader": frozenset(("strength_model", "strength_clip")),
    "LoraLoaderModelOnly": frozenset(("strength_model",)),
    "RandomNoise": frozenset(("noise_seed",)),
    "KSamplerSelect": frozenset(("sampler_name",)),
    "BasicScheduler": frozenset(("scheduler", "steps", "denoise")),
    "KarrasScheduler": frozenset(("steps",)),
    "ExponentialScheduler": frozenset(("steps",)),
    "SDTurboScheduler": frozenset(("steps", "denoise")),
    "AlignYourStepsScheduler": frozenset(("steps", "denoise")),
    "CFGGuider": frozenset(("cfg",)),
    "FluxGuidance": frozenset(("guidance",)),
    "CLIPSetLastLayer": frozenset(("stop_at_clip_layer",)),
})


def _id(value):
    value = str(value)
    return value if SAFE_ID.fullmatch(value) else None


def _filename(value):
    if not isinstance(value, str):
        return None
    value = value.replace("\\", "/")
    if not SAFE_NAME.fullmatch(value):
        return None
    if value.startswith("/") or any(part in ("", ".", "..") for part in value.split("/")):
        return None
    return value


def safe_filename(value):
    """Sanitize an optional user-supplied model label, not a filesystem path."""
    name = _filename(value)
    return name if name and "/" not in name else None


def _type(value):
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    return value.upper() if isinstance(value, str) and re.fullmatch(r"[A-Za-z_]{1,40}", value) else None


def _schema(schema):
    if isinstance(schema, dict):
        inputs = schema.get("inputs", {})
        outputs = schema.get("outputs", ())
    else:
        inputs = {}
        try:
            groups = schema.INPUT_TYPES()
            for group in ("required", "optional"):
                inputs.update(groups.get(group, {}))
        except (AttributeError, TypeError, ValueError):
            pass
        outputs = getattr(schema, "RETURN_TYPES", ())
    if not isinstance(inputs, dict):
        inputs = {}
    if isinstance(outputs, dict):
        outputs = list(outputs.values())
    if not isinstance(outputs, (list, tuple)):
        outputs = ()
    combos = {k: tuple(itertools.islice(v[0], 256)) for k, v in inputs.items()
              if isinstance(v, (list, tuple)) and v and isinstance(v[0], (list, tuple))}
    return ({k: ("LITERAL_ARRAY" if isinstance(v, (list, tuple)) and v
                  and isinstance(v[0], (list, tuple)) else _type(v)) for k, v in inputs.items()
             if isinstance(k, str) and SAFE_CLASS.fullmatch(k)},
            [_type(v) for v in outputs[:32]], combos)


def _link(value):
    if (isinstance(value, (list, tuple)) and len(value) == 2
            and _id(value[0]) and isinstance(value[1], int)
            and not isinstance(value[1], bool) and 0 <= value[1] < 128):
        return (_id(value[0]), value[1])
    return None


def _value(key, value):
    if key in INTEGER_SETTINGS:
        return value if isinstance(value, int) and not isinstance(value, bool) and abs(value) <= 10**18 else None
    if key in FLOAT_SETTINGS:
        return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and abs(value) <= 10**18 else None
    if key in CHOICE_SETTINGS:
        if isinstance(value, bool) and key in ("add_noise", "return_with_leftover_noise"):
            return value
        return value if isinstance(value, str) and value in CHOICE_SETTINGS[key] else None
    return None


def _generation_profiles(models, samplers):
    """Return unique profiles backed by a relevant generation-model branch."""
    seen, profiles = set(), []
    for model in models:
        profile = model.get("profile")
        if (model.get("kind") != "model" or not profile
                or not any(s in samplers for s in model.get("samplers", ()))):
            continue
        identity = (profile.get("id"), profile.get("revision"))
        if identity not in seen:
            seen.add(identity)
            profiles.append(profile)
    return profiles


class WorkflowInspection:
    """An execution-local sanitized snapshot; never retains the supplied prompt.

    Optional ``metadata_reader(category, filename)`` returns a mapping with
    ``family_hint``; the hint is untrusted and matched only against curated aliases.
    """

    def __init__(self, prompt=None, node_id=None, dynprompt=None, schemas=None, metadata_reader=None,
                 frontend_workflow=None):
        self.node_id = _id(node_id) if node_id is not None else None
        self.nodes = {}
        self.edges = []
        self.truncated = False
        self.available = False
        self._metadata_reader = metadata_reader if callable(metadata_reader) else None
        self._metadata_cache = {}
        self._requests = 0
        self.configured = None
        self.inactive_visibility = "unavailable"
        self.unsupported_features = []
        if schemas is None:
            schemas = getattr(sys.modules.get("nodes"), "NODE_CLASS_MAPPINGS", {})
        if not isinstance(schemas, dict):
            schemas = {}
        if frontend_workflow is not None:
            from .workflow_frontend import has_subgraphs, project_frontend
            if has_subgraphs(frontend_workflow, schemas):
                self.unsupported_features = ["subgraphs"]
            projected, modes, visibility = project_frontend(frontend_workflow, schemas, self.node_id)
            self.inactive_visibility = visibility
            if projected is not None:
                self.configured = WorkflowInspection(projected, node_id, schemas=schemas,
                                                     metadata_reader=metadata_reader)
                self.configured.modes = modes
        if dynprompt is not None:
            try:
                ids = list(itertools.islice(dynprompt.all_node_ids(), MAX_NODES + 1))
                getter = dynprompt.get_node
            except (AttributeError, TypeError):
                ids, getter = [], lambda _: None
        elif isinstance(prompt, dict):
            ids = list(itertools.islice(prompt, MAX_NODES + 1))
            getter = prompt.get
        else:
            return
        self.available = True
        self.truncated = len(ids) > MAX_NODES
        pending = []
        for raw_id in ids[:MAX_NODES]:
            nid = _id(raw_id)
            if not nid:
                continue
            try:
                raw = getter(raw_id)
            except (KeyError, TypeError):
                continue
            if not isinstance(raw, dict):
                continue
            cls = raw.get("class_type")
            if not isinstance(cls, str) or not SAFE_CLASS.fullmatch(cls):
                continue
            ins, outs, combos = _schema(schemas.get(cls))
            data = {"class_type": cls, "inputs": {}, "outputs": outs or list(KNOWN_OUTPUTS.get(cls, ()))}
            model_fields = set(MODEL_NODES.get(cls, ()))
            if cls not in MODEL_NODES and "MODEL" in data["outputs"]:
                model_fields.update(set(combos) & MODEL_KEYS)
            raw_inputs = raw.get("inputs", {})
            if not isinstance(raw_inputs, dict):
                raw_inputs = {}
            if len(raw_inputs) > 256:
                self.truncated = True
            for key, value in itertools.islice(raw_inputs.items(), 256):
                if not isinstance(key, str):
                    continue
                link = _link(value)
                typ = ins.get(key)
                if link and typ != "LITERAL_ARRAY" and (key in EDGE_KEYS or typ in FLOW_TYPES | MODEL_TYPES):
                    pending.append((link[0], nid, key, link[1], typ or INPUT_TYPES.get(key)))
                elif key in model_fields:
                    name = _filename(value)
                    if (cls not in MODEL_NODES and
                            (value not in combos[key] or not name or
                             not name.lower().endswith((".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf")))):
                        continue
                    if name:
                        data["inputs"][key] = name
                    elif value is not None:
                        data["inputs"][key] = "unresolved"
                elif key in SETTINGS_BY_NODE.get(cls, ()):
                    safe = _value(key, value)
                    if safe is not None:
                        data["inputs"][key] = safe
                    elif link:
                        data["inputs"][key] = "unresolved"
                elif key in DIMENSION_KEYS and cls in DIMENSION_NODES:
                    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and 0 < value <= 1000000:
                        data["inputs"][key] = value
                    elif link:
                        data["inputs"][key] = "unresolved"
            self.nodes[nid] = data
        for src, dst, key, slot, typ in pending:
            if src in self.nodes and dst in self.nodes:
                outputs = self.nodes[src]["outputs"]
                if outputs and (slot >= len(outputs) or
                                (typ and outputs[slot] and typ != outputs[slot] and typ != "*")):
                    continue
                if not outputs and slot != 0:
                    continue
                if typ in ("LIST", "ARRAY") and not outputs:
                    continue
                if len(self.edges) >= MAX_EDGES:
                    self.truncated = True
                    break
                self.edges.append((src, dst, key, slot, typ))
        self.edges.sort()

    def _profile(self, key, name):
        category = ("checkpoints" if key == "ckpt_name" else
                    "text_encoders" if key.startswith("clip_name") else
                    "vae" if key.startswith("vae_name") else "diffusion_models")
        cache_key = (category, name)
        if cache_key not in self._metadata_cache and len(self._metadata_cache) < 32:
            hint = None
            if self._metadata_reader:
                try:
                    metadata = self._metadata_reader(category, name)
                    hint = safe_filename(metadata.get("family_hint")) if isinstance(metadata, dict) else None
                except Exception:
                    pass
            self._metadata_cache[cache_key] = hint if hint and match_profile(hint) else None
        hint = self._metadata_cache.get(cache_key)
        profile = match_profile(hint) if hint else match_profile(name, inferred=True)
        if not profile:
            return None
        return {"id": profile["id"], "name": profile["name"], "confidence": "inferred",
                "source": "untrusted_asset_metadata" if hint else "filename",
                "revision": profile.get("revision"), "guidance": profile["guidance"][:4],
                "sources": profile.get("sources", [])[:4]}

    def fingerprint(self):
        if not self.available:
            return None
        payload = [self.node_id, self.nodes, self.edges, profiles_revision(),
                   self.inactive_visibility,
                   self.configured.fingerprint() if self.configured else None,
                   getattr(self.configured, "modes", None)]
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def _walk(self, start, direction, edges=None):
        edges = self.edges if edges is None else edges
        seen = set(start)
        queue = deque((n, 0) for n in start)
        while queue and len(seen) < MAX_NODES:
            node, depth = queue.popleft()
            if depth >= MAX_DEPTH:
                self.truncated = True
                continue
            for src, dst, *_ in edges:
                other = dst if direction == "downstream" and src == node else (
                    src if direction == "upstream" and dst == node else None)
                if other is not None and other not in seen:
                    seen.add(other)
                    queue.append((other, depth + 1))
        return seen

    def _flow_edges(self):
        result = []
        for edge in self.edges:
            src, dst, key, slot, typ = edge
            source = self.nodes[src]
            outputs = source["outputs"]
            output_type = outputs[slot] if slot < len(outputs) else None
            if src == self.node_id and slot != 0 and source["class_type"] != "LLMPatternExtract":
                continue
            if key in ("positive", "negative", "conditioning", "conditioning_to",
                       "conditioning_from", "text", "text_input", "guider") or typ in FLOW_TYPES or output_type in FLOW_TYPES:
                result.append(edge)
        return result

    def _model_order(self, sampler, channel="model"):
        """Trace only the selected MODEL or CLIP channel, in application order."""
        visited, ordered = set(), []

        def visit(node, depth):
            if node in visited or depth > MAX_DEPTH:
                return
            visited.add(node)
            for src, dst, key, _, typ in self.edges:
                permitted = ((key in ("model", "guider") or typ in ("MODEL", "GUIDER"))
                             if channel == "model" else (key == "clip" or typ == "CLIP"))
                if dst == node and permitted:
                    visit(src, depth + 1)
            ordered.append(node)

        visit(sampler, 0)
        return ordered

    def _dimensions(self, sampler):
        # Latent input is useful for dimensions, but a previous sampler is a
        # hard provenance boundary, not evidence that its prompt is related.
        seeds = [a for a, b, key, _, _ in self.edges if b == sampler and key in
                 ("latent_image", "positive", "negative", "guider")]
        seen, queue, found = set(), deque((n, 0) for n in seeds), []
        while queue and len(seen) < MAX_NODES:
            n, depth = queue.popleft()
            if depth > MAX_DEPTH:
                self.truncated = True
                continue
            if n in seen or n not in self.nodes:
                continue
            seen.add(n)
            node = self.nodes[n]
            if node["class_type"] in SAMPLERS:
                continue
            if node["class_type"] in DIMENSION_NODES or node["class_type"] in ("VAEEncode", "VAEEncodeForInpaint"):
                settings = {k: v for k, v in node["inputs"].items() if k in DIMENSION_KEYS}
                cls = node["class_type"]
                linked = {key for _, dst, key, _, _ in self.edges if dst == n}
                if cls in ("VAEEncode", "VAEEncodeForInpaint"):
                    task = ("inpainting" if cls == "VAEEncodeForInpaint" else "image_to_image") if "pixels" in linked else "unknown"
                elif cls in ("WanImageToVideo", "WanFirstLastFrameToVideo"):
                    task = ("first_last_frame_video" if {"start_image", "end_image"} <= linked else
                            "image_to_video" if "start_image" in linked and "end_image" not in linked else
                            "text_to_video" if not ({"start_image", "end_image"} & linked) else "unknown")
                elif DIMENSION_NODES.get(cls) == "image":
                    task = "text_to_image"
                elif cls in ("SVD_img2vid_Conditioning", "LTXVConditioning"):
                    task = "unknown"
                else:
                    task = "text_to_video"
                found.append({"id": n, "class_type": cls, "task": task, "settings": settings})
            for a, b, key, _, _ in self.edges:
                if b == n and key not in ("image", "images", "pixels", "start_image", "end_image",
                                          "text", "text_input", "clip", "model"):
                    queue.append((a, depth + 1))
        if queue:
            self.truncated = True
        return found

    def _configured_branch_status(self, sampler, extra=()):
        flow = self.configured._flow_edges()
        downstream = self.configured._walk({self.node_id}, "downstream", flow)
        relevant = set(extra) | {sampler}
        relevant |= downstream & self.configured._walk({sampler}, "upstream", flow)
        relevant.update(self.configured._model_order(sampler))
        modes = {self.configured.modes.get(n, "unknown") for n in relevant}
        return "muted" if "muted" in modes else "bypassed" if "bypassed" in modes else "unknown"

    def _configured_profile_names(self, args):
        scope = args.get("scope", "related") if isinstance(args, dict) else "related"
        summary = self.configured._inspect({"section": "summary", "scope": scope})
        return {m.get("family") for m in summary.get("target_models", [])
                if m.get("family") and
                (m["loader_node_id"] not in self.nodes or
                 m["filename"] in self.nodes[m["loader_node_id"]]["inputs"].values())}

    def inspect(self, args=None):
        if self._requests >= 32:
            return {"schema_version": 1, "status": "unavailable",
                    "reason": "inspection limit reached", "truncated": True}
        self._requests += 1
        result = self._inspect(args)
        if result.get("status") == "invalid_request":
            return result
        if result.get("status") == "unavailable":
            # Only a missing node may fall back. An executable node outside
            # this execution scope must not become accessible via frontend links.
            request = args or {}
            requested = _id(request.get("node_id", self.node_id))
            if (request.get("section") != "node" or requested in self.nodes
                    or not self.configured):
                return result
            fallback = self.configured._inspect(args)
            if fallback.get("status") in ("invalid_request", "unavailable"):
                return result
            result = {key: fallback[key] for key in
                      ("schema_version", "status", "section", "scope", "truncated")}
        result["inactive_visibility"] = self.inactive_visibility
        result["frontend_metadata"] = {"inactive_visibility": self.inactive_visibility,
                                       "unsupported_features": list(self.unsupported_features)}
        section = result.get("section")
        record_keys = (("target_models", "encoders", "generation", "loras")
                       if section == "summary" else
                       ({"models": "models", "loras": "loras",
                         "generation": "samplers"}.get(section, "nodes"),))
        for key in record_keys:
            for record in result.get(key, []):
                record.update(branch_status="active", source="execution",
                              will_execute=None)
                if key == "target_models":
                    record["relationship"] = "downstream"
        if section == "summary":
            result["executable_sampler_count"] = result["sampler_count"]
            result["configured_sampler_count"] = 0
            result["configured_samplers"] = []
        for key in ("links", "paths"):
            for record in result.get(key, []):
                record["source"] = "execution"
        if not self.configured:
            if len(json.dumps(result, ensure_ascii=True, separators=(",", ":"))) > MAX_BYTES:
                return {"schema_version": 1, "status": "partial", "section": section,
                        "scope": result.get("scope"), "truncated": True,
                        "inactive_visibility": self.inactive_visibility,
                        "frontend_metadata": result["frontend_metadata"]}
            return result
        configured = self.configured._inspect(args)
        if configured.get("status") in ("invalid_request", "unavailable"):
            result["inactive_visibility"] = "partial"
            result["frontend_metadata"]["inactive_visibility"] = "partial"
            return result
        result["truncated"] |= configured.get("truncated", False)
        # Keep execution records authoritative. Configured records are separate
        # when their branch or identity is absent from the executable graph.
        if section == "summary":
            active = result.get("target_models", [])
            records = []
            for record in configured.get("target_models", []):
                execution_loader = self.nodes.get(record["loader_node_id"])
                if execution_loader and record["filename"] not in execution_loader["inputs"].values():
                    continue
                for consumer in record["consumer_node_ids"]:
                    status = self._configured_branch_status(consumer, (record["loader_node_id"],))
                    duplicate = any(record["loader_node_id"] == a["loader_node_id"]
                                    and record["filename"] == a["filename"]
                                    and consumer in a["consumer_node_ids"] for a in active)
                    if duplicate and status == "unknown":
                        continue
                    records.append(dict(record, consumer_node_ids=[consumer],
                                        evidence=[e for e in record.get("evidence", []) if e["sampler"] == consumer],
                                        stages=[s for s in record.get("stages", []) if s["sampler"] == consumer],
                                        branch_status=status, source="configured", relationship="downstream",
                                        will_execute=False if consumer not in self.nodes and
                                        self.configured.modes.get(consumer) in ("muted", "bypassed") else None))
            result["active_target_models"] = list(active)
            result["configured_target_models"] = records[:8]
            result["target_models"] = (active + records)[:8]
            result["truncated"] |= len(active) + len(records) > 8
            configured_ids = self.configured._walk(
                {self.node_id}, "downstream", self.configured._flow_edges())
            execution_ids = self._walk({self.node_id}, "downstream", self._flow_edges())
            configured_ids = sorted(n for n in configured_ids
                                    if self.configured.nodes[n]["class_type"] in SAMPLERS
                                    and n not in execution_ids)
            result["configured_sampler_count"] = len(configured_ids)
            result["configured_samplers"] = configured_ids[:MAX_RESULTS]
            result["truncated"] |= len(configured_ids) > MAX_RESULTS
            for key in ("generation", "loras"):
                existing = result.get(key, [])
                additions = self._configured_records(configured.get(key, []), existing,
                                                     "generation" if key == "generation" else "loras")
                result[key] = (existing + additions)[:8]
                result["truncated"] |= len(existing) + len(additions) > 8
            profiles = result.get("prompting_profiles", [])
            profile_ids = {(p.get("id"), p.get("revision")) for p in profiles}
            allowed_profiles = self._configured_profile_names(args) if configured.get("prompting_profiles") else set()
            additions = [dict(p, branch_source="configured") for p in configured.get("prompting_profiles", [])
                         if p.get("name") in allowed_profiles
                         if (p.get("id"), p.get("revision")) not in profile_ids]
            result["prompting_profiles"] = (profiles + additions)[:4]
            result["truncated"] |= len(profiles) + len(additions) > 4
            if records and result["status"] == "unresolved":
                result["status"] = "partial"
        else:
            key = {"models": "models", "loras": "loras", "generation": "samplers",
                   "prompting": "nodes", "conditioning": "nodes",
                   "topology": "nodes", "node": "nodes"}.get(section)
            if key:
                existing = result.get(key, [])
                additions = self._configured_records(configured.get(key, []), existing, section)
                result[key] = (existing + additions)[:MAX_RESULTS]
                result["truncated"] |= len(additions) + len(existing) > MAX_RESULTS
            for extra_key in (("profiles", "paths") if section == "prompting" else
                              ("paths",) if section == "conditioning" else
                              ("links",) if section in ("topology", "node") else ()):
                if section == "node" and any(
                        node.get("source") == "execution" for node in result.get("nodes", [])):
                    continue
                existing_items = result.get(extra_key, [])
                identities = {json.dumps({k: v for k, v in x.items() if k != "source"},
                                         sort_keys=True) for x in existing_items}
                additions = []
                allowed_profiles = (self._configured_profile_names(args)
                                    if extra_key == "profiles" and configured.get(extra_key) else set())
                for item in configured.get(extra_key, []):
                    if extra_key == "profiles" and item.get("name") not in allowed_profiles:
                        continue
                    if json.dumps(item, sort_keys=True) in identities:
                        continue
                    item = dict(item)
                    if extra_key == "profiles":
                        item["branch_source"] = "configured"
                    else:
                        item["source"] = "configured"
                    additions.append(item)
                result[extra_key] = (existing_items + additions)[:MAX_RESULTS]
                result["truncated"] |= len(existing_items) + len(additions) > MAX_RESULTS
        if len(json.dumps(result, ensure_ascii=True, separators=(",", ":"))) > MAX_BYTES:
            return {"schema_version": 1, "status": "partial", "section": section,
                    "scope": result.get("scope"), "truncated": True,
                    "inactive_visibility": self.inactive_visibility,
                    "frontend_metadata": result["frontend_metadata"]}
        return result

    def _configured_records(self, records, existing, section):
        """Merge relationships, not just node IDs; never replace execution facts."""
        additions = []
        for item in records:
            node = item.get("id")
            execution_node = self.nodes.get(node)
            asset = section in ("models", "loras")
            if execution_node and (not asset or item.get("name") not in execution_node["inputs"].values()):
                continue
            consumers = [s for s in item.get("samplers", [])
                         if not any(x.get("id") == node and x.get("name") == item.get("name")
                                    and s in x.get("samplers", []) for x in existing)]
            if asset and not consumers and execution_node:
                continue
            # Split configured relationships whose branch modes differ, even
            # when one loader is shared by executable and inactive samplers.
            groups = {}
            for sampler in consumers if asset and consumers else [node if section == "generation" else None]:
                status = (self._configured_branch_status(sampler, (node,))
                          if sampler else self.configured.modes.get(node, "unknown"))
                if status == "normal":
                    status = "unknown"
                inactive = (node not in self.nodes and
                            self.configured.modes.get(node) in ("muted", "bypassed"))
                inactive |= (sampler is not None and sampler not in self.nodes and
                             self.configured.modes.get(sampler) in ("muted", "bypassed"))
                groups.setdefault((status, False if inactive else None), []).append(sampler)
            for (status, will_execute), samplers in groups.items():
                record = dict(item, source="configured", branch_status=status,
                              will_execute=will_execute)
                if asset:
                    record["samplers"] = [s for s in samplers if s is not None]
                    record["evidence"] = [e for e in item.get("evidence", [])
                                          if e.get("sampler") in record["samplers"]]
                    if "application_order" in item:
                        record["application_order"] = {s: order for s, order in item["application_order"].items()
                                                       if s in record["samplers"]}
                        record["application_order_by_channel"] = {
                            channel: {s: order for s, order in orders.items() if s in record["samplers"]}
                            for channel, orders in item["application_order_by_channel"].items()}
                additions.append(record)
        return additions

    def _inspect(self, args=None):
        if args is None:
            args = {}
        if not isinstance(args, dict) or set(args) - {"section", "scope", "node_id", "include_profiles"}:
            return {"schema_version": 1, "status": "invalid_request"}
        section = args.get("section", "summary")
        scope = args.get("scope", "related")
        requested_node = args.get("node_id")
        target = self.node_id
        include_profiles = args.get("include_profiles", True)
        if (not isinstance(section, str) or section not in SECTIONS
                or not isinstance(scope, str) or scope not in SCOPES
                or not isinstance(include_profiles, bool)
                or (requested_node is not None and
                    (not isinstance(requested_node, (str, int)) or isinstance(requested_node, bool) or not _id(requested_node)))
                or (section != "node" and requested_node is not None)):
            return {"schema_version": 1, "status": "invalid_request"}
        target = _id(target) if target is not None else None
        if not self.available:
            return {"schema_version": 1, "status": "unavailable"}
        if scope != "workflow" and target not in self.nodes:
            return {"schema_version": 1, "status": "unavailable", "reason": "node not found"}
        flow = self._flow_edges()
        downstream = self._walk({target}, "downstream", flow) if target else set()
        samplers = {n for n in downstream if self.nodes[n]["class_type"] in SAMPLERS}
        # A latent/image connection is not prompt provenance: following it
        # would incorrectly include earlier or later refinement branches.
        provenance = [e for e in self.edges if e[2] not in
                      ("latent_image", "samples", "image", "images", "pixels", "start_image", "end_image")]
        related = downstream | self._walk(samplers, "upstream", provenance)
        if scope == "workflow":
            selected = set(self.nodes)
        elif scope == "related":
            selected = related
        else:
            selected = self._walk({target}, scope)
        ordered = sorted(selected)
        result = {"schema_version": 1, "status": "resolved", "section": section, "scope": scope, "truncated": self.truncated}
        if section == "summary":
            result.update({"node_count": len(selected), "sampler_count": len(samplers),
                           "samplers": sorted(samplers)[:MAX_RESULTS]})
            detail_args = {"scope": scope, "include_profiles": include_profiles}
            models_view = self._inspect(dict(detail_args, section="models"))
            models = models_view.get("models", [])
            generation_view = self._inspect(dict(detail_args, section="generation"))
            generation = generation_view.get("samplers", [])
            loras_view = self._inspect(dict(detail_args, section="loras"))
            loras = loras_view.get("loras", [])
            result["truncated"] |= (models_view.get("truncated", False)
                                    or generation_view.get("truncated", False)
                                    or loras_view.get("truncated", False)
                                    or len(samplers) > MAX_RESULTS)
            result["current_node"] = target
            result["target_models"] = [
                {"filename": m["name"], "loader_node_id": m["id"],
                 "consumer_node_ids": [s for s in m["samplers"] if s in samplers],
                 "category": m.get("category", "unknown"),
                 "confidence": m["confidence"], "evidence": [e for e in m.get("evidence", [])
                                                               if e["sampler"] in samplers],
                 "stages": [{"sampler": s, **{k: self.nodes[s]["inputs"][k]
                                               for k in ("start_at_step", "end_at_step")
                                               if k in self.nodes[s]["inputs"]}} for s in m["samplers"] if s in samplers],
                 **({"family": m["profile"]["name"], "family_confidence": "inferred"}
                    if "profile" in m else {})} for m in models
                 if m["kind"] == "model" and m["name"] != "unresolved"
                 and any(s in samplers for s in m["samplers"])][:8]
            result["encoders"] = [
                {"filename": m["name"], "loader_node_id": m["id"],
                 "consumer_node_ids": [s for s in m["samplers"] if s in samplers]}
                for m in models if m["kind"] == "encoder" and any(s in samplers for s in m["samplers"])][:8]
            result["generation"] = generation[:8]
            result["task"] = generation_view.get("task", "unknown")
            result["loras"] = loras[:8]
            profiles = _generation_profiles(models, samplers)
            result["prompting_profiles"] = profiles[:4]
            result["truncated"] |= (len(models) > 8 or len(generation) > 8 or len(loras) > 8
                                    or len(profiles) > 4)
            resolved_samplers = {
                sampler for model in models
                if model["kind"] == "model" and model["name"] != "unresolved"
                for sampler in model["samplers"] if sampler in samplers
            }
            missing_samplers = sorted(samplers - resolved_samplers)
            if missing_samplers:
                result["unresolved"] = [
                    {"sampler": sampler, "reason": "generation model not resolved"}
                    for sampler in missing_samplers[:MAX_RESULTS]
                ]
                result["truncated"] |= len(missing_samplers) > MAX_RESULTS
                result["status"] = "partial" if resolved_samplers else "unresolved"
            elif any(m.get("ambiguous") for m in models):
                result["status"] = "ambiguous"
            elif any(m["name"] == "unresolved" for m in models):
                result["status"] = "partial"
            elif not samplers:
                result["status"] = "unresolved"
            if len(json.dumps(result, ensure_ascii=True)) > 4700:
                result.update({"generation": [], "loras": [], "prompting_profiles": [], "truncated": True})
        elif section == "topology":
            result["nodes"] = [{"id": n, "class_type": self.nodes[n]["class_type"]}
                               for n in ordered[:MAX_RESULTS]]
            result["links"] = [{"from": a, "to": b, "input": k if k in EDGE_KEYS else "typed_input", "output": s}
                               for a, b, k, s, _ in self.edges if a in selected and b in selected][:MAX_RESULTS]
            result["truncated"] |= len(ordered) > MAX_RESULTS or sum(
                a in selected and b in selected for a, b, *_ in self.edges) > MAX_RESULTS
        elif section == "node":
            n = _id(requested_node) if requested_node is not None else target
            if n not in self.nodes or n not in selected:
                return {"schema_version": 1, "status": "unavailable", "reason": "node not found"}
            data = self.nodes[n]
            result["nodes"] = [{"id": n, "class_type": data["class_type"],
                                "settings": {k: v for k, v in data["inputs"].items()
                                             if k in SETTING_KEYS or k in DIMENSION_KEYS},
                                "identities": {k: v for k, v in data["inputs"].items()
                                               if k in MODEL_KEYS and data["class_type"] in MODEL_NODES}}]
            links = [e for e in self.edges if (e[0] == n or e[1] == n)
                     and e[0] in selected and e[1] in selected]
            result["links"] = [{"from": a, "to": b, "input": k if k in EDGE_KEYS else "typed_input",
                                "output": s} for a, b, k, s, _ in links[:MAX_RESULTS]]
            result["truncated"] |= len(links) > MAX_RESULTS
        elif section == "generation":
            result["samplers"] = []
            result["truncated"] |= sum(self.nodes[n]["class_type"] in SAMPLERS for n in ordered) > MAX_RESULTS
            for n in ordered:
                if self.nodes[n]["class_type"] not in SAMPLERS:
                    continue
                branch = self._walk({n}, "upstream", provenance)
                support = [{"id": source, "class_type": self.nodes[source]["class_type"],
                            "settings": {k: v for k, v in self.nodes[source]["inputs"].items()
                                         if k in SETTING_KEYS}}
                           for source in sorted(branch) if source != n
                           and self.nodes[source]["class_type"] not in SAMPLERS
                           and any(k in self.nodes[source]["inputs"] for k in SETTING_KEYS)]
                dimensions = self._dimensions(n)
                model_path = self._model_order(n)
                result["truncated"] |= len(support) > MAX_RESULTS or len(dimensions) > MAX_RESULTS or len(model_path) > MAX_RESULTS
                sampler_result = {
                    "id": n, "class_type": self.nodes[n]["class_type"],
                    "settings": {k: v for k, v in self.nodes[n]["inputs"].items() if k in SETTING_KEYS},
                    "components": support[:MAX_RESULTS],
                    "dimensions": dimensions[:MAX_RESULTS],
                    "model_path": [{"id": x, "class_type": self.nodes[x]["class_type"],
                                    "confidence": "confirmed" if self.nodes[x]["class_type"] in MODEL_NODES
                                    or self.nodes[x]["class_type"] in MODEL_PATCHES else "inferred"}
                                   for x in model_path if x != n][:MAX_RESULTS],
                }
                counts, rates = {}, {}
                dynamic = False
                for item in dimensions:
                    for key, value in item["settings"].items():
                        if key not in ("length", "num_frames", "frame_rate", "fps"):
                            continue
                        if value == "unresolved":
                            dynamic = True
                        elif isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
                            (counts if key in ("length", "num_frames") else rates).setdefault(value, set()).add(item["id"])
                if not dynamic and not self.truncated and not result["truncated"] and len(counts) == len(rates) == 1:
                    frames, fps = next(iter(counts)), next(iter(rates))
                    duration = frames / fps
                    if math.isfinite(duration) and duration <= 1000000000:
                        sampler_result["nominal_duration_seconds"] = duration
                        sampler_result["duration_evidence"] = {
                            "confidence": "derived_configured",
                            "frame_count_node_ids": sorted(counts[frames]),
                            "frame_rate_node_ids": sorted(rates[fps]),
                        }
                result["samplers"].append(sampler_result)
                if len(result["samplers"]) >= MAX_RESULTS:
                    break
            tasks = {d["task"] for s in result["samplers"] for d in s["dimensions"] if d["task"] != "unknown"}
            result["task"] = next(iter(tasks)) if len(tasks) == 1 else "unknown"
            result["task_evidence"] = [{"sampler": s["id"], "node": d["id"], "kind": d["task"]}
                                       for s in result["samplers"] for d in s["dimensions"]][:MAX_RESULTS]
            result["truncated"] |= self.truncated
        elif section in ("models", "loras"):
            entries = []
            branch_orders, clip_orders, prompt_inferred = {}, {}, {}
            for n in ordered:
                if self.nodes[n]["class_type"] not in SAMPLERS:
                    continue
                order = self._model_order(n)
                conditioning_sources = self._walk({n}, "upstream", flow)
                clip_order = []
                for encoder in sorted(conditioning_sources):
                    if self.nodes[encoder]["class_type"] in ENCODERS:
                        for source in self._model_order(encoder, "clip"):
                            if source not in clip_order:
                                clip_order.append(source)
                branch_orders[n] = order
                clip_orders[n] = clip_order
                prompt_inferred[n] = any(
                    x != target and self.nodes[x]["class_type"] not in FLOW_NODES
                    for x in conditioning_sources & downstream)
            candidates = []
            for order in list(branch_orders.values()) + list(clip_orders.values()):
                for n in order:
                    if n in selected and n not in candidates:
                        candidates.append(n)
            candidates.extend(n for n in ordered if n not in candidates)
            for n in candidates:
                node = self.nodes[n]
                known = node["class_type"] in MODEL_NODES
                keys = MODEL_NODES.get(node["class_type"], ())
                if not known and set(node["outputs"]) & MODEL_TYPES:
                    keys = tuple(k for k in sorted(MODEL_KEYS) if k in node["inputs"])
                for key in keys:
                    if key not in node["inputs"] or (section == "loras") != (key == "lora_name"):
                        continue
                    kind = "lora" if key == "lora_name" else (
                        "encoder" if key.startswith("clip_name") else "vae" if key.startswith("vae_name") else "model")
                    entry = {"id": n, "class_type": node["class_type"],
                             "name": node["inputs"][key], "kind": kind}
                    entry["category"] = ("checkpoints" if key == "ckpt_name" else
                                         "text_encoders" if kind == "encoder" else
                                         "vae" if kind == "vae" else "loras" if kind == "lora"
                                         else "diffusion_models")
                    chosen_orders = clip_orders if kind == "encoder" else branch_orders
                    entry["samplers"] = [s for s, order in chosen_orders.items() if n in order]
                    if kind == "lora":
                        entry["samplers"] = [s for s in branch_orders
                                             if n in branch_orders[s] or n in clip_orders[s]]
                    result["truncated"] |= len(entry["samplers"]) > MAX_RESULTS
                    entry["samplers"] = entry["samplers"][:MAX_RESULTS]
                    checkpoint_encoders = ([s for s, order in clip_orders.items() if n in order]
                                           if node["class_type"] in ("CheckpointLoader", "CheckpointLoaderSimple")
                                           and section == "models" else [])
                    result["truncated"] |= len(checkpoint_encoders) > MAX_RESULTS
                    checkpoint_encoders = checkpoint_encoders[:MAX_RESULTS]
                    checkpoint_entry = ({"id": n, "class_type": node["class_type"], "name": entry["name"],
                                         "kind": "encoder", "samplers": checkpoint_encoders,
                                         "confidence": "inferred" if any(
                                             prompt_inferred[s] or any(
                                                 self.nodes[x]["class_type"] not in set(MODEL_NODES) | MODEL_PATCHES | ENCODERS
                                                 for x in clip_orders[s])
                                             for s in checkpoint_encoders)
                                         else "confirmed"} if checkpoint_encoders else None)
                    if scope == "related" and not entry["samplers"]:
                        if checkpoint_entry:
                            entries.append(checkpoint_entry)
                        continue
                    inferred_path = any(
                        self.nodes[x]["class_type"] not in set(MODEL_NODES) | MODEL_PATCHES | SAMPLERS | ENCODERS
                        for s in entry["samplers"] for x in chosen_orders[s])
                    inferred_path |= any(prompt_inferred[s] for s in entry["samplers"])
                    entry["confidence"] = "confirmed" if known and not inferred_path else "inferred"
                    entry["evidence"] = [{"sampler": s, "channel": "clip" if kind == "encoder" else "model"}
                                         for s in entry["samplers"]]
                    ambiguous = any(
                        sum(1 for a, b, k, _, t in self.edges
                            if b == member and (k == "model" or t == "MODEL")) > 1
                        for s in entry["samplers"] for member in branch_orders[s])
                    if ambiguous:
                        entry["ambiguous"] = True
                        entry["confidence"] = "inferred"
                    if include_profiles and section == "models" and entry["name"] != "unresolved":
                        profile = self._profile(key, entry["name"])
                        if profile:
                            entry["profile"] = profile
                    if section == "loras":
                        entry["strengths"] = {k: v for k, v in node["inputs"].items()
                                              if k in ("strength_model", "strength_clip")}
                        entry["application_order_by_channel"] = {}
                        for channel, orders in (("model", branch_orders), ("clip", clip_orders)):
                            entry["application_order_by_channel"][channel] = {}
                            for s, order in orders.items():
                                loras = [x for x in order if "lora_name" in self.nodes[x]["inputs"]]
                                if n in loras and s in entry["samplers"]:
                                    entry["application_order_by_channel"][channel][s] = loras.index(n) + 1
                        entry["application_order"] = {
                            s: entry["application_order_by_channel"]["model"].get(
                                s, entry["application_order_by_channel"]["clip"].get(s))
                            for s in entry["samplers"]}
                    entries.append(entry)
                    if checkpoint_entry:
                        entries.append(checkpoint_entry)
            result[section] = entries[:MAX_RESULTS]
            result["truncated"] |= len(entries) > MAX_RESULTS
        else:
            classes = ENCODERS if section == "prompting" else SAMPLERS | ENCODERS
            result["nodes"] = [{"id": n, "class_type": self.nodes[n]["class_type"],
                                "confidence": "confirmed" if self.nodes[n]["class_type"] in classes else "inferred"}
                               for n in ordered if n in downstream and
                               (self.nodes[n]["class_type"] in classes or any(e[1] == n for e in flow))][:MAX_RESULTS]
            result["truncated"] |= sum(
                n in downstream and (self.nodes[n]["class_type"] in classes or any(e[1] == n for e in flow))
                for n in ordered) > MAX_RESULTS
            result["paths"] = []
            for sampler in sorted(samplers):
                upstream = self._walk({sampler}, "upstream", flow)
                for src, dst, key, _, _ in flow:
                    if key in ("positive", "negative") and src in downstream and dst in upstream:
                        result["paths"].append({"sampler": sampler, "role": key,
                                                "conditioning_node": src, "consumer": dst,
                                                "confidence": "confirmed" if self.nodes[src]["class_type"] in ENCODERS else "inferred"})
            if section == "prompting" and include_profiles:
                models = self._inspect({"section": "models", "scope": scope}).get("models", [])
                profiles = _generation_profiles(models, samplers)
                result["profiles"] = profiles[:MAX_RESULTS]
                result["truncated"] |= len(profiles) > MAX_RESULTS
            result["truncated"] |= len(result["paths"]) > MAX_RESULTS
            result["paths"] = result["paths"][:MAX_RESULTS]
        encoded = json.dumps(result, ensure_ascii=True, separators=(",", ":"))
        if len(encoded) > MAX_BYTES:
            return {"schema_version": 1, "status": "partial", "section": section,
                    "scope": scope, "truncated": True}
        return result
