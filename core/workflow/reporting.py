"""Reports from the sanitized execution graph; no frontend or host dependencies."""
import json
import math
from .schemas import (
    MAX_RESULTS, MAX_BYTES, SECTIONS, SCOPES, MODEL_KEYS,
    SETTING_KEYS, EDGE_KEYS, MODEL_TYPES, MODEL_NODES, DIMENSION_KEYS,
    SAMPLERS, ENCODERS, MODEL_PATCHES, FLOW_NODES, _id,
)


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
