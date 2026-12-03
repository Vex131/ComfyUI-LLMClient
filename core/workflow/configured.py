"""Merge configured frontend branch evidence without overriding executable evidence."""
import json
from .schemas import (
    MAX_RESULTS, MAX_BYTES, SAMPLERS, _id,
)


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
