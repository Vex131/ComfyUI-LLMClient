"""Bounded graph traversal, model ordering and generation dimensions."""
from collections import deque
from .schemas import (
    MAX_NODES, MAX_DEPTH, FLOW_TYPES, DIMENSION_KEYS, DIMENSION_NODES,
    SAMPLERS,
)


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
