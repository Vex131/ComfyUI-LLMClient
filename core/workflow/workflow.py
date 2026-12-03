"""Public workflow inspection API and execution-local snapshot ownership.

Schema/value helpers remain re-exported for compatibility with the historical
workflow module; graph parsing, traversal and reporting have dedicated owners.
"""
import hashlib
import json
import sys

from .profiles import match_profile, profiles_revision
from .frontend import has_subgraphs, project_frontend
from .graph import sanitize_graph
from . import traversal, reporting, configured
from .schemas import (
    MAX_NODES, MAX_EDGES, MAX_DEPTH, MAX_RESULTS, MAX_BYTES,
    SECTIONS, SCOPES, SAFE_ID, SAFE_NAME, SAFE_CLASS,
    MODEL_KEYS, SETTING_KEYS, INTEGER_SETTINGS, FLOAT_SETTINGS, CHOICE_SETTINGS,
    EDGE_KEYS, FLOW_TYPES, MODEL_TYPES, MODEL_NODES, KNOWN_OUTPUTS,
    INPUT_TYPES, DIMENSION_KEYS, DIMENSION_NODES, SAMPLERS, ENCODERS,
    MODEL_PATCHES, FLOW_NODES, SAMPLER_SETTINGS, SETTINGS_BY_NODE, _id,
    _filename, safe_filename, _type, _schema, _link,
    _value,
)
from .reporting import _generation_profiles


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
            if has_subgraphs(frontend_workflow, schemas):
                self.unsupported_features = ["subgraphs"]
            projected, modes, visibility = project_frontend(frontend_workflow, schemas, self.node_id)
            self.inactive_visibility = visibility
            if projected is not None:
                self.configured = WorkflowInspection(projected, node_id, schemas=schemas,
                                                     metadata_reader=metadata_reader)
                self.configured.modes = modes
        snapshot = sanitize_graph(prompt, dynprompt, schemas)
        self.nodes = snapshot.nodes
        self.edges = snapshot.edges
        self.truncated = snapshot.truncated
        self.available = snapshot.available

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

    # Functions receive this execution-local inspection; no extra snapshots or caches.
    _walk = traversal._walk
    _flow_edges = traversal._flow_edges
    _model_order = traversal._model_order
    _dimensions = traversal._dimensions
    _configured_branch_status = configured._configured_branch_status
    _configured_profile_names = configured._configured_profile_names
    inspect = configured.inspect
    _configured_records = configured._configured_records
    _inspect = reporting._inspect
