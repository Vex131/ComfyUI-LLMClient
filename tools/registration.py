"""Registration strategy and request representation, independent of execution grants."""
import hashlib
import json

def strategy(value):
    return value if value in ("dynamic", "static", "discovery") else "dynamic"


def names(registration, registry):
    selected = (registry.available_names() if registration == "dynamic" else
                tuple(definition.name for definition in registry.enumerate()
                      if definition.discovery == (registration == "discovery")))
    return tuple(name for name in selected
                 if name != "search_documents" or registry.context.index is not None)


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"))
                          .encode("utf-8")).hexdigest()


def representation_signature(system, registration, mode, schemas):
    return signature([system, registration, mode, schemas])


def authorization_signature(allowed, allow_local_web):
    return signature([sorted(allowed), bool(allow_local_web)])


def exposed_dispatch(dispatch, schemas):
    """Bind the public surface to precisely the schemas shown this execution."""
    exposed = frozenset(schema["function"]["name"] for schema in schemas)

    async def call(name, args, session=None):
        if not isinstance(name, str) or name not in exposed:
            return json.dumps({"status": "not_exposed", "tool": None,
                               "message": "Tool is not exposed."})
        return await dispatch(name, args, session)
    return call
