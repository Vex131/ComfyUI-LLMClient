"""Stable leading instruction provenance, excluding request-only material."""

LIMIT = 1048576


def build(custom, operational="", protocol=""):
    value = {"version": 2, "custom": custom, "operational": operational,
             "protocol": protocol, "effective": custom + operational + protocol}
    if not valid(value):
        raise ValueError("System instructions exceed the safety limit.")
    return value


def valid(value):
    if not isinstance(value, dict):
        return False
    version = value.get("version")
    fields = {"version", "custom", "operational", "effective"}
    if type(version) is not int or version not in (1, 2):
        return False
    if version == 2:
        fields.add("protocol")
    if set(value) != fields:
        return False
    names = fields - {"version"}
    return (all(isinstance(value[k], str) and len(value[k].encode("utf-8")) <= LIMIT for k in names)
            and value["effective"] == value["custom"] + value["operational"] + value.get("protocol", ""))


def suffix(base, guidance):
    return ("\n\n" if base else "") + guidance if guidance else ""
