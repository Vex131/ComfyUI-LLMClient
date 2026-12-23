"""Persistent attachment ownership and request-projection-safe reuse."""
import json

from . import memory, session_runtime


_FIELD = "_attachment_reuse"


def _parts(message):
    content = message.get("content") if message.get("role") == "user" else None
    return content if isinstance(content, list) else []


def _position(content, parts):
    if not parts:
        return None
    for start in range(len(content) - len(parts) + 1):
        if content[start:start + len(parts)] == parts:
            return start
    return None


class AttachmentMemory:
    """Only reuse attachments owned by this node in this locked conversation."""

    def __init__(self, hidden, stored, entry, *, owner=None, temporary=False):
        self.temporary = temporary
        owner = owner or getattr(hidden, "session_owner", None)
        self.owner = owner if session_runtime.valid_owner(owner) else None
        records = stored.get(_FIELD, [])
        self.records = [r for r in records if isinstance(r, dict)] if isinstance(records, list) else []
        self.saved_history = stored.get("messages", [])
        self.history = entry.get("messages", [])
        self.groups = []
        self.video_source = None
        self.video_reused = False

    def _record_parts(self, record):
        index, start, count = (record.get(key) for key in ("index", "start", "count"))
        if (any(type(n) is not int for n in (index, start, count))
                or not 0 <= index < len(self.saved_history) or start < 0 or count < 1):
            return None
        parts = _parts(self.saved_history[index])[start:start + count]
        if len(parts) != count or memory.entry_digest(parts) != record.get("digest"):
            return None
        if not any(_position(_parts(message), parts) is not None for message in self.history):
            return None
        return parts

    def _find(self, kind, *, identity=None, source=None):
        if self.owner is None:
            return None
        for record in reversed(self.records):
            if (record.get("owner") != self.owner or record.get("kind") != kind
                    or not isinstance(record.get("identity"), str)
                    or record.get("reference") != kind + "/" + record["identity"]
                    or (identity is not None and record.get("identity") != identity)
                    or (source is not None and record.get("source") != source)):
                continue
            parts = self._record_parts(record)
            if parts is not None:
                return record, parts
        return None

    def take(self, kind, parts, *, identity=None, label=None):
        if not parts:
            return parts
        if kind == "video":
            identity = {"source": self.video_source, "parts": parts}
        identity = memory.entry_digest(parts if identity is None else identity)
        reference = kind + "/" + identity
        parts = [{"type": "text", "text": "Attachment reference: " + reference + "."}] + list(parts)
        presentation = parts
        digest = memory.entry_digest(parts)
        prior = (self._find(kind, identity=identity, source=self.video_source)
                 if kind == "video" and self.video_source is not None else
                 self._find(kind, identity=identity) if kind != "video" else None)
        if prior:
            record, parts = prior
            reference, digest = record["reference"], record["digest"]
        self.groups.append(dict(kind=kind, parts=parts, digest=digest,
                                identity=identity, reference=reference, label=label,
                                presentation=presentation,
                                prior=prior[0] if prior else None))
        return self._note(reference, label) if prior else parts

    @staticmethod
    def _note(reference, label=None):
        suffix = " (current {})".format(label) if label else ""
        return [{"type": "text", "text": "Reuse earlier attachment reference: " + reference + suffix + "."}]

    def images(self, content):
        if self.temporary:
            return content
        if not isinstance(content, list):
            if not self.video_reused:
                return content
            content = [{"type": "text", "text": content}]
        result, group, index = content[:1], [], 0
        for part in content[1:]:
            group.append(part)
            if part.get("type") == "image_url":
                index += 1
                metadata = [json.loads(p["text"].split("\n", 1)[1]) for p in group
                            if p.get("type") == "text" and p.get("text", "").startswith("Image ")
                            and " metadata (" in p["text"] and "\n" in p["text"]]
                identity = {"image_url": part["image_url"], "metadata": metadata}
                result.extend(self.take("image", group, identity=identity, label="Image {}".format(index)))
                group = []
        result.extend(group)
        if self.video_reused:
            video = next(group for group in self.groups if group["kind"] == "video")
            result.extend(self._note(video["reference"]))
        return result

    def files(self, content, reference):
        if reference is None:
            return content
        parts = self.take("files", [{"type": "text", "text": reference["content"]}])
        if not parts:
            return content
        content = content if isinstance(content, list) else [{"type": "text", "text": content}]
        return list(content) + parts

    def files_content(self, content):
        for group in self.groups:
            if group["kind"] == "files":
                content = list(content) + (self._note(group["reference"]) if group["prior"] else group["parts"])
        return content

    def reuse_video(self, source):
        self.video_source = source
        prior = self._find("video", source=source) if source is not None else None
        if prior is None:
            return False
        record, parts = prior
        reference = record.get("reference")
        if not isinstance(reference, str):
            return False
        self.groups.append(dict(kind="video", parts=parts, digest=record["digest"],
                                identity=record.get("identity"), reference=reference,
                                prior=record))
        self.video_reused = True
        return True

    def confirm_video(self, source):
        if source != self.video_source:
            self.video_source = None

    def video(self, content):
        if self.temporary:
            return content
        for index, part in enumerate(content):
            if (part.get("type") == "text"
                    and str(part.get("text", "")).startswith("Sampled video segment ")):
                return content[:index] + self.take("video", content[index:])
        return content

    def apply(self, projected, current):
        """Reconnect omitted inputs if their exact data is absent after compaction."""
        for group in self.groups:
            if group["prior"] is None:
                continue
            parts = group["parts"]
            if any(_position(_parts(message), parts) is not None for message in projected):
                continue
            target = group.get("current", current)
            matches = [message for message in projected if message == target]
            if not matches:
                raise ValueError("Cannot preserve connected attachments in the projected current turn.")
            content = target["content"]
            content = content if isinstance(content, list) else [{"type": "text", "text": content}]
            presentation = group.get("presentation", parts)
            note = self._note(group["reference"], group.get("label"))
            position = _position(content, note)
            if position is None:
                raise ValueError("Cannot resolve the connected attachment's current input position.")
            position += len(note)
            target["content"] = list(content[:position]) + presentation + list(content[position:])
            group["parts"] = presentation
            group["digest"] = memory.entry_digest(presentation)
            # Repeated prompts/reuse notes can equal older turns. Only the
            # latest matching projected turn is the current request.
            matches[-1]["content"] = target["content"]
        return projected

    def commit(self, stored, messages, turn_start, *, video_source=None):
        if self.owner is None:
            return
        records = list(self.records)
        for group in self.groups:
            record = group["prior"]
            for index in range(turn_start, len(messages)):
                start = _position(_parts(messages[index]), group["parts"])
                if start is not None:
                    record = dict(owner=self.owner, kind=group["kind"], digest=group["digest"],
                                  identity=group["identity"], reference=group["reference"], index=index, start=start,
                                  count=len(group["parts"]))
                    break
            if record is None:
                continue
            record = dict(record)
            if group["kind"] == "video":
                record["source"] = video_source
            records = [r for r in records if (r.get("owner"), r.get("kind"), r.get("identity")) !=
                       (self.owner, group["kind"], group["identity"])]
            records.append(record)
        stored[_FIELD] = records
