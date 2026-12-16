"""Boundaries of the authenticated Generate STRING transport."""
import json
import hashlib
import hmac
import unittest
from unittest.mock import patch

from core import session_media, session_transport


class SessionTransportTests(unittest.TestCase):
    def test_resource_guard_applies_to_packing_and_unpacking(self):
        entry = session_transport.empty()
        entry["messages"].append({"role": "user", "content": "é" * 100})
        provenance = {"persistent": False, "turns": [], "omitted": False}
        encoded = session_transport.pack(entry, provenance)
        with patch.object(session_media.media_resources, "available_memory", return_value=1):
            with self.assertRaisesRegex(ValueError, "resource exhaustion"):
                session_transport.pack(entry, provenance)
            with self.assertRaisesRegex(ValueError, "resource exhaustion"):
                session_transport.unpack(encoded)

    def test_rejects_malformed_json_duplicates_and_invalid_signed_shape(self):
        for value in ('{"version":1,"version":1}', '{"version":NaN}', "{", "[]"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                session_transport.unpack(value)
        entry = session_transport.empty()
        entry["messages"].append({"role": "invalid", "content": "x"})
        envelope = session_transport.pack(entry, {"persistent": False, "turns": [], "omitted": False})
        with self.assertRaisesRegex(ValueError, "Invalid session envelope"):
            session_transport.unpack(envelope)
        malformed = json.loads(envelope)
        malformed["version"] = True
        with self.assertRaisesRegex(ValueError, "Invalid session envelope"):
            session_transport.unpack(json.dumps(malformed))

    def test_media_dedup_authentication_and_legacy_v1(self):
        url = "data:image/png;base64," + "abc" * 1000
        part = {"type": "image_url", "image_url": {"url": url, "detail": "high"}}
        entry = session_transport.empty()
        entry["messages"] = [{"role": "user", "content": [part, part,
            {"type": "text", "text": "data:image/png;base64,not-a-reference"}]}]
        provenance = {"persistent": False, "turns": [], "omitted": False}
        packed = session_transport.pack(entry, provenance)
        envelope = json.loads(packed)
        self.assertEqual(envelope["version"], 2)
        self.assertEqual(len(envelope["media"]), 1)
        self.assertEqual(session_transport.unpack(packed), (entry, provenance))
        envelope["media"][next(iter(envelope["media"]))] += "x"
        with self.assertRaisesRegex(ValueError, "authentication failed"):
            session_transport.unpack(json.dumps(envelope))
        envelope.pop("signature")
        envelope["signature"] = hmac.new(session_transport._KEY, session_transport._encoded(envelope),
                                          hashlib.sha256).hexdigest()
        with self.assertRaisesRegex(ValueError, "Invalid session envelope"):
            session_transport.unpack(json.dumps(envelope))
        legacy = {"version": 1, "entry": entry, "provenance": provenance}
        legacy["signature"] = hmac.new(session_transport._KEY, session_transport._encoded(legacy),
                                        hashlib.sha256).hexdigest()
        self.assertEqual(session_transport.unpack(json.dumps(legacy)), (entry, provenance))

    def test_history_above_former_limit_deduplicates_without_changing_prefix(self):
        url = "data:image/png;base64," + "a" * (1024 * 1024)
        part = {"type": "image_url", "image_url": {"url": url}}
        entry = session_transport.empty()
        entry["messages"] = [{"role": "user", "content": [part] * 130}]
        provenance = {"persistent": False, "turns": [], "omitted": False}
        with patch.object(session_media.media_resources, "available_memory", return_value=8 * 1024**3):
            packed = session_transport.pack(entry, provenance)
            restored, _ = session_transport.unpack(packed)
        self.assertLess(len(packed), 2 * 1024 * 1024)
        self.assertEqual(restored, entry)
