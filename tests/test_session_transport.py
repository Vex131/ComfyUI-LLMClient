"""Boundaries of the authenticated Generate STRING transport."""
import json
import unittest
from unittest.mock import patch

from core import memory, session_transport


class SessionTransportTests(unittest.TestCase):
    def test_exact_utf8_envelope_boundary_includes_signature(self):
        entry = session_transport.empty()
        entry["messages"].append({"role": "user", "content": "é" * 100})
        provenance = {"persistent": False, "turns": [], "omitted": False}
        encoded = session_transport.pack(entry, provenance)
        size = len(encoded.encode("utf-8"))
        with patch.object(memory, "MAX_SESSION_BYTES", size):
            self.assertEqual(session_transport.pack(entry, provenance), encoded)
            self.assertEqual(session_transport.unpack(encoded)[0], entry)
        with patch.object(memory, "MAX_SESSION_BYTES", size - 1):
            with self.assertRaisesRegex(ValueError, "safety limit"):
                session_transport.pack(entry, provenance)
            with self.assertRaisesRegex(ValueError, "safety limit"):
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
