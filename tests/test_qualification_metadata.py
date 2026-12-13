import json
import unittest

from tests.qualify_session_continuity import evidence_identity, safe_runtime_metadata


class QualificationMetadataTests(unittest.TestCase):
    def test_identifiers_are_digest_only(self):
        secret = "https://user:password@host/v1?api_key=secret"
        value = evidence_identity(secret)
        self.assertEqual(len(value), 64)
        self.assertNotIn("secret", value)
        self.assertEqual(value, evidence_identity(secret))

    def test_metadata_rejects_nested_secrets_and_unbounded_values(self):
        data = safe_runtime_metadata({
            "status": {"api_key": "secret"}, "service": "secret",
            "model": {"api_key": "secret"}, "version": "secret",
            "max_context": True, "slot_n_ctx": 262144, "total_n_ctx": 10**20,
            "images": {"secret": True}, "loaded": True,
        })
        self.assertEqual(data, {"slot_n_ctx": 262144, "loaded": True})
        self.assertNotIn("secret", json.dumps(data))
