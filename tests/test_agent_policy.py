import unittest

from core.agent import policy


class PermissionPolicyTests(unittest.TestCase):
    def test_provenance_deduplication_and_compacted_view(self):
        first = policy.event(["web_fetch", "inspect_workflow"], False)
        same = policy.event(["inspect_workflow", "web_fetch"], False)
        changed = policy.event(["web_fetch"], True)
        self.assertEqual(first, same)
        self.assertEqual(policy.latest([first, {"role": "user", "content": "x"}]),
                         same[policy.MARKER])
        self.assertNotEqual(first[policy.MARKER], changed[policy.MARKER])
        view = policy.outbound([{"role": "system", "content": "base"},
                                {"role": "user", "content": "question"}], changed)
        self.assertEqual(view[1]["content"], changed["content"])
        self.assertNotIn(policy.MARKER, str(view))
        self.assertEqual(view[2]["content"], "question")


if __name__ == "__main__":
    unittest.main()
