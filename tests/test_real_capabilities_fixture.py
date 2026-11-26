import contextlib
import io
import json
import unittest

from tests.run_real_capabilities import report_result


class RealCapabilityFixtureTests(unittest.TestCase):
    def test_failed_and_blocked_reports_have_nonzero_exit_contract(self):
        for status in ("pass", "failed", "blocked"):
            with self.subTest(status=status), contextlib.redirect_stdout(io.StringIO()) as output:
                code = report_result({"status": status})
                self.assertEqual(code, 0 if status == "pass" else 1)
                self.assertEqual(json.loads(output.getvalue()), {"status": status})


if __name__ == "__main__":
    unittest.main()
