"""Exercise the real local workflow evidence entry point."""

import unittest

from tests.qualify_video_final_workflows import qualify


class FinalWorkflowTests(unittest.IsolatedAsyncioTestCase):
    async def test_actual_workflows(self):
        report = await qualify()
        self.assertEqual(len(report["cases"]), 16)
        self.assertEqual(sum(case["case"] == "segment" for case in report["cases"]), 4)
        chain = next(case for case in report["cases"] if case["case"] == "A_prompt_B_video_C_refine")
        self.assertEqual(chain["prepare_calls"], 1)
