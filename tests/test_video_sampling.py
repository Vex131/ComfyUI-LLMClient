import unittest
from fractions import Fraction

from services.video_sampling import select_nearest, target_grid


class VideoSamplingTests(unittest.TestCase):
    def test_input_closed_on_close_and_base_exception(self):
        closed = []
        def frames():
            try:
                yield (0, 0, object())
                yield (1, 1, object())
            finally:
                closed.append(True)
        selection = select_nearest(frames(), (0, 1), 0, 2)
        next(selection)
        selection.close()
        self.assertEqual(closed, [True])
        closed.clear()
        def cancel():
            raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            list(select_nearest(frames(), (0,), 0, 2, cancel))
        self.assertEqual(closed, [True])

    def test_uniform_budget_spreads_and_midpoint(self):
        self.assertEqual(target_grid(1, 5, 2, "uniform", 3),
                         (Fraction(1), Fraction(3), Fraction(5)))
        self.assertEqual(target_grid(1, 5, 2, "uniform", 1), (Fraction(3),))

    def test_fixed_grid_is_rational_exclusive_and_rejects_over_budget(self):
        self.assertEqual(target_grid(0, 1, 3, "fixed_fps", 3),
                         (Fraction(0), Fraction(1, 3), Fraction(2, 3)))
        with self.assertRaisesRegex(ValueError, "requires 3.*allowance is 2"):
            target_grid(0, 1, 3, "fixed_fps", 2)
        self.assertEqual(target_grid(0, 0.3, 10, "fixed_fps", 3),
                         (Fraction(0), Fraction(1, 10), Fraction(1, 5)))

    def test_nearest_ties_dedup_and_exclusive_endpoint(self):
        frames = [(Fraction(t), t, str(t)) for t in (-1, 0, 2, 4)]
        selected = list(select_nearest(frames, (0, 1, 2, 3, 4), 0, 4))
        self.assertEqual([(x[0], x[2], x[4]) for x in selected],
                         [(0, 0, "0"), (2, 2, "2")])

    def test_missing_and_nonmonotonic_pts_rejected(self):
        for times in ((None,), (0, 0), (1, 0)):
            with self.subTest(times=times), self.assertRaisesRegex(ValueError, "timestamp"):
                list(select_nearest(((x, i, i) for i, x in enumerate(times)),
                                    (3,), 0, 4))

    def test_interruption_for_discarded_preroll(self):
        calls = []
        def interrupt():
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("cancelled")
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            list(select_nearest(((i, i, i) for i in range(10)), (7,), 5, 9, interrupt))

    def test_24fps_to_10fps_and_vfr_ties(self):
        frames = [(Fraction(i, 24), i, i) for i in range(24)]
        grid = target_grid(0, 1, 10, "fixed_fps", 10)
        selected = list(select_nearest(frames, grid, 0, 1))
        self.assertEqual([item[3] for item in selected], [0, 2, 5, 7, 10, 12, 14, 17, 19, 22])
        vfr = [(Fraction(0), 0, 0), (Fraction(2, 5), 1, 1), (Fraction(1), 2, 2)]
        self.assertEqual([x[3] for x in select_nearest(vfr, (Fraction(1, 5), Fraction(7, 10)), 0, 2)],
                         [0, 1])

    def test_no_eligible_and_targets_at_end(self):
        self.assertEqual(list(select_nearest(((0, 0, 0), (3, 1, 1)), (1, 2), 1, 3)), [])
        self.assertEqual([x[3] for x in select_nearest(((0, 0, 0), (1, 1, 1)), (1,), 0, 1)], [0])


if __name__ == "__main__":
    unittest.main()
