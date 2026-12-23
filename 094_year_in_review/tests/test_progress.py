from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export_progress import ExportProgress


class ProgressTests(unittest.TestCase):
    def test_estimate_reacts_to_measured_speed_and_progress_is_monotonic(self):
        now = [0.0]
        estimates, percentages = [], []
        tracker = ExportProgress([('clip', 10), ('clip', 10), ('join', 20)], 1920 * 1080,
                                 lambda p, _: percentages.append(p),
                                 lambda e, r: estimates.append((e, r)), clock=lambda: now[0])
        tracker.begin('First clip')
        initial_remaining = estimates[-1][1]
        now[0] = 100
        tracker.update(.1)
        slow_remaining = estimates[-1][1]
        self.assertGreater(slow_remaining, initial_remaining)
        now[0] = 101
        tracker.update(.9)
        self.assertLess(estimates[-1][1], slow_remaining)
        tracker.update(.1, force=True)  # stale subprocess record must not move progress backwards
        now[0] = 102
        tracker.update(1, force=True)
        tracker.begin('Second clip')
        self.assertGreater(estimates[-1][1], initial_remaining)  # learned slow clip rate
        now[0] = 104
        tracker.update(1, force=True)
        tracker.begin('Joining')
        now[0] = 105
        tracker.update(1, force=True)
        self.assertEqual(estimates[-1][1], 0)
        self.assertEqual(percentages, sorted(percentages))
        self.assertLessEqual(max(percentages), 99)


if __name__ == '__main__':
    unittest.main()
