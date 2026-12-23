import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from angles import JOINTS, LANDMARKS, RepCounter, Smoother, angle_at


class AngleTests(unittest.TestCase):
    def test_known_angles(self):
        self.assertAlmostEqual(angle_at((0, 1), (0, 0), (1, 0)), 90, places=3)
        self.assertAlmostEqual(angle_at((-1, 0), (0, 0), (1, 0)), 180, places=1)
        self.assertAlmostEqual(angle_at((1, 0), (0, 0), (1, 1)), 45, places=3)

    def test_overlapping_points_do_not_crash(self):
        self.assertTrue(0 <= angle_at((0, 0), (0, 0), (1, 0)) <= 180)

    def test_every_joint_uses_known_landmarks(self):
        for points in JOINTS.values():
            self.assertTrue(set(points) <= set(LANDMARKS))

    def test_smoother_only_keeps_recent_values(self):
        smoother = Smoother(size=2)
        smoother.add(0)
        smoother.add(10)
        self.assertEqual(smoother.add(20), 15)

    def test_wobbling_is_not_a_rep(self):
        counter = RepCounter(low=70, high=150)
        for angle in [160, 60, 75, 65, 80, 160, 148, 155]:
            counter.add(angle)
        self.assertEqual(counter.count, 1)


if __name__ == "__main__":
    unittest.main()
