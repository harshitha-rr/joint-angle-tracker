"""Joint definitions and the angle math, kept apart from the camera code."""

from collections import deque

import numpy as np

# MediaPipe Pose landmark numbers.
LANDMARKS = {
    "l_shoulder": 11, "r_shoulder": 12, "l_elbow": 13, "r_elbow": 14,
    "l_wrist": 15, "r_wrist": 16, "l_hip": 23, "r_hip": 24,
    "l_knee": 25, "r_knee": 26, "l_ankle": 27, "r_ankle": 28,
}


def _joints():
    joints = {}
    for side, prefix in (("left", "l"), ("right", "r")):
        for name, points in {
            "elbow": ("shoulder", "elbow", "wrist"),
            "shoulder": ("hip", "shoulder", "elbow"),
            "hip": ("shoulder", "hip", "knee"),
            "knee": ("hip", "knee", "ankle"),
        }.items():
            joints[f"{side}-{name}"] = tuple(f"{prefix}_{p}" for p in points)
    return joints


# name -> three landmarks. The angle is measured at the middle one.
JOINTS = _joints()


def angle_at(a, b, c):
    """Angle in degrees at b, between the lines b-a and b-c."""
    a, b, c = (np.asarray(p, dtype=float) for p in (a, b, c))
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


class Smoother:
    """Average of the last few readings, to stop the number from jittering."""

    def __init__(self, size=5):
        self.values = deque(maxlen=size)

    def add(self, value):
        self.values.append(value)
        return sum(self.values) / len(self.values)

    def reset(self):
        self.values.clear()


class RepCounter:
    """Counts a rep each time the joint bends below `low` and straightens past `high`.

    Two thresholds mean small wobbles around one angle can't count as reps.
    """

    def __init__(self, low=70, high=150):
        self.low, self.high = low, high
        self.bent = False
        self.count = 0

    def add(self, angle):
        if angle < self.low:
            self.bent = True
        elif angle > self.high and self.bent:
            self.bent = False
            self.count += 1
        return self.count
