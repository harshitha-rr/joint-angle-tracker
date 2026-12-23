"""Live joint angles and rep counting from a webcam.

    python tracker.py --joint right-elbow --joint left-elbow
    python tracker.py --joint right-knee --csv squats.csv

Press q in the video window to quit.
"""

import argparse
import csv
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from angles import JOINTS, LANDMARKS, RepCounter, Smoother, angle_at

MODEL_PATH = Path(__file__).parent / "pose_landmarker_lite.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
MIN_VISIBILITY = 0.5
YELLOW, WHITE, GREEN = (0, 255, 255), (255, 255, 255), (0, 200, 0)

SKELETON = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28),
]


def load_model():
    if not MODEL_PATH.exists():
        print("Downloading the pose model (one time, about 5 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
        )
    )


def draw_skeleton(frame, points):
    for a, b in SKELETON:
        cv2.line(frame, points[a], points[b], WHITE, 2)
    for point in points:
        cv2.circle(frame, point, 3, GREEN, -1)


def measure(landmarks, joint, width, height):
    """Angle at the joint, or None if the camera can't see it well."""
    marks = [landmarks[LANDMARKS[name]] for name in JOINTS[joint]]
    if min(m.visibility for m in marks) < MIN_VISIBILITY:
        return None
    return angle_at(*[(m.x * width, m.y * height) for m in marks])


def main():
    parser = argparse.ArgumentParser(description="Live joint angles from a webcam")
    parser.add_argument("--joint", action="append", choices=sorted(JOINTS), help="repeat for several")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--csv", help="save every reading to this file")
    args = parser.parse_args()

    joints = args.joint or ["right-elbow"]
    smoothers = {joint: Smoother() for joint in joints}
    counters = {joint: RepCounter() for joint in joints}
    rows = []

    model = load_model()
    camera = cv2.VideoCapture(args.camera)
    start = time.monotonic()
    last_ms = -1
    try:
        while camera.isOpened():
            ok, frame = camera.read()
            if not ok:
                break
            height, width = frame.shape[:2]
            # MediaPipe needs strictly increasing timestamps.
            now_ms = max(last_ms + 1, int((time.monotonic() - start) * 1000))
            last_ms = now_ms
            # Detect before mirroring, otherwise left and right get swapped.
            image = mp.Image(
                image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            )
            result = model.detect_for_video(image, now_ms)
            lines = ["No body detected"]
            if result.pose_landmarks:
                landmarks = result.pose_landmarks[0]
                draw_skeleton(frame, [(int(p.x * width), int(p.y * height)) for p in landmarks])
                lines = []
                for joint in joints:
                    angle = measure(landmarks, joint, width, height)
                    if angle is None:
                        smoothers[joint].reset()
                        lines.append(f"{joint}: move into frame")
                        continue
                    angle = smoothers[joint].add(angle)
                    reps = counters[joint].add(angle)
                    lines.append(f"{joint}: {angle:.0f} deg  reps {reps}")
                    rows.append([f"{now_ms / 1000:.2f}", joint, f"{angle:.1f}", reps])

            frame = cv2.flip(frame, 1)  # mirror, like a selfie camera
            cv2.rectangle(frame, (0, 0), (width, 15 + 35 * len(lines)), (0, 0, 0), -1)
            for i, line in enumerate(lines):
                cv2.putText(frame, line, (15, 35 + 35 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, YELLOW, 2)
            cv2.imshow("Joint Angle Tracker (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
        model.close()

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["seconds", "joint", "angle", "reps"])
            writer.writerows(rows)
        print(f"Saved {len(rows)} readings to {args.csv}")


if __name__ == "__main__":
    main()
