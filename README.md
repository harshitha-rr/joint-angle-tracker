# Joint Angle Tracker

Measures joint angles live from a webcam and counts reps, using MediaPipe Pose. Video is processed on your computer and never saved.

## Run it

```bash
pip install -r requirements.txt
python tracker.py --joint right-elbow
python tracker.py --joint left-knee --joint right-knee --csv squats.csv
```

The first run downloads a 5 MB pose model. Press **q** to quit.

Joints: elbow, shoulder, hip and knee, each with `left-` or `right-`.

## How it works

1. MediaPipe finds 33 body points in each frame.
2. The angle at a joint comes from the dot product of the two limbs that meet there.
3. Readings are averaged over 5 frames to stop jitter.
4. A rep counts when the joint bends below 70° and then straightens past 150°. Using two limits means small wobbles don't count.

## Limits

Angles are measured in the flat camera image, so they are only accurate when the limb moves side-on to the camera. This is not a medical tool.

## Tests

```bash
python -m unittest discover tests
```
