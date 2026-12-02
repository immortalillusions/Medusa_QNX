# Detection models

Run on the Pi through the QNX OSS TensorFlow Lite runtime:

- `face_detector.tflite`: BlazeFace "back" (256x256), the turret's face detector.
- `blaze_face_short_range.tflite`: BlazeFace short-range (128x128), for
  `apps/pi/capture_face.py` and the older Pi-only mode.
- `face_landmark_detector.tflite`: 468 face landmarks.
- `cascades/haarcascade_profileface.xml`, `cascades/haarcascade_upperbody.xml`: OpenCV's
  own Haar cascades (copied from `cv2/data`; BSD-style Intel and ETH Zurich licences, text in each file's
  header), for `medusa/body_detector.py`'s head-from-body fallback. The Pi's cv2 has no
  `cv2.data`, so they are checked in here.

Run on the MacBook through MediaPipe:

- `face_landmarker.task`: face landmarks with iris points, used by
  `apps/laptop/laptop_detector.py` for gaze.
- `blaze_face_short_range.tflite`: used by `python3 -m apps.laptop.laptop_detector --detector blazeface`
  and `apps/laptop/face_webcam.py`.

OpenCV loads `face_detection_yunet_2023mar.onnx` for the laptop's face finder
and the Pi's optional YuNet fallback.

`apps/laptop/face_webcam.py` is the Windows webcam variant (see
[docs/windows-desktop-switching.md](../docs/windows-desktop-switching.md)).
`apps/laptop/laptop_detector.py` reuses its `detect_faces` helper. All models are checked
in; nothing is downloaded at run time.
