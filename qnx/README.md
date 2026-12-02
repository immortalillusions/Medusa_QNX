# QNX camera bridge

`camera_capture.c` is a small Sensor Framework bridge that `medusa/qnx_camera.py`
loads as `libmedusa_camera.so`. Build it on the Pi and check it with
`python3 -m apps.pi.capture_face` from the repo root. The
[snapshot setup](../docs/qnx-deployment.md#take-a-face-detection-snapshot)
lists the dependencies and build commands.

See the [model inventory](../models/README.md) for the detection assets.
