import numpy as np
from picamera2 import Picamera2
from picamera2.devices import IMX500
from picamera2.devices.imx500 import NetworkIntrinsics

COCO_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle"
]

# Initialize model and camera
model_path = "/usr/share/imx500-models/imx500_network_higherhrnet_coco.rpk"
imx500 = IMX500(model_path)
intrinsics = imx500.network_intrinsics or NetworkIntrinsics()
intrinsics.task = "pose estimation"

picam2 = Picamera2(imx500.camera_num)
frame_w, frame_h = 1280, 720
config = picam2.create_preview_configuration(
    main={"size": (frame_w, frame_h)},
    controls={"FrameRate": intrinsics.inference_rate}
)
picam2.start(config, show_preview=False)

input_w, input_h = imx500.get_input_size()  # (384, 288)

try:
    while True:
        metadata = picam2.capture_metadata()
        np_outputs = imx500.get_outputs(metadata, add_batch=True)
        if np_outputs is None:
            continue

        person_scores = np_outputs[1][0]
        raw_keypoints = np_outputs[2][0].reshape(-1, 17, 3)

        # Grab the person with the highest detection score
        best_idx = int(np.argmax(person_scores))
        if person_scores[best_idx] < 0.5:
            continue

        print(f"\n--- Person {best_idx} (Overall Confidence: {person_scores[best_idx]:.2f}) ---")
        print(f"{'Idx':<4} {'Node Name':<16} {'Raw [y, x]':<18} {'Frame (x, y) px':<18} {'Score':<6}")
        print("-" * 66)

        for node_idx, (y_in, x_in, score) in enumerate(raw_keypoints[best_idx]):
            x_px = int((x_in / input_w) * frame_w)
            y_px = int((y_in / input_h) * frame_h)
            print(f"{node_idx:<4} {COCO_NAMES[node_idx]:<16} [{y_in:6.1f}, {x_in:6.1f}]   ({x_px:4d}, {y_px:4d})       {score:.3f}")

except KeyboardInterrupt:
    picam2.stop()
