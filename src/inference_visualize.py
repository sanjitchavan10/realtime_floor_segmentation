"""
Interactive visual inference viewer: shows each frame in a window with the
predicted floor overlay. Press 'n' to advance to the next frame, 'q' to quit.

Reuses the exact same preprocessing/postprocessing/device-selection code as
inference.py -- this is purely a visual wrapper around the same pipeline,
not a separate implementation.

Examples:
    python src/inference_visualize.py --source samples/new_floor_photos
    python src/inference_visualize.py --source samples/new_floor_video.mp4
    python src/inference_visualize.py --source 0   # webcam
"""
import argparse

import cv2
import openvino as ov

from device_utils import describe_devices, pick_device
from inference import iter_frames, overlay_mask, postprocess, preprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/256px/floor_seg_int8.xml")
    parser.add_argument("--source", default="samples/new_floor_photos", help="folder, video file, or webcam index")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--device", default="AUTO_NPU_CPU", help="override device, e.g. CPU, NPU")
    args = parser.parse_args()

    core = ov.Core()
    print(describe_devices(core))
    device = pick_device(core, args.device)
    print(f"Selected inference device: {device}")

    model = core.read_model(args.model)
    compiled_model = core.compile_model(model, device)
    output_layer = compiled_model.output(0)

    window_name = "Floor Segmentation  |  'n' = next frame, 'q' = quit"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    frame_count = 0
    for i, (name, frame) in enumerate(iter_frames(args.source)):
        input_tensor = preprocess(frame, args.size)
        logits = compiled_model([input_tensor])[output_layer]
        mask = postprocess(logits, frame.shape[:2])
        result = overlay_mask(frame, mask)

        print(f"[{i:04d}] {name}  (green = predicted floor)")
        cv2.imshow(window_name, result)
        frame_count += 1

        while True:
            key = cv2.waitKey(0) & 0xFF
            if key == ord("n"):
                break
            if key == ord("q"):
                cv2.destroyAllWindows()
                print(f"Quit early after {frame_count} frame(s).")
                return

    cv2.destroyAllWindows()
    print(f"Done -- viewed {frame_count} frame(s), no more left in source.")


if __name__ == "__main__":
    main()
